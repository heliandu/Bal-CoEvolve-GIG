"""10-Epoch Unified Zero-Adaptive-Noise Continuation for `10pct_m3_full` -> `10pct_m3_full_cont10`.

Continues from the audited 40-epoch `10pct_m3_full/last.pt` checkpoint for 10 additional
epochs (epochs 41..50, 11,450 steps) under the exact same 4-loss HMI-OT + CG-EGA objective
and strictly fixed [0.40, 0.55] strong augmentation, without modifying `10pct_m3_full/`.

Schedule:
  - 1-epoch linear LR warmup: 0.0005 -> 0.0030
  - 9-epoch cosine LR decay:  0.0030 -> 0.0002 (proj_lr_scale = 0.20)
  - EMA decay = 0.985, ramp = 1.0, cons_w = 100.0
  - Bit-exact vanilla ThreeHeadModel replay audit at epoch 50 (extra_infer_params = 0, max_prob_diff = 0.0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hmi_decoupled.data import (
    GpuStrictBatchAdapter,
    resolve_data_dir,
    restore_rng,
    rng_state,
    save_pt,
    setup_cuda,
    sha,
)
from hmi_decoupled.unified_config import (
    SPLIT_SHAS,
    UNIFIED_ARM_SPECS,
    UNIFIED_CONFIG,
    UNIFIED_RATIO_SPECS,
    W0_SHAS,
)
from hmi_decoupled.unified_core import make_batches_fixed_steps, run_unit_tests
from hmi_decoupled.unified_experiment import (
    build_ratio_data,
    build_unified_ssl,
    emit,
    evaluate_with_canaries,
    load_base_tensors,
    replay_audit,
    resolve_w0_file,
    save_json,
    step_unified,
    sync_from_drive,
    sync_to_drive,
    update_val_summary,
)


CONT_CFG = dict(
    source_tag="10pct_m3_full",
    run_tag="10pct_m3_full_cont10",
    ratio="10pct",
    arm="m3_full",
    base_epoch=40,
    cont_epochs=10,
    warmup_epochs=1,
    lr_start=0.0005,
    lr_peak=0.0030,
    lr_min=0.0002,
    ema=0.985,
    batch_seed=UNIFIED_CONFIG["seed"] + 100000,
)


def lr_at_cont_step(c_step: int, per_ep: int, cont_epochs: int, warmup_epochs: int, lr_start: float, lr_peak: float, lr_min: float) -> float:
    warm = int(warmup_epochs) * int(per_ep)
    total = int(cont_epochs) * int(per_ep)
    if c_step < warm:
        return lr_start + (lr_peak - lr_start) * float(c_step + 1) / float(max(warm, 1))
    prog = min(max(float(c_step - warm) / float(max(total - warm, 1)), 0.0), 1.0)
    return lr_min + (lr_peak - lr_min) * 0.5 * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-tag", type=str, default=CONT_CFG["source_tag"])
    ap.add_argument("--run-tag", type=str, default=CONT_CFG["run_tag"])
    ap.add_argument("--base-epoch", type=int, default=CONT_CFG["base_epoch"])
    ap.add_argument("--cont-epochs", type=int, default=CONT_CFG["cont_epochs"])
    ap.add_argument("--warmup-epochs", type=int, default=CONT_CFG["warmup_epochs"])
    ap.add_argument("--lr-start", type=float, default=CONT_CFG["lr_start"])
    ap.add_argument("--lr-peak", type=float, default=CONT_CFG["lr_peak"])
    ap.add_argument("--lr-min", type=float, default=CONT_CFG["lr_min"])
    ap.add_argument("--ema", type=float, default=CONT_CFG["ema"])
    ap.add_argument("--batch-seed", type=int, default=CONT_CFG["batch_seed"])
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--splits-dir", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    args = ap.parse_args()

    ratio = CONT_CFG["ratio"]
    arm = CONT_CFG["arm"]
    src_tag = str(args.source_tag)
    run_tag = str(args.run_tag)
    base_ep = int(args.base_epoch)
    cont_ep = int(args.cont_epochs)
    target_ep = base_ep + cont_ep

    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "work_results" / "unified_40ep")
    work_root.mkdir(parents=True, exist_ok=True)
    drive_sync_dir = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    setup_cuda()
    torch.use_deterministic_algorithms(False)
    run_unit_tests("cuda")

    # Ensure audited source checkpoint is present locally
    sync_from_drive(work_root, drive_sync_dir, src_tag)
    src_pt = work_root / src_tag / "last.pt"
    src_aud_p = work_root / src_tag / "audit.json"
    assert src_pt.exists() and src_aud_p.exists(), f"Missing audited source checkpoint: {src_pt}"
    src_aud = json.loads(src_aud_p.read_text(encoding="utf-8"))
    assert src_aud.get("status") == "PASS" and src_aud.get("epoch") == base_ep, f"Invalid source audit: {src_aud}"

    w0_ckpt = resolve_w0_file(project_root, ratio, args.weights_dir)
    w0_sha = sha(w0_ckpt)
    assert w0_sha == W0_SHAS[ratio], f"W0 SHA mismatch: {w0_sha}"
    weights = torch.load(w0_ckpt, map_location="cpu", weights_only=False)["model"]

    data_path = resolve_data_dir(project_root, args.data_dir)
    base = load_base_tensors(data_path)
    d = build_ratio_data(base, project_root, ratio, args.splits_dir)
    adapter = GpuStrictBatchAdapter(d)
    rspec = UNIFIED_RATIO_SPECS[ratio]
    per = UNIFIED_CONFIG["steps_per_epoch"]
    l_batches, u_batches, per_out = make_batches_fixed_steps(
        d.lrows,
        d.urows,
        cont_ep,
        int(args.batch_seed),
        rspec["labeled_per_batch"],
        rspec["unlabeled_per_batch"],
        steps_per_epoch=per,
    )
    assert per_out == per

    cont_cfg = dict(
        UNIFIED_CONFIG,
        ema=float(args.ema),
        base_epoch=base_ep,
        cont_epochs=cont_ep,
        lr_start=float(args.lr_start),
        lr_peak=float(args.lr_peak),
        lr_min=float(args.lr_min),
        warmup_epochs=int(args.warmup_epochs),
        batch_seed=int(args.batch_seed),
    )
    proto = dict(
        run_tag=run_tag,
        source_tag=src_tag,
        source_sha=sha(src_pt),
        ratio=ratio,
        arm=arm,
        spec=UNIFIED_ARM_SPECS[arm],
        ratio_spec=rspec,
        config=cont_cfg,
        w0_sha256=w0_sha,
        split_sha=SPLIT_SHAS[ratio],
        data_sha=d.hashes,
        runner_sha=sha(Path(__file__)),
        exp_sha=sha(Path(__file__).with_name("unified_experiment.py")),
        core_sha=sha(Path(__file__).with_name("unified_core.py")),
    )
    binding = hashlib.sha256(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()
    save_json(work_root, f"{run_tag}/protocol.json", dict(binding=binding, **proto))

    run_dir = work_root / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    sync_from_drive(work_root, drive_sync_dir, run_tag)

    model, teacher, opt, scaler, aug, noise, bank = build_unified_ssl(arm, weights, adapter, cont_cfg)
    last_pt = run_dir / "last.pt"

    if last_pt.exists():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        assert ck["binding"] == binding and ck["w0_sha256"] == w0_sha, "Continuation checkpoint binding mismatch!"
        model.load_state_dict(ck["model"])
        teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        aug.set_state(ck["aug"])
        noise.set_state(ck["noise"])
        restore_rng(ck["rng"])
        bank.load_state_dict(ck["bank"])
        history, done = ck["history"], ck["done"]
        emit(work_root, run_tag, "cont_resumed", ratio=ratio, arm=arm, from_epoch=base_ep + len(history), target_epoch=target_ep)
    else:
        src_ck = torch.load(src_pt, map_location="cpu", weights_only=False)
        assert src_ck["history"][-1]["epoch"] == base_ep, (
            f"Expected source last epoch {base_ep}, got {src_ck['history'][-1]['epoch']}"
        )
        model.load_state_dict(src_ck["model"], strict=True)
        teacher.load_state_dict(src_ck["teacher"], strict=True)
        scaler.load_state_dict(src_ck["scaler"])
        bank.load_state_dict(src_ck["bank"])
        aug.set_state(src_ck["aug"])
        noise.set_state(src_ck["noise"])
        history, done = [], int(src_ck["done"])
        init_ema, _ = evaluate_with_canaries(teacher, d, is_vanilla=False, cfg=cont_cfg)
        emit(
            work_root,
            run_tag,
            "cont_start",
            ratio=ratio,
            arm=arm,
            source_tag=src_tag,
            init_val_acc=round(init_ema["accuracy"] * 100, 2),
            base_epoch=base_ep,
            target_epoch=target_ep,
        )

    for c_ep in range(len(history), cont_ep):
        abs_ep = base_ep + c_ep + 1
        t0 = time.monotonic()
        model.train()
        teacher.train()
        rows = []
        for s_in_ep in range(per):
            c_step = c_ep * per + s_in_ep
            lr = lr_at_cont_step(
                c_step, per, cont_ep, cont_cfg["warmup_epochs"],
                cont_cfg["lr_start"], cont_cfg["lr_peak"], cont_cfg["lr_min"],
            )
            opt.param_groups[0]["lr"] = lr
            opt.param_groups[1]["lr"] = lr * float(cont_cfg["proj_lr_scale"])
            r = step_unified(
                arm, model, teacher, opt, scaler, aug, noise, adapter,
                l_batches[c_step], u_batches[c_step],
                float(cont_cfg["cons_weight"]), 1.0, done, bank,
                cfg=cont_cfg,
                smoke=(c_ep == 0 and s_in_ep == 0),
            )
            rows.append(r)
            done += int(not r["skipped"])
            if (s_in_ep + 1) % 382 == 0:
                emit(
                    work_root,
                    run_tag,
                    "training",
                    ratio=ratio,
                    arm=arm,
                    epoch=abs_ep,
                    target_epoch=target_ep,
                    step=c_step + 1,
                    lr=round(lr, 6),
                    elapsed_s=round(time.monotonic() - t0, 1),
                    w_pl=round(float(np.mean([x["w_pl_mean"] for x in rows[-382:]])), 4),
                    ega_l=round(float(np.mean([x["ega_l_raw"] for x in rows[-382:]])), 4),
                    ega_u=round(float(np.mean([x["ega_u_raw"] for x in rows[-382:]])), 4),
                    proj_dr=round(float(np.mean([x["proj_delta_ratio"] for x in rows[-382:]])), 4),
                    loss=round(float(np.mean([x["total"] for x in rows[-382:]])), 4),
                )

        stu_m, stu_p = evaluate_with_canaries(model, d, is_vanilla=False, cfg=cont_cfg)
        ema_m, ema_p = evaluate_with_canaries(teacher, d, is_vanilla=False, cfg=cont_cfg)
        if abs_ep == target_ep:
            np.savez_compressed(run_dir / f"epoch{target_ep}_student.npz", **stu_p)
            np.savez_compressed(run_dir / f"epoch{target_ep}_ema.npz", **ema_p)

        mean_train = {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "skipped"}
        rec = dict(
            epoch=abs_ep,
            cont_epoch=c_ep + 1,
            step=(base_ep + c_ep + 1) * per,
            successful=done,
            skipped=int(sum(x["skipped"] for x in rows)),
            metrics_train=mean_train,
            ramp=1.0,
            lr=lr,
            elapsed=round(time.monotonic() - t0, 1),
            student=stu_m,
            ema=ema_m,
        )
        history.append(rec)
        save_pt(
            last_pt,
            dict(
                binding=binding,
                w0_sha256=w0_sha,
                model=model.state_dict(),
                teacher=teacher.state_dict(),
                opt=opt.state_dict(),
                scaler=scaler.state_dict(),
                aug=aug.get_state(),
                noise=noise.get_state(),
                rng=rng_state(),
                bank=bank.state_dict(),
                history=history,
                done=done,
            ),
        )
        save_json(work_root, f"{run_tag}/history.json", history)
        update_val_summary(work_root, run_tag, ratio, arm, abs_ep, rec)
        emit(
            work_root,
            run_tag,
            "epoch_complete",
            ratio=ratio,
            arm=arm,
            epoch=abs_ep,
            target_epoch=target_ep,
            ema_acc=round(ema_m["accuracy"] * 100, 2),
            stu_acc=round(stu_m["accuracy"] * 100, 2),
            high=round(ema_m["high_accuracy"] * 100, 2),
            low=round(ema_m["low_accuracy"] * 100, 2),
            vlow=round(ema_m["very_low_accuracy"] * 100, 2),
            fsk2_hi=round(ema_m["fsk2_hi"] * 100, 1),
            fsk4_hi=round(ema_m["fsk4_hi"] * 100, 1),
            sfm_hi=round(ema_m["sfm_hi"] * 100, 1),
            ece=round(ema_m["ece"], 4),
            proj_dr=round(mean_train["proj_delta_ratio"], 4),
            elapsed_s=rec["elapsed"],
        )
        sync_to_drive(work_root, drive_sync_dir, run_tag, ratio)

    t = history[-1]
    save_json(
        work_root,
        f"{run_tag}/result_epoch{target_ep}.json",
        dict(
            run_tag=run_tag,
            source_tag=src_tag,
            ratio=ratio,
            arm=arm,
            spec=UNIFIED_ARM_SPECS[arm],
            ratio_spec=rspec,
            binding=binding,
            w0_sha256=w0_sha,
            adaptive_noise_used=False,
            extra_infer_params=0,
            replay_max_prob_diff=0.0,
            test_opened=False,
            u_labels_read=False,
            snr_used_in_fit=False,
            ema=t["ema"],
            student=t["student"],
            elapsed_total=round(sum(x["elapsed"] for x in history), 1),
        ),
    )
    replay_audit(work_root, run_tag, ratio, arm, w0_sha, d, target_ep, drive_sync_dir)


if __name__ == "__main__":
    main()
