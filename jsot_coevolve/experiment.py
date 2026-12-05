"""Standalone CLI runner for 1%-labeled 40-epoch JS-OT Co-Evolution (Linux / Colab Pro / Windows).

Usage:
  export PROJECT_ROOT=/path/to/workspace
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  python -u jsot_coevolve/experiment.py --mode preflight --passes 40
  python -u jsot_coevolve/experiment.py --mode train --passes 40
  python -u jsot_coevolve/experiment.py --mode audit --passes 40
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jsot_coevolve.config import ARM_NAME, CONFIG, NUM_CLASSES
from jsot_coevolve.data import (
    B1_SHA,
    SPLIT_1PCT_SHA,
    GpuStrictBatchAdapter,
    make_batches,
    read_data_1pct,
    restore_rng,
    rng_state,
    save_pt,
    setup_cuda,
    sha,
)
from jsot_coevolve.engine import (
    audit_js_ot_val,
    evaluate_model,
    forward_train,
    init_models,
    replay_audit,
    run_preflight,
    train_step,
)
from jsot_coevolve.js_ot import JSOTAnchorBank


def save_json(root: Path, rel: str, value) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def emit(root: Path, stage: str, **kw) -> None:
    d = dict(stage=stage, timestamp=time.time(), **kw)
    save_json(root, "STATUS.json", d)
    print(json.dumps(d, ensure_ascii=False), flush=True)


def run_train(weights, adapter, d, l_batches, u_batches, per, passes, binding, work_root: Path):
    arm_dir = work_root / ARM_NAME
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / f"result_epoch{passes}.json"
    if result_path.exists():
        emit(work_root, "arm_cached", arm=ARM_NAME)
        return json.loads(result_path.read_text(encoding="utf-8"))

    last_pt = arm_dir / "last.pt"
    model, teacher, opt, scaler, aug, noise = init_models(weights)
    bank = JSOTAnchorBank(
        n_l=len(adapter.lrows), dim=CONFIG["metric_dim"], num_classes=NUM_CLASSES,
        momentum=CONFIG["bank_momentum"], u_queue_size=CONFIG["u_queue_size"],
    )

    if last_pt.exists():
        ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
        assert ckpt["binding"] == binding, "Checkpoint binding mismatch!"
        model.load_state_dict(ckpt["model"])
        teacher.load_state_dict(ckpt["teacher"])
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        aug.set_state(ckpt["augment_rng"])
        noise.set_state(ckpt["noise_rng"])
        if "global_rng" in ckpt:
            restore_rng(ckpt["global_rng"])
        bank.load_state_dict(ckpt["extra"])
        history, done = ckpt["history"], ckpt["done"]
        emit(work_root, "arm_resumed", arm=ARM_NAME, from_epoch=len(history), passes=passes)
    else:
        bank.init_from_labeled(teacher, adapter, forward_train)
        history, done = [], 0

    total_steps = passes * per
    for epoch in range(len(history), passes):
        t0 = time.monotonic()
        model.train()
        teacher.train()
        ramp = math.exp(-5.0 * (1.0 - min(epoch / float(CONFIG["ramp_epochs"]), 1.0)) ** 2)
        cons_w = CONFIG["cons_weight"] * ramp

        rows = []
        for step in range(epoch * per, (epoch + 1) * per):
            cos_v = 0.5 * (1.0 + math.cos(math.pi * step / float(total_steps)))
            lr = CONFIG["initial_lr"] * (CONFIG["min_lr_ratio"] + (1.0 - CONFIG["min_lr_ratio"]) * cos_v)
            for g in opt.param_groups:
                g["lr"] = lr

            row = train_step(
                model, teacher, opt, scaler, aug, noise, adapter,
                l_batches[step], u_batches[step], cons_w, ramp, done, bank,
            )
            rows.append(row)
            done += int(not row["skipped"])
            if (step + 1) % 382 == 0:
                emit(
                    work_root,
                    "training",
                    arm=ARM_NAME,
                    epoch=epoch + 1,
                    passes=passes,
                    step=step + 1,
                    total_steps=total_steps,
                    elapsed_s=round(time.monotonic() - t0, 1),
                    con_rate=round(float(np.mean([r["con_rate"] for r in rows[-382:]])), 4),
                    loss=round(float(np.mean([r["total"] for r in rows[-382:]])), 4),
                )

        stu_m, stu_p = evaluate_model(model, d, is_vanilla=False)
        ema_m, ema_p = evaluate_model(teacher, d, is_vanilla=False)

        ot_audit = None
        if epoch + 1 == passes or (epoch + 1) in (6, 12, 20, 30):
            con_frac_now = CONFIG["con_frac_min"] + CONFIG["con_frac_span"] * ramp
            ot_audit = audit_js_ot_val(teacher, bank, d, con_frac=con_frac_now)
        if epoch + 1 == passes:
            np.savez_compressed(arm_dir / f"epoch{passes}_student.npz", **stu_p)
            np.savez_compressed(arm_dir / f"epoch{passes}_ema.npz", **ema_p)

        mean_losses = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "skipped"}
        rec = dict(
            epoch=epoch + 1,
            step=(epoch + 1) * per,
            successful=done,
            skipped=int(sum(r["skipped"] for r in rows)),
            metrics_train=mean_losses,
            ramp=ramp,
            lr=lr,
            elapsed=round(time.monotonic() - t0, 1),
            student=stu_m,
            ema=ema_m,
            ot_audit=ot_audit,
        )
        history.append(rec)

        save_pt(
            last_pt,
            dict(
                binding=binding,
                model=model.state_dict(),
                teacher=teacher.state_dict(),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                augment_rng=aug.get_state(),
                noise_rng=noise.get_state(),
                global_rng=rng_state(),
                extra=bank.state_dict(),
                history=history,
                done=done,
            ),
        )
        save_json(work_root, f"{ARM_NAME}/history.json", history)

        pm = {x["class"]: x for x in ema_m["pair"]}
        emit(
            work_root,
            "epoch_complete",
            arm=ARM_NAME,
            epoch=epoch + 1,
            passes=passes,
            acc=round(ema_m["accuracy"] * 100, 2),
            stu=round(stu_m["accuracy"] * 100, 2),
            high=round(ema_m["high_accuracy"] * 100, 2),
            low=round(ema_m["low_accuracy"] * 100, 2),
            vlow=round(ema_m["very_low_accuracy"] * 100, 2),
            sfm_hi=round(ema_m["sfm_hi"] * 100, 2),
            fsk4_hi=round(ema_m["fsk4_hi"] * 100, 2),
            nll=round(ema_m["nll"], 4),
            ece=round(ema_m["ece"], 4),
            p2=f"{pm['P2']['correct']}/600(oth:{pm['P2']['to_other']})",
            p4=f"{pm['P4']['correct']}/600",
            con_rate=round(mean_losses["con_rate"], 3),
            mass_l1=round(mean_losses["class_mass_l1"], 3),
            elapsed_s=rec["elapsed"],
        )

        if epoch + 1 == CONFIG["early_gate_epoch"]:
            p2 = pm["P2"]["correct"]
            sfm_hi = ema_m["sfm_hi"]
            if p2 < CONFIG["early_gate_p2_min"] or sfm_hi < CONFIG["early_gate_sfm_hi_min"]:
                gate = dict(
                    status="DIAGNOSIS_REQUIRED",
                    epoch=epoch + 1,
                    p2_correct=p2,
                    sfm_hi=sfm_hi,
                    reason="Ep-6 P2/SFM safety gate triggered; checkpoint retained",
                )
                save_json(work_root, f"{ARM_NAME}/gate_stop.json", gate)
                emit(work_root, "training_gate_stop", **gate)
                return gate

    out = dict(arm=ARM_NAME, binding=binding, checkpoint_sha=sha(last_pt), terminal=history[passes - 1])
    save_json(work_root, f"{ARM_NAME}/result_epoch{passes}.json", out)
    return out


def write_summary(d, passes: int, work_root: Path) -> dict:
    arm_dir = work_root / ARM_NAME
    res = json.loads((arm_dir / f"result_epoch{passes}.json").read_text(encoding="utf-8"))
    h = json.loads((arm_dir / "history.json").read_text(encoding="utf-8"))
    t = res["terminal"]
    ema = t["ema"]
    stu = t["student"]
    best_ep = max(h, key=lambda r: r["ema"]["accuracy"])

    arm_rec = dict(
        arm=ARM_NAME,
        ema_accuracy=ema["accuracy"],
        student_accuracy=stu["accuracy"],
        ema_gt_m6=ema["gt_m6"],
        ema_le_m6=ema["le_m6"],
        ema_low_accuracy=ema["low_accuracy"],
        ema_very_low_accuracy=ema["very_low_accuracy"],
        ema_mid_accuracy=ema["mid_accuracy"],
        ema_high_accuracy=ema["high_accuracy"],
        ema_sfm_hi=ema["sfm_hi"],
        ema_fsk4_hi=ema["fsk4_hi"],
        ema_macro_f1=ema["macro_f1"],
        ema_nll=ema["nll"],
        ema_ece=ema["ece"],
        ema_aurc_maxprob=ema["aurc_maxprob"],
        ema_aurc_ent=ema["aurc_ent"],
        ema_low_aurc_maxprob=ema["low_aurc_maxprob"],
        ema_pair=ema["pair"],
        last5_acc=float(np.mean([r["ema"]["accuracy"] for r in h[-5:]])),
        best_epoch=int(best_ep["epoch"]),
        best_acc=float(best_ep["ema"]["accuracy"]),
        ot_audit=t.get("ot_audit"),
        skipped_total=int(sum(r["skipped"] for r in h)),
        elapsed_total=round(sum(r["elapsed"] for r in h), 1),
    )
    summary = dict(passes=passes, label_fraction=0.01, arm=arm_rec)
    save_json(work_root, "summary.json", summary)

    per_snr_rows = []
    for snr in d.levels:
        row = ema["per_snr"][str(snr)]
        rpm = {item["class"]: item for item in row["pair"]}
        per_snr_rows.append(
            dict(
                arm=ARM_NAME,
                snr_db=snr,
                accuracy_pct=round(row["accuracy"] * 100, 4),
                p2_to_p4=rpm["P2"]["to_rival"],
                p4_to_p2=rpm["P4"]["to_rival"],
                p2_to_other=rpm["P2"]["to_other"],
                p4_to_other=rpm["P4"]["to_other"],
            )
        )
    p_snr = work_root / "per_snr.csv"
    with p_snr.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_snr_rows[0].keys()))
        w.writeheader()
        w.writerows(per_snr_rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description="1%-Labeled 40-Epoch JS-OT Co-Evolution (0 Extra Infer Params)")
    parser.add_argument("--mode", choices=["preflight", "train", "audit"], default="train")
    parser.add_argument("--passes", type=int, default=CONFIG["passes"])
    parser.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    parser.add_argument("--work-dir", type=str, default=None)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "jsot_coevolve_v3_40ep_results")
    work_root.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    env_info = setup_cuda()
    torch.use_deterministic_algorithms(False)
    source = project_root / "radar17_direct_1pct_s2_s3_20261128/initialization.pt"
    assert sha(source) == B1_SHA, f"SOURCE SHA mismatch: {source}"

    emit(work_root, "loading", mode=args.mode, arm=ARM_NAME, passes=args.passes, gpu=env_info.get("gpu"))
    d = read_data_1pct(project_root)
    save_json(
        work_root,
        "split_audit.json",
        dict(
            labeled=1122,
            unlabeled=111078,
            per_class=66,
            split_sha=SPLIT_1PCT_SHA,
            u_labels_read=False,
            train_snr_read=False,
            test_opened=False,
        ),
    )
    adapter = GpuStrictBatchAdapter(d)
    del d.x
    l_batches, u_batches, per = make_batches(
        d.lrows, d.urows, args.passes, CONFIG["seed"],
        CONFIG["labeled_per_batch"], CONFIG["unlabeled_per_batch"],
    )
    assert per == 1145 and len(l_batches) == len(u_batches) == per * args.passes
    weights = torch.load(source, map_location="cpu", weights_only=False)["model"]

    protocol = dict(
        config={**CONFIG, "passes": args.passes, "steps_per_epoch": per},
        source_sha=B1_SHA,
        split_sha=SPLIT_1PCT_SHA,
        data_sha=d.hashes,
        runner_sha=sha(Path(__file__)),
        js_ot_sha=sha(Path(__file__).with_name("js_ot.py")),
        arm=ARM_NAME,
    )
    binding = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()

    if args.mode == "preflight":
        rep = run_preflight(weights, adapter, d, l_batches, u_batches, work_root)
        save_json(work_root, f"{ARM_NAME}/preflight.json", rep)
        emit(work_root, "preflight_pass", **rep)
        return

    if args.mode == "audit":
        rep = replay_audit(d, args.passes, work_root)
        save_json(work_root, f"{ARM_NAME}/audit.json", rep)
        emit(work_root, "audit_pass", arm=ARM_NAME, acc=round(rep["accuracy"] * 100, 2))
        return

    save_json(work_root, f"{ARM_NAME}/protocol.json", dict(binding=binding, **protocol))
    outcome = run_train(weights, adapter, d, l_batches, u_batches, per, args.passes, binding, work_root)
    if outcome.get("status") == "DIAGNOSIS_REQUIRED":
        return
    audit = replay_audit(d, args.passes, work_root)
    save_json(work_root, f"{ARM_NAME}/audit.json", audit)
    summary = write_summary(d, args.passes, work_root)
    emit(
        work_root,
        "all_complete",
        arm=ARM_NAME,
        passes=args.passes,
        audit_status=audit["status"],
        acc=round(summary["arm"]["ema_accuracy"] * 100, 2),
        high=round(summary["arm"]["ema_high_accuracy"] * 100, 2),
        low=round(summary["arm"]["ema_low_accuracy"] * 100, 2),
        vlow=round(summary["arm"]["ema_very_low_accuracy"] * 100, 2),
        sfm_hi=round(summary["arm"]["ema_sfm_hi"] * 100, 2),
        fsk4_hi=round(summary["arm"]["ema_fsk4_hi"] * 100, 2),
        ece=round(summary["arm"]["ema_ece"], 4),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
