"""5-Arm 50-Epoch 1%-Labeled Ablation Suite for Bal-CoEvolve-GIG (Linux/Colab Pro & Windows GPU).

Ablation arms (strictly shared split_1pct.npz, frozen B1 initialization.pt, 50 epochs = 57,250 steps):
  1. full         : Complete Bal-CoEvolve-GIG (InnerFusedGNN + TG-POG + B-CPL + FP-OLC)
  2. wo_tg_pog    : Ablates Module 1 TG-POG (no Anchor Queue Q_L, no Topo-Entropy Gate, no Semantic Purification;
                    reduces outer graph to batch-only feature-similarity Top-24 kNN)
  3. wo_b_cpl     : Ablates Module 2 B-CPL (no Online DA, fixed threshold tau=0.92 instead of CPL,
                    no diffusion-stability weighting)
  4. wo_fp_olc    : Ablates Module 3 FP-OLC (outer_link_weight=0, removes 100% U outer-link KL)
  5. wo_inner_gnn : Ablates InnerFusedGNN (uses fused.mean(dim=1); neutral constant unlabeled authority)
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch

PROJECT = Path(os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parent.parent))).resolve()
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from bal_coevolve_gig.data import (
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
from bal_coevolve_gig.engine import (
    BalCoEvolveState,
    evaluate_gig_model,
    train_step,
)
from bal_coevolve_gig.metrics import paired_delta
from bal_coevolve_gig.models.gig import init_models

SOURCE = PROJECT / "radar17_direct_1pct_s2_s3_20261128/initialization.pt"
SOURCE_SHA = B1_SHA

ROOT = PROJECT / "bal_coevolve_gig_ablation_50ep_results"
DRIVE_SYNC_DIR = None

ARM_ORDER = ("full", "wo_tg_pog", "wo_b_cpl", "wo_fp_olc", "wo_inner_gnn")

ARM_SPECS = {
    "full": dict(
        desc="Bal-CoEvolve-GIG (Full: InnerFusedGNN + TG-POG + B-CPL + FP-OLC)",
        use_inner_gnn=True,
        use_tg_pog=True,
        use_b_cpl=True,
        use_fp_olc=True,
    ),
    "wo_tg_pog": dict(
        desc="w/o TG-POG (no Anchor Queue Q_L, no Topo-Entropy Gate, no Semantic Purification; batch-only feature kNN)",
        use_inner_gnn=True,
        use_tg_pog=False,
        use_b_cpl=True,
        use_fp_olc=True,
    ),
    "wo_b_cpl": dict(
        desc="w/o B-CPL (no Online DA, fixed threshold tau=0.92 instead of CPL, no diffusion-stability weighting)",
        use_inner_gnn=True,
        use_tg_pog=True,
        use_b_cpl=False,
        use_fp_olc=True,
    ),
    "wo_fp_olc": dict(
        desc="w/o FP-OLC (outer_link_weight=0, no 100% U outer-link reconstruction KL)",
        use_inner_gnn=True,
        use_tg_pog=True,
        use_b_cpl=True,
        use_fp_olc=False,
    ),
    "wo_inner_gnn": dict(
        desc="w/o InnerFusedGNN (mean-pooled fused features; neutral constant unlabeled authority)",
        use_inner_gnn=False,
        use_tg_pog=True,
        use_b_cpl=True,
        use_fp_olc=True,
    ),
}

CONFIG = dict(
    data="radar17_direct_m16_p4_v1",
    label_fraction=0.01,
    labeled_n=1122,
    unlabeled_n=111078,
    passes=50,
    seed=20261123,
    labeled_per_batch=31,
    unlabeled_per_batch=97,
    ramp_epochs=5,
    ema=0.97,
    initial_lr=0.05,
    min_lr_ratio=0.01,
    matching_weight=0.01,
    student_extra_noise=0.50,
    # Pure Fused-Feature Inner Graph + Metric Projector
    inner_nodes=32,
    inner_knn_k=6,
    inner_dense_temp=0.20,
    inner_mp_temp=0.25,
    metric_dim=64,
    metric_hidden=128,
    metric_temp=0.15,
    metric_loss_weight=0.20,
    # Module 1: Pure Labeled Queue + Topo-Entropy Authority-Gated Purified Outer Graph
    queue_per_class=16,
    topo_rel_min=0.25,
    topo_rel_max=0.90,
    outer_feat_temp=0.15,
    outer_stu_temp=0.20,
    outer_topk=24,
    diff_alpha=0.50,
    # Module 2: Online Distribution Alignment (DA) + CPL Dynamic Class Threshold + Diffusion Stability
    da_ema=0.995,
    da_power=0.50,
    cpl_tau_max=0.92,
    cpl_tau_min=0.78,
    cpl_ema=0.99,
    stab_eta=3.0,
    pl_weight=0.50,
    # Module 3: 100% U Outer-Link Consistency
    outer_link_weight=0.25,
    # Strict zero-leakage hygiene
    snr_used_in_fit=False,
    u_labels_read=False,
    test_opened=False,
    fused_feature_only=True,
)


def sync_file_to_drive(rel: str) -> None:
    if DRIVE_SYNC_DIR is None:
        return
    src = ROOT / rel
    if not src.exists():
        return
    dst = DRIVE_SYNC_DIR / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def restore_from_drive() -> None:
    if DRIVE_SYNC_DIR is None or not DRIVE_SYNC_DIR.exists():
        return
    restored = 0
    for src in DRIVE_SYNC_DIR.rglob("*"):
        if not src.is_file() or src.name.endswith(".tmp"):
            continue
        rel = src.relative_to(DRIVE_SYNC_DIR)
        dst = ROOT / rel
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime + 1.0:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
    if restored:
        print(f"[Drive Sync] Restored {restored} existing files from {DRIVE_SYNC_DIR}", flush=True)


def save(rel: str, value, sync_drive: bool = True) -> None:
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    if sync_drive:
        sync_file_to_drive(rel)


def emit(stage: str, **kw) -> None:
    d = dict(stage=stage, timestamp=time.time(), **kw)
    save("STATUS.json", d, sync_drive=True)
    print(json.dumps(d, ensure_ascii=False), flush=True)


def run_preflight_arm(arm, spec, weights, adapter, d, l_batches, u_batches):
    emit("preflight_start", arm=arm, label_fraction=0.01)
    torch.cuda.reset_peak_memory_stats()

    model, teacher, opt, scaler, aug, noise = init_models(weights, spec, CONFIG)
    mp, tp = list(model.parameters()), list(teacher.parameters())
    assert len(mp) == len(tp) and all(a.shape == b.shape for a, b in zip(mp, tp)), "EMA param mismatch!"
    init_m, _ = evaluate_gig_model(teacher, d)
    assert abs(init_m["accuracy"] - 0.563503) < 2e-4, f"Init parity mismatch: {init_m['accuracy']}"

    state = BalCoEvolveState(CONFIG, per_class=CONFIG["queue_per_class"], dim=CONFIG["metric_dim"])
    state.init_from_labeled(teacher, adapter)

    model.train()
    teacher.train()
    before_bn = {k: v.clone() for k, v in teacher.named_buffers() if k.endswith("num_batches_tracked")}
    before_proj = model.gig_projector[-1].weight.detach().clone()
    before_gnn = model.inner_gnn.lin1.weight.detach().clone() if spec["use_inner_gnn"] else None
    before_res = float(model.inner_gnn.res_scale.item()) if spec["use_inner_gnn"] else None

    w0 = 100.0 * math.exp(-5.0)
    rows = []
    for st_idx in range(3):
        rows.append(
            train_step(
                model,
                teacher,
                opt,
                scaler,
                aug,
                noise,
                adapter,
                l_batches[st_idx],
                u_batches[st_idx],
                w0,
                0.5,
                st_idx,
                state,
                spec,
                CONFIG,
                smoke=(st_idx == 0),
            )
        )

    assert all(torch.equal(v, before_bn[k] + 3) for k, v in teacher.named_buffers() if k in before_bn)
    assert all(p.grad is None for p in teacher.parameters())
    d_proj = float((model.gig_projector[-1].weight.detach() - before_proj).abs().max().item())
    assert d_proj > 0.0
    d_gnn, d_res = 0.0, 0.0
    if spec["use_inner_gnn"]:
        d_gnn = float((model.inner_gnn.lin1.weight.detach() - before_gnn).abs().max().item())
        d_res = abs(float(model.inner_gnn.res_scale.item()) - before_res)
        assert d_gnn > 0.0 and d_res > 0.0
        assert opt.param_groups[-1]["weight_decay"] == 0.0

    rep = dict(
        status="PASS",
        arm=arm,
        spec=spec,
        initial_accuracy=round(init_m["accuracy"], 6),
        labeled_n=len(adapter.lrows),
        unlabeled_n=len(adapter.urows),
        gnn_delta=round(d_gnn, 6),
        proj_delta=round(d_proj, 6),
        res_scale_after3=round(float(model.inner_gnn.res_scale.item()), 6) if spec["use_inner_gnn"] else None,
        step0=rows[0],
        step2=rows[2],
        peak_vram_mb=round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    )
    save(f"{arm}/preflight.json", rep)
    emit("preflight_pass", arm=arm, peak_vram_mb=rep["peak_vram_mb"], init_acc=rep["initial_accuracy"])
    return rep


@torch.inference_mode()
def replay_audit_arm(arm, spec, weights, d, passes):
    arm_dir = ROOT / arm
    ckpt = torch.load(arm_dir / "last.pt", map_location="cpu", weights_only=False)
    saved = np.load(arm_dir / f"epoch{passes}_ema.npz")
    _, teacher, _, _, _, _ = init_models(weights, spec, CONFIG)
    teacher.load_state_dict(ckpt["teacher"])
    m, replay = evaluate_gig_model(teacher, d)
    max_prob_diff = float(np.max(np.abs(replay["probability"] - saved["probability"])))
    pred_exact = bool(np.array_equal(replay["predicted"], saved["predicted"]))
    assert pred_exact and max_prob_diff < 1e-5, f"Replay mismatch on {arm}: diff={max_prob_diff}"
    rep = dict(
        status="PASS",
        test_opened=False,
        u_labels_read=False,
        snr_used_in_fit=False,
        arm=arm,
        pred_exact=pred_exact,
        max_prob_diff=max_prob_diff,
        accuracy=m["accuracy"],
        gt_m6=m["gt_m6"],
        le_m6=m["le_m6"],
        low_accuracy=m["low_accuracy"],
        very_low_accuracy=m["very_low_accuracy"],
        skipped_total=int(sum(r["skipped"] for r in ckpt["history"])),
    )
    save(f"{arm}/audit.json", rep)
    return rep


def run_train_arm(arm, spec, weights, adapter, d, l_batches, u_batches, per, passes, binding):
    from bal_coevolve_gig.engine import audit_pseudo_pool

    arm_dir = ROOT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / f"result_epoch{passes}.json"
    if result_path.exists():
        emit("arm_cached", arm=arm)
        return json.loads(result_path.read_text(encoding="utf-8"))

    last_pt = arm_dir / "last.pt"
    model, teacher, opt, scaler, aug, noise = init_models(weights, spec, CONFIG)
    state = BalCoEvolveState(CONFIG, per_class=CONFIG["queue_per_class"], dim=CONFIG["metric_dim"])

    if last_pt.exists():
        ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
        assert ckpt["binding"] == binding, f"Checkpoint binding mismatch on {arm}!"
        model.load_state_dict(ckpt["model"])
        teacher.load_state_dict(ckpt["teacher"])
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        aug.set_state(ckpt["augment_rng"])
        noise.set_state(ckpt["noise_rng"])
        if "global_rng" in ckpt:
            restore_rng(ckpt["global_rng"])
        state.load_state_dict(ckpt["extra"])
        history, done = ckpt["history"], ckpt["done"]
        emit("arm_resumed", arm=arm, from_epoch=len(history), passes=passes)
    else:
        state.init_from_labeled(teacher, adapter)
        history, done = [], 0

    total_steps = passes * per
    for epoch in range(len(history), passes):
        t0 = time.monotonic()
        model.train()
        teacher.train()
        ramp = math.exp(-5.0 * (1.0 - min(epoch / float(CONFIG["ramp_epochs"]), 1.0)) ** 2)
        weight = 100.0 * ramp

        rows = []
        for step in range(epoch * per, (epoch + 1) * per):
            cos_v = 0.5 * (1.0 + math.cos(math.pi * step / float(total_steps)))
            lr = CONFIG["initial_lr"] * (CONFIG["min_lr_ratio"] + (1.0 - CONFIG["min_lr_ratio"]) * cos_v)
            for g in opt.param_groups:
                g["lr"] = lr

            row = train_step(
                model,
                teacher,
                opt,
                scaler,
                aug,
                noise,
                adapter,
                l_batches[step],
                u_batches[step],
                weight,
                ramp,
                done,
                state,
                spec,
                CONFIG,
            )
            rows.append(row)
            done += int(not row["skipped"])
            if (step + 1) % 382 == 0:
                emit(
                    "training",
                    arm=arm,
                    epoch=epoch + 1,
                    passes=passes,
                    step=step + 1,
                    total_steps=total_steps,
                    elapsed_s=round(time.monotonic() - t0, 1),
                    sel_rate=round(float(np.mean([r["sel_rate"] for r in rows[-382:]])), 4),
                    loss=round(float(np.mean([r["total"] for r in rows[-382:]])), 4),
                )

        stu_m, stu_p = evaluate_gig_model(model, d)
        ema_m, ema_p = evaluate_gig_model(teacher, d)

        pseudo_audit = None
        if epoch + 1 == passes:
            np.savez_compressed(arm_dir / f"epoch{passes}_student.npz", **stu_p)
            np.savez_compressed(arm_dir / f"epoch{passes}_ema.npz", **ema_p)
            pseudo_audit = audit_pseudo_pool(teacher, adapter, d, state, spec, CONFIG, arm_dir)
            sync_file_to_drive(f"{arm}/epoch{passes}_student.npz")
            sync_file_to_drive(f"{arm}/epoch{passes}_ema.npz")
            sync_file_to_drive(f"{arm}/gig_pseudo_pool.npz")

        mean_losses = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "skipped"}
        res_scale_val = round(float(teacher.inner_gnn.res_scale.item()), 4) if spec["use_inner_gnn"] else None
        rec = dict(
            epoch=epoch + 1,
            step=(epoch + 1) * per,
            successful=done,
            skipped=int(sum(r["skipped"] for r in rows)),
            metrics_train=mean_losses,
            res_scale=res_scale_val,
            weight=weight,
            ramp=ramp,
            lr=lr,
            elapsed=round(time.monotonic() - t0, 1),
            student=stu_m,
            ema=ema_m,
            pseudo_audit=pseudo_audit,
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
                extra=state.state_dict(),
                history=history,
                done=done,
            ),
        )
        sync_file_to_drive(f"{arm}/last.pt")
        save(f"{arm}/history.json", history)

        pm = {x["class"]: x for x in ema_m["pair"]}
        emit(
            "epoch_complete",
            arm=arm,
            epoch=epoch + 1,
            passes=passes,
            acc=round(ema_m["accuracy"] * 100, 2),
            gt_m6=round(ema_m["gt_m6"] * 100, 2),
            le_m6=round(ema_m["le_m6"] * 100, 2),
            high=round(ema_m["high_accuracy"] * 100, 2),
            low=round(ema_m["low_accuracy"] * 100, 2),
            vlow=round(ema_m["very_low_accuracy"] * 100, 2),
            nll=round(ema_m["nll"], 4),
            p2_corr=f"{pm['P2']['correct']}/600(oth:{pm['P2']['to_other']})",
            sel_rate=round(mean_losses["sel_rate"], 4),
            res_scale=res_scale_val,
            elapsed_s=rec["elapsed"],
        )

    out = dict(arm=arm, spec=spec, binding=binding, checkpoint_sha=sha(last_pt), terminal=history[passes - 1])
    save(f"{arm}/result_epoch{passes}.json", out)
    return out


def write_ablation_summary(completed_arms, d, passes):
    summary = dict(passes=passes, label_fraction=0.01, arms={}, paired_vs_full={})
    table_rows = []
    per_snr_rows = []

    full_probs = None
    full_npz = ROOT / "full" / f"epoch{passes}_ema.npz"
    if full_npz.exists():
        full_probs = np.load(full_npz)["probability"]

    for arm in ARM_ORDER:
        res_path = ROOT / arm / f"result_epoch{passes}.json"
        if not res_path.exists():
            continue
        res = json.loads(res_path.read_text(encoding="utf-8"))
        h = json.loads((ROOT / arm / "history.json").read_text(encoding="utf-8"))
        t = res["terminal"]
        ema = t["ema"]
        stu = t["student"]
        best_ep = max(h, key=lambda r: r["ema"]["accuracy"])
        pm = {x["class"]: x for x in ema["pair"]}

        arm_rec = dict(
            desc=ARM_SPECS[arm]["desc"],
            ema_accuracy=ema["accuracy"],
            ema_gt_m6=ema["gt_m6"],
            ema_le_m6=ema["le_m6"],
            ema_low_accuracy=ema["low_accuracy"],
            ema_very_low_accuracy=ema["very_low_accuracy"],
            ema_mid_accuracy=ema["mid_accuracy"],
            ema_high_accuracy=ema["high_accuracy"],
            ema_macro_f1=ema["macro_f1"],
            ema_nll=ema["nll"],
            ema_ece=ema["ece"],
            ema_aurc_maxprob=ema["aurc_maxprob"],
            ema_low_aurc_maxprob=ema["low_aurc_maxprob"],
            ema_pair=ema["pair"],
            last5_acc=float(np.mean([r["ema"]["accuracy"] for r in h[-5:]])),
            best_epoch=int(best_ep["epoch"]),
            best_acc=float(best_ep["ema"]["accuracy"]),
            student_accuracy=stu["accuracy"],
            res_scale=t.get("res_scale"),
            pseudo_audit=t.get("pseudo_audit"),
            skipped_total=int(sum(r["skipped"] for r in h)),
            elapsed_total=round(sum(r["elapsed"] for r in h), 1),
        )
        summary["arms"][arm] = arm_rec

        delta_vs_full = None
        arm_npz = ROOT / arm / f"epoch{passes}_ema.npz"
        if full_probs is not None and arm != "full" and arm_npz.exists():
            a_probs = np.load(arm_npz)["probability"]
            delta_vs_full = paired_delta(a_probs, full_probs, d)
            summary["paired_vs_full"][arm] = delta_vs_full

        table_rows.append(
            dict(
                arm=arm,
                ema_acc_pct=round(ema["accuracy"] * 100, 2),
                delta_vs_full_pp=delta_vs_full["delta_acc_pp"] if delta_vs_full else 0.0,
                gt_m6_pct=round(ema["gt_m6"] * 100, 2),
                le_m6_pct=round(ema["le_m6"] * 100, 2),
                low_lem8_pct=round(ema["low_accuracy"] * 100, 2),
                vlow_lem10_pct=round(ema["very_low_accuracy"] * 100, 2),
                high_ge0_pct=round(ema["high_accuracy"] * 100, 2),
                macro_f1_pct=round(ema["macro_f1"] * 100, 2),
                nll=round(ema["nll"], 4),
                ece=round(ema["ece"], 4),
                p2_acc_pct=round(pm["P2"]["correct"] / 6.0, 2),
                p2_to_other=pm["P2"]["to_other"],
                p4_acc_pct=round(pm["P4"]["correct"] / 6.0, 2),
                best_ep=int(best_ep["epoch"]),
                best_acc_pct=round(best_ep["ema"]["accuracy"] * 100, 2),
                elapsed_s=arm_rec["elapsed_total"],
            )
        )

        for snr in d.levels:
            row = ema["per_snr"][str(snr)]
            rpm = {item["class"]: item for item in row["pair"]}
            per_snr_rows.append(
                dict(
                    arm=arm,
                    snr_db=snr,
                    accuracy_pct=round(row["accuracy"] * 100, 4),
                    p2_to_p4=rpm["P2"]["to_rival"],
                    p4_to_p2=rpm["P4"]["to_rival"],
                    p2_to_other=rpm["P2"]["to_other"],
                    p4_to_other=rpm["P4"]["to_other"],
                )
            )

    save("ablation_summary.json", summary)

    if table_rows:
        p_csv = ROOT / "ablation_table.csv"
        with p_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
            w.writeheader()
            w.writerows(table_rows)
        sync_file_to_drive("ablation_table.csv")

    if per_snr_rows:
        p_snr = ROOT / "per_snr.csv"
        with p_snr.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_snr_rows[0].keys()))
            w.writeheader()
            w.writerows(per_snr_rows)
        sync_file_to_drive("per_snr.csv")

    return summary, table_rows


def main():
    global ROOT, DRIVE_SYNC_DIR

    parser = argparse.ArgumentParser(description="Bal-CoEvolve-GIG 5-Arm 50-Epoch 1%-Labeled Ablation Suite")
    parser.add_argument("--mode", choices=["preflight", "train", "audit"], default="train")
    parser.add_argument("--arms", default="all", help="Comma-separated arms or 'all'")
    parser.add_argument("--passes", type=int, default=CONFIG["passes"])
    parser.add_argument("--out-dir", type=str, default=str(ROOT))
    parser.add_argument("--drive-sync-dir", type=str, default="")
    args = parser.parse_args()

    ROOT = Path(args.out_dir).resolve()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.drive_sync_dir:
        DRIVE_SYNC_DIR = Path(args.drive_sync_dir).resolve()
        DRIVE_SYNC_DIR.mkdir(parents=True, exist_ok=True)
        restore_from_drive()

    arms = list(ARM_ORDER) if args.arms.strip().lower() == "all" else [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm: {a}. Valid: {ARM_ORDER}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    env_info = setup_cuda()
    torch.backends.cudnn.deterministic = True
    assert sha(SOURCE) == SOURCE_SHA, f"SOURCE SHA mismatch: {SOURCE}"

    emit("loading", mode=args.mode, arms=arms, passes=args.passes, label_fraction=0.01, gpu=env_info.get("gpu"))
    d = read_data_1pct(PROJECT)
    save(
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
        d.lrows,
        d.urows,
        args.passes,
        CONFIG["seed"],
        CONFIG["labeled_per_batch"],
        CONFIG["unlabeled_per_batch"],
    )
    assert per == 1145 and len(l_batches) == len(u_batches) == per * args.passes
    weights = torch.load(SOURCE, map_location="cpu", weights_only=False)["model"]

    runner_sha = sha(Path(__file__))

    for arm in arms:
        spec = ARM_SPECS[arm]
        protocol = dict(
            config={**CONFIG, "passes": args.passes, "steps_per_epoch": per},
            source_sha=SOURCE_SHA,
            split_sha=SPLIT_1PCT_SHA,
            data_sha=d.hashes,
            runner_sha=runner_sha,
            arm=arm,
            spec=spec,
        )
        binding = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()

        if args.mode == "preflight":
            run_preflight_arm(arm, spec, weights, adapter, d, l_batches, u_batches)
            continue

        if args.mode == "audit":
            audit = replay_audit_arm(arm, spec, weights, d, args.passes)
            emit("audit_pass", arm=arm, acc=round(audit["accuracy"] * 100, 2))
            continue

        if not (ROOT / arm / "preflight.json").exists():
            run_preflight_arm(arm, spec, weights, adapter, d, l_batches, u_batches)
        save(f"{arm}/protocol.json", dict(binding=binding, **protocol))

        run_train_arm(arm, spec, weights, adapter, d, l_batches, u_batches, per, args.passes, binding)
        audit = replay_audit_arm(arm, spec, weights, d, args.passes)
        emit("arm_complete", arm=arm, passes=args.passes, audit_status=audit["status"], acc=round(audit["accuracy"] * 100, 2))
        write_ablation_summary(arms, d, args.passes)

    if args.mode == "train":
        _, table_rows = write_ablation_summary(arms, d, args.passes)
        emit("all_complete", arms=arms, passes=args.passes, summary_rows=table_rows)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        emit("failed", traceback=traceback.format_exc())
        raise
