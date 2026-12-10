"""Standalone unseen test-set evaluator (37,400 direct-path pulses) across 1%, 5%, and 10% label budgets.

Loads stripped weights (train-only metric_proj and consistency head removed) with strict=True
into an unmodified vanilla single-head ThreeHeadModel (extra_infer_params = 0).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hmi_decoupled.data import MANIFEST_SHA, read_mat_signals, resolve_data_dir, resolve_w0_ckpt, setup_cuda, sha
from hmi_decoupled.eval_test import infer_vanilla_probs
from hmi_decoupled.metrics import paired_mcnemar, rich_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--work-1pct", type=str, default=None)
    ap.add_argument("--work-ratios", type=str, default=None)
    ap.add_argument("--data-dir", type=str, default=None)
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    w1 = Path(args.work_1pct).resolve() if args.work_1pct else (project_root / "work_results" / "hmi_decoupled_40ep")
    wr = Path(args.work_ratios).resolve() if args.work_ratios else (project_root / "work_results" / "hmi_decoupled_ratios_40ep")
    data_path = resolve_data_dir(project_root, args.data_dir)
    setup_cuda()

    manifest_path = data_path / "manifest.json"
    assert sha(manifest_path) == MANIFEST_SHA
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    names, levels = manifest["config"]["classes"], manifest["config"]["snrs_db"]
    for fname in ("Signal_test.mat", "Metadata_test.npz"):
        assert sha(data_path / fname) == manifest["files"][fname]["sha256"], fname

    with np.load(data_path / "Metadata_test.npz", allow_pickle=False) as f:
        te_ids, te_y, te_snr = [f[k].ravel().copy() for k in ("sample_id", "Label", "Snr")]
    d = SimpleNamespace(
        names=names,
        levels=levels,
        nv=len(te_ids),
        val_ids=te_ids,
        truth=te_y.astype(np.int64),
        snr=te_snr,
        val=read_mat_signals(data_path, "test", len(te_ids)).cuda(),
    )

    probs_ema, stages = {}, {}

    w0_1_p = resolve_w0_ckpt(project_root)
    if w0_1_p.exists():
        qw1 = infer_vanilla_probs(torch.load(w0_1_p, map_location="cpu", weights_only=False)["model"], d.val)
        probs_ema["w0_sup_1pct"] = qw1
        stages["w0_sup_1pct"] = dict(desc="1% (1,122 L) 20ep Supervised Warm-up", ema=rich_metrics(d, qw1))

    m3_p = w1 / "m3_full" / "last.pt"
    if m3_p.exists():
        ck1 = torch.load(m3_p, map_location="cpu", weights_only=False)
        qt1 = infer_vanilla_probs(ck1["teacher"], d.val)
        qs1 = infer_vanilla_probs(ck1["model"], d.val)
        probs_ema["ssl_1pct"] = qt1
        stages["ssl_1pct"] = dict(
            desc="1% (1,122 L) Single-Space Parallel Decoupled HMI-OT + Balanced EGA-KL",
            ema=rich_metrics(d, qt1),
            student=rich_metrics(d, qs1),
        )

    for ratio, n_lbl in (("5pct", 5610), ("10pct", 11220)):
        w0_p = wr / ratio / f"w0_sup_{ratio}" / f"initialization_w0_{ratio}.pt"
        if w0_p.exists():
            qw = infer_vanilla_probs(torch.load(w0_p, map_location="cpu", weights_only=False)["model"], d.val)
            probs_ema[f"w0_sup_{ratio}"] = qw
            stages[f"w0_sup_{ratio}"] = dict(desc=f"{ratio} ({n_lbl} L) 20ep Supervised Warm-up", ema=rich_metrics(d, qw))

        arm = f"scheme_a_{ratio}"
        ck_p = wr / ratio / arm / "last.pt"
        if ck_p.exists():
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            qt = infer_vanilla_probs(ck["teacher"], d.val)
            qs = infer_vanilla_probs(ck["model"], d.val)
            probs_ema[arm] = qt
            stages[arm] = dict(
                desc=f"{ratio} ({n_lbl} L) Scheme A: 4-Loss Single-Space Parallel Decoupled HMI-OT + Balanced EGA-KL",
                ema=rich_metrics(d, qt),
                student=rich_metrics(d, qs),
            )

    swa_p = wr / "10pct" / "scheme_a_10pct_probed_swa" / "last.pt"
    if swa_p.exists():
        ck_swa = torch.load(swa_p, map_location="cpu", weights_only=False)
        qst = infer_vanilla_probs(ck_swa["teacher"], d.val)
        qss = infer_vanilla_probs(ck_swa["model"], d.val)
        probs_ema["scheme_a_10pct_probed_swa"] = qst
        stages["scheme_a_10pct_probed_swa"] = dict(
            desc="10% (11,220 L) Scheme A + Within-Class Conditional Probe-Weighted L_sup Trajectory SWA",
            ema=rich_metrics(d, qst),
            student=rich_metrics(d, qss),
        )

    paired = {}
    for ssl_k, w0_k in (
        ("ssl_1pct", "w0_sup_1pct"),
        ("scheme_a_5pct", "w0_sup_5pct"),
        ("scheme_a_10pct", "w0_sup_10pct"),
        ("scheme_a_10pct_probed_swa", "w0_sup_10pct"),
    ):
        if ssl_k in probs_ema and w0_k in probs_ema:
            paired[f"{ssl_k}_minus_{w0_k}"] = paired_mcnemar(probs_ema[ssl_k], probs_ema[w0_k], d)
    if "scheme_a_5pct" in probs_ema and "ssl_1pct" in probs_ema:
        paired["scheme_a_5pct_minus_ssl_1pct"] = paired_mcnemar(probs_ema["scheme_a_5pct"], probs_ema["ssl_1pct"], d)
    if "scheme_a_10pct_probed_swa" in probs_ema and "scheme_a_5pct" in probs_ema:
        paired["scheme_a_10pct_probed_swa_minus_scheme_a_5pct"] = paired_mcnemar(
            probs_ema["scheme_a_10pct_probed_swa"], probs_ema["scheme_a_5pct"], d
        )
    if "scheme_a_10pct_probed_swa" in probs_ema and "scheme_a_10pct" in probs_ema:
        paired["scheme_a_10pct_probed_swa_minus_scheme_a_10pct"] = paired_mcnemar(
            probs_ema["scheme_a_10pct_probed_swa"], probs_ema["scheme_a_10pct"], d
        )

    out_p = wr / "test_eval_1_5_10pct.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            dict(
                dataset="radar17_direct_m16_p4_v1",
                test_n=len(te_ids),
                extra_infer_params=0,
                stages=stages,
                paired_mcnemar=paired,
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
