"""Standalone unseen test-set evaluator (37,400 direct-path pulses) for M3 (m3_full) and M2 (m2_hmi_only).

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

from hmi_decoupled.config import ARM_SPECS, BASE_SEED, W0_EXPECTED_SHA
from hmi_decoupled.data import EVAL_BATCH, MANIFEST_SHA, read_mat_signals, resolve_data_dir, setup_cuda, sha
from hmi_decoupled.experiment import forward_vanilla, strip_to_vanilla_decoupled
from hmi_decoupled.metrics import paired_mcnemar, rich_metrics
from hmi_decoupled.models import ThreeHeadModel


@torch.inference_mode()
def infer_vanilla_probs(state_dict: dict, x_test: torch.Tensor) -> np.ndarray:
    net = ThreeHeadModel(BASE_SEED).cuda()
    net.load_state_dict(strip_to_vanilla_decoupled(state_dict), strict=True)
    net.eval()
    probs = []
    for start in range(0, len(x_test), EVAL_BATCH):
        logits = forward_vanilla(net, x_test[start : start + EVAL_BATCH])["fusion"]
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
    del net
    return np.concatenate(probs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--data-dir", type=str, default=None)
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "work_results" / "hmi_decoupled_40ep")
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
    for arm in ("m3_full", "m2_hmi_only"):
        ck_p = work_root / arm / "last.pt"
        aud_p = work_root / arm / "audit.json"
        if not ck_p.exists():
            continue
        assert aud_p.exists() and json.loads(aud_p.read_text(encoding="utf-8"))["status"] == "PASS"
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        qt = infer_vanilla_probs(ck["teacher"], d.val)
        qs = infer_vanilla_probs(ck["model"], d.val)
        probs_ema[arm] = qt
        stages[arm] = dict(desc=ARM_SPECS[arm]["desc"], ema=rich_metrics(d, qt), student=rich_metrics(d, qs))

    paired = {}
    if "m3_full" in probs_ema and "m2_hmi_only" in probs_ema:
        paired["m3_full_minus_m2_hmi_only_ema"] = paired_mcnemar(probs_ema["m3_full"], probs_ema["m2_hmi_only"], d)

    out = dict(
        dataset="radar17_direct_m16_p4_v1",
        test_n=len(te_ids),
        w0_sha256=W0_EXPECTED_SHA,
        extra_infer_params=0,
        stages=stages,
        paired_mcnemar=paired,
    )
    out_p = work_root / "test_eval_m3_m2.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
