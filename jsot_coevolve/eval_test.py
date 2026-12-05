"""Standalone zero-extra-parameter test evaluator for JS-OT Co-Evolution.

Loads a trained checkpoint, strips train-only branches into an unmodified vanilla single-head
ThreeHeadModel (extra_infer_params = 0), and evaluates on a frozen Direct or Multipath Test split.

Usage:
  python -u jsot_coevolve/eval_test.py \
      --checkpoint /path/to/last.pt \
      --weight-key teacher \
      --dataset-dir /path/to/datasets/radar17_direct_m16_p4_v1 \
      --out test_eval.json
"""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jsot_coevolve.config import BASE_SEED, NUM_CLASSES
from jsot_coevolve.data import EVAL_BATCH, read_mat_signals, setup_cuda, sha
from jsot_coevolve.engine import forward_vanilla, strip_to_vanilla_state_dict
from jsot_coevolve.metrics import compute_ece, compute_nll, pair_rows, risk_coverage_auc
from jsot_coevolve.models import ThreeHeadModel
from sklearn.metrics import f1_score


@torch.inference_mode()
def evaluate_split(model: ThreeHeadModel, x_gpu: torch.Tensor, truth: np.ndarray, snr: np.ndarray, names: list[str], levels: list[int]) -> dict:
    model.eval()
    chunks = []
    for batch in x_gpu.split(EVAL_BATCH):
        logits = forward_vanilla(model, batch)["fusion"]
        chunks.append(logits.float().softmax(dim=1).cpu())
    probs = torch.cat(chunks).numpy()
    assert np.isfinite(probs).all()
    pred = probs.argmax(axis=1)
    hit = pred == truth

    hi = snr >= 0
    mid = (snr >= -6) & (snr <= -2)
    lo = snr <= -8
    vlo = snr <= -10
    u_ent = -(np.clip(probs, 1e-12, 1.0) * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1) / math.log(NUM_CLASSES)

    per_snr = {
        str(s): round(float(hit[snr == s].mean()) * 100, 2)
        for s in levels
        if (snr == s).any()
    }
    per_class = {}
    for ci, cname in enumerate(names):
        cm = truth == ci
        per_class[cname] = dict(
            all=round(float((pred[cm] == ci).mean()) * 100, 2),
            high_ge0=round(float((pred[cm & hi] == ci).mean()) * 100, 2) if (cm & hi).any() else None,
            low_lem8=round(float((pred[cm & lo] == ci).mean()) * 100, 2) if (cm & lo).any() else None,
        )

    return dict(
        n=int(len(truth)),
        extra_infer_params=0,
        accuracy=float(hit.mean()),
        high_ge0_acc=float(hit[hi].mean()),
        mid_m6_m2_acc=float(hit[mid].mean()),
        low_lem8_acc=float(hit[lo].mean()),
        very_low_lem10_acc=float(hit[vlo].mean()) if vlo.any() else None,
        macro_f1=float(f1_score(truth, pred, average="macro")),
        nll=compute_nll(probs, truth),
        ece=compute_ece(probs, truth),
        aurc_maxprob=risk_coverage_auc(probs.max(axis=1), hit),
        aurc_ent=risk_coverage_auc(1.0 - u_ent, hit),
        pair_ge0=pair_rows(truth[hi], pred[hi], names),
        per_snr_pct=per_snr,
        per_class_pct=per_class,
    )


def main():
    parser = argparse.ArgumentParser(description="Zero-Extra-Param Vanilla ThreeHeadModel Test Evaluator")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained last.pt checkpoint")
    parser.add_argument("--weight-key", choices=["teacher", "model"], default="teacher")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Dataset directory containing manifest.json, Signal_test.mat, Metadata_test.npz")
    parser.add_argument("--out", type=str, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    setup_cuda()
    ds = Path(args.dataset_dir).resolve()
    manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8-sig"))
    cfg = manifest["config"]

    for fname in ("Signal_test.mat", "Metadata_test.npz"):
        if fname in manifest.get("files", {}):
            assert sha(ds / fname) == manifest["files"][fname]["sha256"], f"SHA mismatch on {fname}"

    with np.load(ds / "Metadata_test.npz", allow_pickle=False) as f:
        truth = f["Label"].ravel().astype(np.int64).copy()
        snr = f["Snr"].ravel().copy()
    x_test = read_mat_signals(ds, "test", len(truth)).cuda()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw_sd = ckpt[args.weight_key] if isinstance(ckpt, dict) and args.weight_key in ckpt else ckpt
    vanilla = ThreeHeadModel(BASE_SEED).cuda()
    vanilla.load_state_dict(strip_to_vanilla_state_dict(raw_sd), strict=True)

    res = evaluate_split(vanilla, x_test, truth, snr, cfg["classes"], cfg["snrs_db"])
    out_str = json.dumps(res, indent=2, ensure_ascii=False)
    print(out_str)
    if args.out:
        Path(args.out).write_text(out_str, encoding="utf-8")


if __name__ == "__main__":
    main()
