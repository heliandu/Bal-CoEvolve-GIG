"""Evaluation metrics: per-SNR accuracy, P2/P4 confusion, Macro-F1, NLL, ECE, AURC, paired delta."""
import numpy as np
from sklearn.metrics import f1_score


def pair_rows(y, p, names) -> list[dict]:
    matrix = np.bincount(y * 17 + p, minlength=289).reshape(17, 17)
    return [
        {
            "class": names[k],
            "n": int(matrix[k].sum()),
            "correct": int(matrix[k, k]),
            "to_rival": int(matrix[k, 11 if k == 9 else 9]),
            "to_other": int(matrix[k].sum() - matrix[k, k] - matrix[k, 11 if k == 9 else 9]),
        }
        for k in (9, 11)
    ]


def base_metrics(data, pred) -> dict:
    y = data.truth
    hi = data.snr >= 0
    assert int(hi.sum()) == 10200
    out = dict(
        n=len(y),
        accuracy=float((pred == y).mean()),
        high_n=int(hi.sum()),
        high_accuracy=float((pred[hi] == y[hi]).mean()),
        pair=pair_rows(y[hi], pred[hi], data.names),
        per_snr={},
    )
    for snr in data.levels:
        mask = data.snr == snr
        out["per_snr"][str(snr)] = dict(
            n=int(mask.sum()),
            correct=int((pred[mask] == y[mask]).sum()),
            accuracy=float((pred[mask] == y[mask]).mean()),
            pair=pair_rows(y[mask], pred[mask], data.names),
        )
    return out


def compute_ece(probs, truth, n_bins=15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == truth).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_nll(probs, truth) -> float:
    p_true = np.clip(probs[np.arange(len(truth)), truth], 1e-12, 1.0)
    return float(-np.log(p_true).mean())


def risk_coverage_auc(scores, correct) -> float:
    order = np.argsort(-scores, kind="mergesort")
    c_sorted = correct[order].astype(np.float64)
    cum_correct = np.cumsum(c_sorted)
    ranks = np.arange(1, len(scores) + 1, dtype=np.float64)
    return float((1.0 - cum_correct / ranks).mean())


def rich_metrics(data, probs) -> dict:
    pred = probs.argmax(axis=1)
    base = base_metrics(data, pred)
    y = data.truth
    low_mask = data.snr <= -8
    very_low_mask = data.snr <= -10
    mid_mask = (data.snr > -8) & (data.snr < 0)
    hi_mask = data.snr >= 0
    base["low_n"] = int(low_mask.sum())
    base["low_accuracy"] = float((pred[low_mask] == y[low_mask]).mean())
    base["very_low_n"] = int(very_low_mask.sum())
    base["very_low_accuracy"] = float((pred[very_low_mask] == y[very_low_mask]).mean())
    base["mid_accuracy"] = float((pred[mid_mask] == y[mid_mask]).mean())
    base["macro_f1"] = float(f1_score(y, pred, average="macro"))
    base["low_macro_f1"] = float(f1_score(y[low_mask], pred[low_mask], average="macro"))
    base["high_macro_f1"] = float(f1_score(y[hi_mask], pred[hi_mask], average="macro"))
    base["nll"] = compute_nll(probs, y)
    base["ece"] = compute_ece(probs, y)
    base["low_nll"] = compute_nll(probs[low_mask], y[low_mask])
    base["high_nll"] = compute_nll(probs[hi_mask], y[hi_mask])
    base["aurc_maxprob"] = risk_coverage_auc(probs.max(axis=1), pred == y)
    base["low_aurc_maxprob"] = risk_coverage_auc(probs[low_mask].max(axis=1), pred[low_mask] == y[low_mask])
    return base


def paired_delta(a_probs, ref_probs, d) -> dict:
    a_ok = a_probs.argmax(1) == d.truth
    r_ok = ref_probs.argmax(1) == d.truth
    gt6 = d.snr > -6
    le6 = d.snr <= -6
    lo = d.snr <= -8
    vlo = d.snr <= -10
    hi = d.snr >= 0
    return dict(
        delta_acc_pp=round((float(a_ok.mean()) - float(r_ok.mean())) * 100, 3),
        delta_gt_m6_pp=round((float(a_ok[gt6].mean()) - float(r_ok[gt6].mean())) * 100, 3),
        delta_le_m6_pp=round((float(a_ok[le6].mean()) - float(r_ok[le6].mean())) * 100, 3),
        delta_low_pp=round((float(a_ok[lo].mean()) - float(r_ok[lo].mean())) * 100, 3),
        delta_vlow_pp=round((float(a_ok[vlo].mean()) - float(r_ok[vlo].mean())) * 100, 3),
        delta_high_pp=round((float(a_ok[hi].mean()) - float(r_ok[hi].mean())) * 100, 3),
        all_rescued=int((~r_ok & a_ok).sum()),
        all_harmed=int((r_ok & ~a_ok).sum()),
        low_rescued=int((~r_ok[lo] & a_ok[lo]).sum()),
        low_harmed=int((r_ok[lo] & ~a_ok[lo]).sum()),
    )
