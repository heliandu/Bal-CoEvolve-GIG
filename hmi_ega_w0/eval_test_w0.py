"""Frozen unseen test-set evaluation (37,400 direct-path pulses) for hmi_ega_w0 vs W0 + S1 + S2 + S4.
Strictly loads stripped weights into unmodified vanilla ThreeHeadModel (strict=True, extra_infer_params = 0).
Writes ONLY inside radar17_direct_1pct_hmi_ega_warmup20_40ep_v1/test_eval_vs_s4.json.
"""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

PROJECT = Path("D:/ai_learning/learning_auto_20261107")
TARGET = PROJECT / "radar17_direct_1pct_hmi_ega_warmup20_40ep_v1"
W20 = PROJECT / "radar17_direct_1pct_jsot_warmup20_ablation_40ep_v2"
V3 = PROJECT / "radar17_direct_1pct_jsot_coevolve_v3_40ep_v1"
for p in (str(PROJECT), str(V3), str(W20), str(TARGET)):
    if p not in sys.path:
        sys.path.insert(0, p)


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


w20_exp = load("w20_abl_exp_v2", W20 / "experiment.py")
ev = load("jsot_test_eval", V3 / "eval_jsot_test_remote.py")
v3 = w20_exp.v3
direct = w20_exp.direct


def main():
    direct.shared.setup()
    torch.backends.cudnn.deterministic = True
    manifest = json.loads((direct.DATA / "manifest.json").read_text(encoding="utf-8-sig"))
    names, levels = manifest["config"]["classes"], manifest["config"]["snrs_db"]
    for fname in ("Signal_test.mat", "Metadata_test.npz"):
        assert v3.sha(direct.DATA / fname) == manifest["files"][fname]["sha256"], fname

    with np.load(direct.DATA / "Metadata_test.npz", allow_pickle=False) as f:
        te_ids, te_y, te_snr = [f[k].ravel().copy() for k in ("sample_id", "Label", "Snr")]
    d = SimpleNamespace(
        names=names,
        levels=levels,
        nv=len(te_ids),
        val_ids=te_ids,
        truth=te_y.astype(np.int64),
        snr=te_snr,
        val=direct.DirectData.read("test", len(te_ids)).cuda(),
    )

    def probs_from_state(sd: dict) -> np.ndarray:
        net = v3.ThreeHeadModel(w20_exp.BASE_SEED).cuda()
        net.load_state_dict(v3.strip_to_vanilla_state_dict(sd), strict=True)
        q = ev.infer_probs(net, v3.forward_vanilla, d.val)
        del net
        return q

    probs_ema, probs_stu, stages = {}, {}, {}

    # Load frozen hmi_ega_w0
    ck_hmi = torch.load(TARGET / "hmi_ega_w0" / "last.pt", map_location="cpu", weights_only=False)
    q_hmi_t = probs_from_state(ck_hmi["teacher"])
    q_hmi_s = probs_from_state(ck_hmi["model"])
    probs_ema["hmi_ega_w0"] = q_hmi_t
    probs_stu["hmi_ega_w0"] = q_hmi_s
    stages["hmi_ega_w0"] = dict(
        desc="Zero-Arch-Change HMI-OT + Dual-Native-Space Peer-Core Margin-Gated EGA-KL (0 gig_projector, -17 hparams)",
        ema=ev.compute_full_metrics(d, q_hmi_t),
        student=ev.compute_full_metrics(d, q_hmi_s),
    )

    # Load reference baselines read-only for paired McNemar comparison
    for ref_arm in ("s2_add_jsot", "s4_full_jsot"):
        ck_ref = torch.load(W20 / ref_arm / "last.pt", map_location="cpu", weights_only=False)
        q_rt = probs_from_state(ck_ref["teacher"])
        q_rs = probs_from_state(ck_ref["model"])
        probs_ema[ref_arm] = q_rt
        probs_stu[ref_arm] = q_rs
        stages[ref_arm] = dict(
            desc=w20_exp.ARMS[ref_arm]["desc"],
            ema=ev.compute_full_metrics(d, q_rt),
            student=ev.compute_full_metrics(d, q_rs),
        )

    paired = dict(
        hmi_ega_w0_minus_s2_ema=ev.paired_mcnemar(probs_ema["hmi_ega_w0"], probs_ema["s2_add_jsot"], d),
        hmi_ega_w0_minus_s4_ema=ev.paired_mcnemar(probs_ema["hmi_ega_w0"], probs_ema["s4_full_jsot"], d),
        hmi_ega_w0_minus_s4_stu=ev.paired_mcnemar(probs_stu["hmi_ega_w0"], probs_stu["s4_full_jsot"], d),
    )

    out = dict(
        dataset="radar17_direct_m16_p4_v1",
        test_n=len(te_ids),
        w0_sha256="fca71d0da296de3ba60b4476e8b85757d8e5b823cd0d954d43a4709068727e5f",
        gig_projector_added=False,
        extra_infer_params=0,
        stages=stages,
        paired_mcnemar=paired,
    )
    (TARGET / "test_eval_vs_s4.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    em = stages["hmi_ega_w0"]["ema"]
    sm = stages["hmi_ega_w0"]["student"]
    s4e = stages["s4_full_jsot"]["ema"]
    s4s = stages["s4_full_jsot"]["student"]
    print(json.dumps(dict(
        hmi_ega_w0_test_ema=round(em["accuracy"] * 100, 3),
        hmi_ega_w0_test_stu=round(sm["accuracy"] * 100, 3),
        s4_full_jsot_test_ema=round(s4e["accuracy"] * 100, 3),
        s4_full_jsot_test_stu=round(s4s["accuracy"] * 100, 3),
        hmi_high=round(em["high_accuracy"] * 100, 3),
        hmi_mid=round(em["mid_accuracy"] * 100, 3),
        hmi_low=round(em["low_accuracy"] * 100, 3),
        hmi_vlow=round(em["very_low_accuracy"] * 100, 3),
        hmi_f1=round(em["macro_f1"] * 100, 3),
        hmi_ece=round(em["ece"], 4),
        hmi_nll=round(em["nll"], 4),
        hmi_aurc=round(em["aurc_maxprob"], 4),
        s4_ece=round(s4e["ece"], 4),
        s4_nll=round(s4e["nll"], 4),
        s4_aurc=round(s4e["aurc_maxprob"], 4),
        paired_vs_s4_ema=paired["hmi_ega_w0_minus_s4_ema"],
        paired_vs_s4_stu=paired["hmi_ega_w0_minus_s4_stu"],
        paired_vs_s2_ema=paired["hmi_ega_w0_minus_s2_ema"],
    ), indent=2))


if __name__ == "__main__":
    main()
