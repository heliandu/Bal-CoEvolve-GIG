"""Live read-only anomaly monitor for w0_sup_warmup + HMI-OT + EGA-KL (hmi_ega_w0 vs s4_full_jsot)."""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rem", HERE / "remote.py")
rem = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="hmi_ega_w0")
    args = ap.parse_args()
    arm = args.arm
    hist_rel = f"{arm}/history.json"

    code = f"""
from pathlib import Path
import base64, json, subprocess as sp
p = Path({rem.TARGET!r})
out = {{}}
for rel in ['STATUS.json', 'active_job.json', {hist_rel!r}]:
    f = p / rel
    if f.exists():
        out[rel] = base64.b64encode(f.read_bytes()).decode()
out['gpu'] = sp.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.free','--format=csv,noheader'], text=True).strip()
print(json.dumps(out))
"""
    payload = json.loads(rem.run(code, timeout=60).strip())
    res_dir = HERE / "results"
    res_dir.mkdir(exist_ok=True)
    for rel in ("STATUS.json", hist_rel):
        if rel in payload:
            dst = res_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(base64.b64decode(payload[rel]))

    status_obj = json.loads(base64.b64decode(payload["STATUS.json"]).decode("utf-8")) if "STATUS.json" in payload else {}
    active_obj = json.loads(base64.b64decode(payload["active_job.json"]).decode("utf-8")) if "active_job.json" in payload else None
    hist = json.loads(base64.b64decode(payload[hist_rel]).decode("utf-8")) if hist_rel in payload else []

    anomalies = []
    recent_summary = []
    for r in hist[-4:]:
        ep = int(r["epoch"])
        mt = r["metrics_train"]
        ema = r["ema"]
        stu = r["student"]
        pm = {x["class"]: x for x in ema["pair"]}
        vs = r.get("vs_s4_full_jsot_same_epoch") or {}

        if r["skipped"] > 2:
            anomalies.append(f"Ep{ep}: AMP skipped={r['skipped']} (>2)")
        if mt["stationarity_res"] > 0.16:
            anomalies.append(f"Ep{ep}: OT stationarity_res={mt['stationarity_res']:.4f} (>0.16)")
        if mt["class_mass_l1"] > 0.12:
            anomalies.append(f"Ep{ep}: class_mass_l1={mt['class_mass_l1']:.4f} (>0.12)")
        if not (0.04 <= mt["gamma_mean"] <= 0.92):
            anomalies.append(f"Ep{ep}: gamma_mean={mt['gamma_mean']:.4f} out of [0.04, 0.92]")
        if mt["u_anc_std"] < 0.10:
            anomalies.append(f"Ep{ep}: anchor uncertainty collapsed u_anc_std={mt['u_anc_std']:.4f} (<0.10)")
        if ep >= 8 and (pm["P2"]["to_other"] > 10 or pm["P4"]["to_other"] > 10):
            anomalies.append(f"Ep{ep}: polyphase leakage P2_oth={pm['P2']['to_other']}, P4_oth={pm['P4']['to_other']}")
        if ep >= 8 and pm["P2"]["correct"] < 470:
            anomalies.append(f"Ep{ep}: P2 recall drop correct={pm['P2']['correct']}/600 (<470)")
        if ep >= 8 and ema["sfm_hi"] < 0.93:
            anomalies.append(f"Ep{ep}: SFM_hi drop={ema['sfm_hi']*100:.2f}% (<93%)")
        if ep >= 12 and ema["fsk4_hi"] < 0.78:
            anomalies.append(f"Ep{ep}: 4FSK_hi stall={ema['fsk4_hi']*100:.2f}% (<78% at Ep>=12)")

        recent_summary.append(
            dict(
                ep=ep,
                ema=round(ema["accuracy"] * 100, 2),
                stu=round(stu["accuracy"] * 100, 2),
                hi=round(ema["high_accuracy"] * 100, 2),
                lo=round(ema["low_accuracy"] * 100, 2),
                vlo=round(ema["very_low_accuracy"] * 100, 2),
                sfm_hi=round(ema["sfm_hi"] * 100, 2),
                fsk4_hi=round(ema["fsk4_hi"] * 100, 2),
                fsk2_hi=round(ema["fsk2_hi"] * 100, 2),
                ece=round(ema["ece"], 4),
                nll=round(ema["nll"], 4),
                p2=f"{pm['P2']['correct']}(oth:{pm['P2']['to_other']})",
                p4=f"{pm['P4']['correct']}(oth:{pm['P4']['to_other']})",
                vs_s4_ema_pp=vs.get("delta_ema_pp"),
                vs_s4_low_pp=vs.get("delta_low_pp"),
                loss=round(mt["total"], 4),
                cons=round(mt["cons"], 4),
                pl=round(mt["pl"], 4),
                ega=round(mt["ega"], 4),
                gamma=round(mt["gamma_mean"], 4),
                w_aug=round(mt["w_aug_mean"], 4),
                u_std=round(mt["u_anc_std"], 4),
                stat_res=round(mt["stationarity_res"], 4),
                mass_l1=round(mt["class_mass_l1"], 4),
                sec=r["elapsed"],
            )
        )

    if len(hist) >= 10:
        d1 = (hist[-1].get("vs_s4_full_jsot_same_epoch") or {}).get("delta_ema_pp", 0.0)
        d2 = (hist[-2].get("vs_s4_full_jsot_same_epoch") or {}).get("delta_ema_pp", 0.0)
        if d1 is not None and d2 is not None and d1 < -0.60 and d2 < -0.60:
            anomalies.append(f"Consecutive EMA regression vs s4_full_jsot: {d2:+.3f}pp, {d1:+.3f}pp")

    report = dict(
        arm=arm,
        health="ANOMALY_DETECTED" if anomalies else "HEALTHY",
        completed_epochs=len(hist),
        active=bool(active_obj),
        live_status=status_obj,
        gpu=payload["gpu"],
        anomalies=anomalies,
        recent_epochs=recent_summary,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
