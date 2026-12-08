"""Zero-training read-only offline A/B comparison on initialization_w0.pt (37,400 val pulses):
Compares s4_full_jsot's ProbedJSOTAnchorBank.solve_js_ot vs ProbedHMIOTAnchorBank.solve_hmi_ot on h80.
"""
import importlib.util
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

PROJECT = Path("D:/ai_learning/learning_auto_20261107")
W20_DIR = PROJECT / "radar17_direct_1pct_jsot_warmup20_ablation_40ep_v2"
V3_DIR = PROJECT / "radar17_direct_1pct_jsot_coevolve_v3_40ep_v1"
for p in (str(PROJECT), str(V3_DIR), str(W20_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

spec = importlib.util.spec_from_file_location("w20_exp", str(W20_DIR / "experiment.py"))
w20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w20)

d = w20.v3.read_data_1pct()
adapter = w20.v3.GpuStrictBatchAdapter(d)
w0_ckpt = W20_DIR / "w0_sup_warmup" / "initialization_w0.pt"
weights = torch.load(w0_ckpt, map_location="cpu", weights_only=False)["model"]

_, teacher, _, _, _, _, bank_jsot = w20.build_ssl(w20.ARMS["s4_full_jsot"], weights, adapter)
w20.init_bank_for_arm(bank_jsot, teacher, adapter, True)
teacher.eval()

y_gpu = torch.as_tensor(d.truth, device="cuda")
hi = torch.as_tensor(d.snr >= 0, device="cuda")
lo = torch.as_tensor(d.snr <= -8, device="cuda")
vlo = torch.as_tensor(d.snr <= -10, device="cuda")
sfm_i = d.names.index("SFM")
fsk4_i = d.names.index("4FSK")
fsk2_i = d.names.index("2FSK")

with torch.inference_mode():
    hs, ps = [], []
    for x in d.val.split(512):
        o = w20.forward_ssl_full(teacher, x, True, n_aux=0)
        hs.append(F.normalize(o["h80"].float(), dim=1))
        ps.append(o["fusion"][:, :17].float().softmax(1))
    hv = torch.cat(hs); pv = torch.cat(ps)
    perm = torch.as_tensor(np.random.default_rng(20261203).permutation(len(hv)), device="cuda")
    inv = torch.argsort(perm)
    hv_s, pv_s = hv[perm], pv[perm]

    # 1) Baseline s4_full_jsot JS-OT
    qt_l, qot_l = [], []
    for s in range(0, len(hv_s), 512):
        _, _, q_ot, _, _, qt, _, _ = bank_jsot.solve_js_ot(
            hv_s[s:s+512], pv_s[s:s+512],
            T_g=0.10, tau_sem=0.05, sem_floor=0.08, alpha=2.50, rho_ot=0.88,
            n_iters=6, topk=32, diff_beta=0.50, con_class_frac=0.14, con_conf_floor=0.90, use_window=False
        )
        qt_l.append(qt); qot_l.append(q_ot)
    qt_all = torch.cat(qt_l)[inv]; qot_all = torch.cat(qot_l)[inv]

    def eval_pred(prob):
        pr = prob.argmax(1)
        cnt = np.bincount(pr.cpu().numpy(), minlength=17)
        return dict(
            all=round(float((pr == y_gpu).float().mean().item())*100, 3),
            hi=round(float((pr[hi] == y_gpu[hi]).float().mean().item())*100, 3),
            lo=round(float((pr[lo] == y_gpu[lo]).float().mean().item())*100, 3),
            vlo=round(float((pr[vlo] == y_gpu[vlo]).float().mean().item())*100, 3),
            sfm_hi=round(float((pr[(y_gpu==sfm_i)&hi] == sfm_i).float().mean().item())*100, 2),
            fsk4_hi=round(float((pr[(y_gpu==fsk4_i)&hi] == fsk4_i).float().mean().item())*100, 2),
            fsk2_hi=round(float((pr[(y_gpu==fsk2_i)&hi] == fsk2_i).float().mean().item())*100, 2),
            cls_std=round(float(cnt.std()), 2),
        )

    # 2) Probed HMI-OT candidates on h80 using exact non-collapsing composite_uncertainty()
    u_eff = bank_jsot.composite_uncertainty()
    raw_cap = torch.exp(-2.50 * u_eff)
    sums = torch.stack([raw_cap[bank_jsot.y == c].sum() for c in range(17)])
    c_cond = (raw_cap / sums[bank_jsot.y].clamp_min(1e-12)).clamp_min(1e-12)
    log_c_cond = torch.log(c_cond)
    log_c = torch.log((c_cond / 17.0).clamp_min(1e-12))
    cls_idx = torch.stack([torch.nonzero(bank_jsot.y == c, as_tuple=False).squeeze(1) for c in range(17)], dim=0)

    cands = {}
    for tag, tg, tsem in [("hmi_0.06_0.045", 0.06, 0.045), ("hmi_0.075_0.05", 0.075, 0.05), ("hmi_0.09_0.05", 0.09, 0.05)]:
        ql, qcl, res_l = [], [], []
        for s in range(0, len(hv_s), 512):
            zb, pb = hv_s[s:s+512], pv_s[s:s+512]
            m = len(zb)
            p_bar = pb.mean(0, keepdim=True).clamp_min(1e-3)
            p_deb = pb / p_bar.sqrt()
            p_deb = p_deb / p_deb.sum(1, keepdim=True).clamp_min(1e-12)
            log_sem = torch.log(p_deb[:, bank_jsot.y] + (1.0 / 17.0))
            log_k = (zb @ bank_jsot.z.T + tsem * log_sem) / tg
            rho_anc = 0.88
            eff_mc = math.sqrt(m / 17.0) * (1.0 - rho_anc)
            sr = eff_mc / (1.0 + eff_mc)
            log_v = torch.zeros((1122,), device="cuda")
            log_m = math.log(float(m))
            for _ in range(20):
                log_u = -log_m - torch.logsumexp(log_k + (log_v + log_c).unsqueeze(0), dim=1)
                log_col = torch.logsumexp(log_k + log_u.unsqueeze(1), dim=0)
                intra = log_c_cond + (1.0 - rho_anc) * log_col
                log_s_c = torch.logsumexp(intra[cls_idx], dim=1)
                log_v_new = -rho_anc * log_col - sr * log_s_c[bank_jsot.y]
                dlt = log_v_new - log_v
                res = float((dlt - dlt.mean()).abs().max().item())
                log_v = log_v_new
                if res < 1e-3:
                    break
            Qw = F.softmax(log_k + (log_v + log_c).unsqueeze(0), dim=1)
            q_st = Qw @ bank_jsot.y_oh
            q_st = q_st / q_st.sum(1, keepdim=True).clamp_min(1e-12)
            q_bar = q_st.mean(0, keepdim=True).clamp_min(1e-3)
            p_al = pb * torch.sqrt(q_bar / p_bar)
            p_al = p_al / p_al.sum(1, keepdim=True).clamp_min(1e-12)
            mc = (0.5 * (p_al + q_st)).clamp_min(1e-12)
            jsd = 0.5 * ((p_al*(p_al.clamp_min(1e-12).log()-mc.log())).sum(1) + (q_st*(q_st.clamp_min(1e-12).log()-mc.log())).sum(1))
            ag = (1.0 - (jsd.clamp(0, math.log(2.0))/math.log(2.0)).sqrt()).clamp(0, 1).square()
            a_col = (0.5 * ag).unsqueeze(1)
            q_cls = (1.0 - a_col) * q_st + a_col * p_al
            ql.append(q_st); qcl.append(q_cls); res_l.append(res)
        cands[tag] = dict(
            q_star=eval_pred(torch.cat(ql)[inv]),
            q_cls=eval_pred(torch.cat(qcl)[inv]),
            stat_res=round(float(np.mean(res_l)), 5),
        )

print(json.dumps(dict(
    raw_w0_model=eval_pred(pv),
    s4_jsot_raw_ot=eval_pred(qot_all),
    s4_jsot_blend=eval_pred(qt_all),
    hmi_candidates=cands,
), indent=2))
