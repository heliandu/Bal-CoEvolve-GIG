"""Standalone 10% Within-Class Conditional Probe-Reliability Weighted L_sup Continuation
and Trajectory Stochastic Weight Averaging (SWA) for `hmi_decoupled`.

Directly continues from a completed 40-epoch 10% Scheme A checkpoint (`10pct/scheme_a_10pct/last.pt`):
  - Matches 5%'s ~6 passes/epoch over L_10% (labeled_per_batch = 62: 31 mild + 31 clean-gated wide-SNR)
  - Weights per-sample labeled CE (`sup_main` & `sup_aux`) by within-class conditional probe reliability:
      w_sup(a) = exp(-beta * u_a) / E_{b: y_b = y_a}[exp(-beta * u_b)]  (exact unit mean 1.0 in all 17 classes)
  - Bit-exact replay audit into unmodified vanilla ThreeHeadModel (`extra_infer_params = 0`, `max_prob_diff == 0.0`).
"""
from __future__ import annotations

import argparse
import gc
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
from torch import nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hmi_decoupled.config import BASE_SEED, NUM_CLASSES, SCHEME_A_CONFIG
from hmi_decoupled.data import (
    GpuStrictBatchAdapter,
    augment_radar,
    augment_radar_trust_snr,
    make_batches,
    resolve_data_dir,
    restore_rng,
    rng_state,
    save_pt,
    setup_cuda,
    sha,
)
from hmi_decoupled.experiment import (
    emit,
    evaluate_with_canaries,
    forward_threehead,
    forward_vanilla,
    save_json,
    strip_to_vanilla_decoupled,
    update_ema,
)
from hmi_decoupled.experiment_ratios import (
    build_scheme_a_ssl,
    ensure_nested_splits,
    read_data_ratio,
    replay_audit_arm,
    sync_bank_z_from_teacher,
    within_class_conditional_probe_weights,
)
from hmi_decoupled.hmi_ot_decoupled import (
    SingleSpaceHMIOTBank,
    balanced_single_space_ega_kl_loss,
    jsd_agreement,
    norm_entropy,
    run_unit_tests,
)
from hmi_decoupled.models import ThreeHeadModel

C = NUM_CLASSES

STAGE_SPECS = {
    "s1": dict(
        arm="scheme_a_10pct_probed_cont",
        source_rel="10pct/scheme_a_10pct/last.pt",
        expected_src_epochs=40,
        base_epoch_offset=40,
        cont_epochs=16,
        warmup_epochs=1,
        labeled_per_batch=62,
        unlabeled_per_batch=97,
        ref_batch_denom=128.0,
        lr_start=0.0010,
        lr_peak=0.0035,
        lr_min=0.0003,
        proj_lr_scale=0.25,
        ema_decay=0.97,
        sup_probe_beta=1.50,
        within_class_sup_norm=False,
        clean_gate_slope=1.0,
        mod_noise_span=1.25,
        sharpen_pbar=False,
        ega_probe_alpha=2.50,
        init_teacher_from_student=False,
        seed=20261210,
    ),
    "s2": dict(
        arm="scheme_a_10pct_probed_s2",
        source_rel="10pct/scheme_a_10pct_probed_cont/last.pt",
        expected_src_epochs=16,
        base_epoch_offset=56,
        cont_epochs=6,
        warmup_epochs=1,
        labeled_per_batch=62,
        unlabeled_per_batch=97,
        ref_batch_denom=128.0,
        lr_start=0.0005,
        lr_peak=0.0014,
        lr_min=0.00012,
        proj_lr_scale=0.25,
        ema_decay=0.995,
        sup_probe_beta=1.80,
        within_class_sup_norm=True,
        clean_gate_slope=1.0,
        mod_noise_span=0.35,
        sharpen_pbar=True,
        ega_probe_alpha=2.50,
        init_teacher_from_student=False,
        seed=20261220,
    ),
    "s3": dict(
        arm="scheme_a_10pct_probed_s3",
        source_rel="10pct/scheme_a_10pct_probed_s2/last.pt",
        expected_src_epochs=6,
        base_epoch_offset=62,
        cont_epochs=8,
        warmup_epochs=1,
        labeled_per_batch=62,
        unlabeled_per_batch=97,
        ref_batch_denom=128.0,
        lr_start=0.00040,
        lr_peak=0.00120,
        lr_min=0.00008,
        proj_lr_scale=0.25,
        ema_decay=0.990,
        sup_probe_beta=1.80,
        within_class_sup_norm=True,
        clean_gate_slope=2.50,
        mod_noise_span=1.45,
        sharpen_pbar=True,
        ega_probe_alpha=2.50,
        init_teacher_from_student=True,
        seed=20261230,
    ),
}


def lr_at_cont_step(c_step: int, per_ep: int, cont_epochs: int, scfg: dict) -> float:
    warm_steps = scfg["warmup_epochs"] * per_ep
    total_steps = cont_epochs * per_ep
    if c_step < warm_steps:
        return scfg["lr_start"] + (scfg["lr_peak"] - scfg["lr_start"]) * (float(c_step + 1) / float(max(warm_steps, 1)))
    prog = min(max(float(c_step - warm_steps) / float(max(total_steps - warm_steps, 1)), 0.0), 1.0)
    return scfg["lr_min"] + (scfg["lr_peak"] - scfg["lr_min"]) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def solve_hmi_ot_stage(bank: SingleSpaceHMIOTBank, z_u_batch: torch.Tensor, p_u_batch: torch.Tensor, cfg: dict, sharpen_pbar: bool):
    if not sharpen_pbar:
        return bank.solve_hmi_ot(
            z_u_batch, p_u_batch, T_g=cfg["ot_T_g"], tau_sem=cfg["ot_tau_sem"], alpha=cfg["ot_alpha"],
            rho_ot=cfg["ot_rho"], max_iters=cfg["ot_max_iters"], proj_tol=cfg["ot_proj_tol"], use_window=True,
        )
    b_u = len(z_u_batch)
    zn = F.normalize(z_u_batch.detach().float(), dim=1)
    pn = p_u_batch.detach().float().clamp_min(1e-12)
    z_q = torch.cat((zn, bank.z_queue[: bank.u_filled]), dim=0) if bank.u_filled > 0 else zn
    p_q = torch.cat((pn, bank.p_queue[: bank.u_filled]), dim=0) if bank.u_filled > 0 else pn
    m = len(z_q)

    p_q_sharp = F.softmax(torch.log(p_q.clamp_min(1e-12)) / 0.25, dim=1)
    p_bar = (0.40 * p_q + 0.60 * p_q_sharp).mean(dim=0, keepdim=True).clamp_min(1e-3)

    log_c, log_c_cond, c_cond, u_anc = bank.anchor_capacity_log_marginal(alpha=cfg["ot_alpha"])
    sim = z_q @ bank.z.T
    p_deb = p_q / p_bar.pow(0.75)
    p_deb = p_deb / p_deb.sum(dim=1, keepdim=True).clamp_min(1e-12)
    log_sem = torch.log(p_deb[:, bank.y] + (1.0 / float(bank.num_classes)))
    log_k = (sim + float(cfg["ot_tau_sem"]) * log_sem) / float(cfg["ot_T_g"])

    rho_anc = float(cfg["ot_rho"])
    eff_mc = math.sqrt(float(m) / float(bank.num_classes)) * (1.0 - rho_anc)
    rho_cls = 1.0 - (1.0 - rho_anc) / (1.0 + eff_mc)
    scale_ratio = eff_mc / (1.0 + eff_mc)

    log_v = torch.zeros((bank.n_l,), device=bank.z.device, dtype=torch.float32)
    log_m = math.log(float(m))
    proj_res, steps_used = float("inf"), 0
    for it in range(1, int(cfg["ot_max_iters"]) + 1):
        steps_used = it
        log_u = -log_m - torch.logsumexp(log_k + (log_v + log_c).unsqueeze(0), dim=1)
        log_col = torch.logsumexp(log_k + log_u.unsqueeze(1), dim=0)
        log_s_c = bank._class_logsumexp(log_c_cond + (1.0 - rho_anc) * log_col)
        log_v_new = -rho_anc * log_col - scale_ratio * log_s_c[bank.y]
        delta = log_v_new - log_v
        proj_res = float((delta - delta.mean()).abs().max().item())
        log_v = log_v_new
        if proj_res < float(cfg["ot_proj_tol"]):
            break

    Q_win = F.softmax(log_k + (log_v + log_c).unsqueeze(0), dim=1)
    q_star_w = Q_win @ bank.y_oh
    q_star_w = q_star_w / q_star_w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    Q_u, q_star = Q_win[:b_u], q_star_w[:b_u]
    pi = q_star.max(dim=1).values

    q_bar = q_star_w.mean(dim=0, keepdim=True).clamp_min(1e-3)
    p_w_aligned = p_q * (q_bar / p_bar).pow(0.75)
    p_w_aligned = p_w_aligned / p_w_aligned.sum(dim=1, keepdim=True).clamp_min(1e-12)
    p_u_aligned = p_w_aligned[:b_u]

    agree_w, _ = jsd_agreement(p_w_aligned, q_star_w)
    agree_u = agree_w[:b_u]
    a_col = (0.5 * agree_u.float().clamp(0.0, 1.0)).unsqueeze(1)
    q_cls_u = (1.0 - a_col) * q_star + a_col * p_u_aligned
    q_cls_u = q_cls_u / q_cls_u.sum(dim=1, keepdim=True).clamp_min(1e-12)

    w_cls = torch.maximum(q_cls_u.max(dim=1).values * agree_u.sqrt(), 0.15 * agree_u).clamp(0.0, 1.0)
    w_ega = (pi * agree_u).clamp(0.0, 1.0)
    top2_w = q_star_w.topk(2, dim=1).values
    gamma_u = ((p_w_aligned.argmax(1) == q_star_w.argmax(1)).float()[:b_u] * agree_u * (top2_w[:b_u, 0] - top2_w[:b_u, 1]).clamp(0.0, 1.0)).clamp(0.0, 1.0)

    col_mass = Q_win.mean(dim=0)
    cls_mass = torch.zeros((bank.num_classes,), device=col_mass.device, dtype=torch.float32)
    cls_mass.index_add_(0, bank.y, col_mass)
    stats = dict(ot_steps=int(steps_used), rho_cls=round(float(rho_cls), 5), proj_res=float(proj_res), class_mass_l1=float((cls_mass - 1.0 / bank.num_classes).abs().sum().item()))
    return Q_u, q_star, q_cls_u, p_u_aligned, pi, agree_u, w_cls, w_ega, gamma_u, c_cond, u_anc, stats


def step_probed_scheme_a(model, teacher, opt, scaler, aug, noise, adapter, l_ids, u_ids, cons_w: float, done: int, bank: SingleSpaceHMIOTBank, scfg: dict):
    cfg = SCHEME_A_CONFIG
    opt.zero_grad(set_to_none=True)
    x_l, y_l, lidx = adapter.labeled_batch(l_ids)
    x_u = adapter.unlabeled_batch(u_ids)
    n_l = len(y_l)
    half_l = n_l // 2

    t_view = augment_radar(torch.cat((x_l, x_u), dim=0), aug, 0.05, 0.15, max_shift=0)
    bn_t_prev = [(m.running_mean.detach().clone(), m.running_var.detach().clone()) for m in teacher.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]

    with torch.no_grad():
        out_t = forward_threehead(teacher, t_view, use_proj=True, n_aux=0)
        p_t_all = out_t["fusion"][:, :C].float().softmax(dim=1)
        z_t_all = F.normalize(out_t["z_m"].float(), dim=1)
        p_u_raw = p_t_all[n_l:]
        anc_z = bank.z.detach().clone()

        x_l_probe = augment_radar(x_l, noise, cfg["probe_noise_std"], cfg["probe_noise_std"], max_shift=0)
        u_l_probe = norm_entropy(forward_threehead(teacher, x_l_probe, use_proj=True, n_aux=0)["fusion"][:, :C].float().softmax(dim=1), C)

        Q_u, q_star, q_cls_u, p_u_aligned, pi, agree_u, w_cls, w_ega, gamma_u, c_cond, u_anc, ot_stats = solve_hmi_ot_stage(
            bank, z_t_all[n_l:], p_u_raw, cfg, sharpen_pbar=bool(scfg["sharpen_pbar"])
        )
        b_c = float(cfg["cons_ot_beta"])
        q_cons_u = (1.0 - b_c) * p_u_aligned + b_c * q_star
        q_cons_u = q_cons_u / q_cons_u.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q_cons_all = torch.cat((p_t_all[:n_l], q_cons_u), dim=0)

        u_l_cur = u_anc[lidx]
        w_l_rel = torch.exp(-float(scfg["ega_probe_alpha"]) * u_l_cur)
        if scfg["within_class_sup_norm"]:
            ws_det = within_class_conditional_probe_weights(bank, u_anc, lidx, beta=float(scfg["sup_probe_beta"]))
            w_sup_raw = torch.exp(-float(scfg["sup_probe_beta"]) * u_l_cur)
        else:
            w_sup_raw = torch.exp(-float(scfg["sup_probe_beta"]) * u_l_cur)
            ws_det = (w_sup_raw / w_sup_raw.mean().clamp_min(1e-6)).detach()

        bank.update_labeled(lidx, z_t_all[:n_l], u_l_probe)
        bank.enqueue_unlabeled(z_t_all[n_l:], p_u_raw)

    s_l_mild = augment_radar(x_l[:half_l], aug, 0.05, cfg["labeled_noise_max"], cfg["labeled_max_shift"])
    if scfg["within_class_sup_norm"]:
        clean_gate = (1.0 - float(scfg["clean_gate_slope"]) * u_l_cur[half_l:]).clamp(0.0, 1.0)
        s_l_second = augment_radar_trust_snr(x_l[half_l:], noise, clean_gate, std_min=0.08, std_max=0.20, extra_span=float(scfg["mod_noise_span"]), u_power=1.35)
    else:
        s_l_second = augment_radar_trust_snr(x_l[half_l:], noise, w_sup_raw[half_l:], std_min=cfg["strong_noise_min"], std_max=cfg["strong_noise_max"], extra_span=float(cfg["trust_noise_span"]), u_power=cfg["trust_noise_power"])
    s_l = torch.cat((s_l_mild, s_l_second), dim=0)

    strong_u = augment_radar_trust_snr(x_u, noise, w_cls, std_min=cfg["strong_noise_min"], std_max=cfg["strong_noise_max"], extra_span=float(cfg["trust_noise_span"]), u_power=cfg["trust_noise_power"])
    out_s = forward_threehead(model, torch.cat((s_l, strong_u), dim=0), use_proj=True, n_aux=n_l)
    logits, other = out_s["fusion"].split(C, dim=1)
    ls = float(cfg["label_smoothing"])

    denom = float(scfg["ref_batch_denom"])
    scale_l = 31.0 / (float(n_l) * denom)
    ce_l_main = F.cross_entropy(logits[:n_l].float(), y_l, reduction="none", label_smoothing=ls)
    sup_main = (ce_l_main * ws_det).sum() * scale_l
    sup_aux = cfg["aux_branch_sup_weight"] * (((F.cross_entropy(out_s["iq_l"].float(), y_l, reduction="none", label_smoothing=ls) + F.cross_entropy(out_s["tfi_l"].float(), y_l, reduction="none", label_smoothing=ls)) * ws_det).sum() * scale_l)
    cons = cons_w * (other.float().softmax(dim=1) - q_cons_all.detach()).square().mean()
    pl = cfg["pl_weight"] * ((-(q_cls_u.detach() * F.log_softmax(logits[n_l:].float(), dim=1)).sum(dim=1) * w_cls.detach()).sum() / denom)
    raw_ega, raw_ega_l, raw_ega_u, _, _ = balanced_single_space_ega_kl_loss(out_s["z_m"], anc_z, y_l, bank.y, c_cond, Q_u, q_star, gamma_u, w_l_rel, w_ega, num_classes=C, temp=cfg["ega_temp"])
    ega = cfg["ega_weight"] * raw_ega
    loss = sup_main + sup_aux + cons + pl + ega

    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    prev = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = int(scaler.get_scale() < prev)
    if not skipped:
        alpha = update_ema(model, teacher, done + 1, float(scfg["ema_decay"]))
        bn_alpha = 1.0 - alpha
        idx = 0
        with torch.no_grad():
            for m_s, m_t in zip(model.modules(), teacher.modules()):
                if isinstance(m_s, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    rm, rv = bn_t_prev[idx]
                    m_t.running_mean.copy_(rm.lerp(m_s.running_mean.detach(), bn_alpha))
                    m_t.running_var.copy_(rv.lerp(m_s.running_var.detach(), bn_alpha))
                    idx += 1
    return dict(sup=float(sup_main.item()), ega_l_raw=float(raw_ega_l.item()), ega_u_raw=float(raw_ega_u.item()), total=float(loss.item()), skipped=skipped, **ot_stats)


@torch.inference_mode()
def build_and_audit_probed_swa(work_root: Path, d) -> dict:
    arm = "scheme_a_10pct_probed_swa"
    arm_dir = work_root / "10pct" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)

    p_s2 = work_root / "10pct" / "scheme_a_10pct_probed_s2" / "last.pt"
    p_s3_best = work_root / "10pct" / "scheme_a_10pct_probed_s3" / "best_val.pt"
    p_s3_last = work_root / "10pct" / "scheme_a_10pct_probed_s3" / "last.pt"
    ck_s2 = torch.load(p_s2, map_location="cpu", weights_only=False)
    ck_s3_best = torch.load(p_s3_best, map_location="cpu", weights_only=False)
    ck_s3_last = torch.load(p_s3_last, map_location="cpu", weights_only=False)

    def avg_sds(sds):
        return {
            k: ((sum(x[k].float() for x in sds) / float(len(sds))).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[-1][k].clone())
            for k in sds[0]
        }

    swa_teacher = avg_sds([ck_s2["model"], ck_s3_best["teacher"], ck_s3_last["teacher"], ck_s3_last["model"]])
    swa_student = avg_sds([ck_s2["model"], ck_s3_last["model"]])

    for role, sd, fn in (("ema", swa_teacher, "swa_ema.npz"), ("student", swa_student, "swa_student.npz")):
        van = ThreeHeadModel(BASE_SEED).cuda()
        van.load_state_dict(strip_to_vanilla_decoupled(sd), strict=True)
        _, rep = evaluate_with_canaries(van, d, is_vanilla=True)
        np.savez_compressed(arm_dir / fn, **rep)
        del van

    save_pt(arm_dir / "last.pt", dict(arm=arm, teacher=swa_teacher, model=swa_student))
    return replay_audit_arm(work_root, f"10pct/{arm}", d, "swa_ema.npz", "swa_student.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["s1", "s2", "s3", "swa"], default="swa")
    ap.add_argument("--mode", choices=["train", "audit"], default="train")
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--data-dir", type=str, default=None)
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "work_results" / "hmi_decoupled_ratios_40ep")
    data_path = resolve_data_dir(project_root, args.data_dir)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run_unit_tests("cuda" if torch.cuda.is_available() else "cpu")
    setup_cuda()
    splits = ensure_nested_splits(project_root, work_root, data_path)
    d = read_data_ratio(work_root, data_path, "10pct", splits["10pct"])

    if args.stage == "swa":
        del d.x
        build_and_audit_probed_swa(work_root, d)
        return

    scfg = STAGE_SPECS[args.stage]
    arm = scfg["arm"]
    cont_epochs = int(scfg["cont_epochs"])
    if args.mode == "audit":
        del d.x
        replay_audit_arm(work_root, f"10pct/{arm}", d, f"cont_epoch{cont_epochs}_ema.npz", f"cont_epoch{cont_epochs}_student.npz")
        return

    adapter = GpuStrictBatchAdapter(d)
    del d.x
    src_ck = torch.load(work_root / scfg["source_rel"], map_location="cpu", weights_only=False)
    w0_weights = torch.load(work_root / "10pct" / "w0_sup_10pct" / "initialization_w0_10pct.pt", map_location="cpu", weights_only=False)["model"]
    model, teacher, _, scaler, _, _, bank = build_scheme_a_ssl(w0_weights, adapter)
    model.load_state_dict(src_ck["model"])
    teacher.load_state_dict(src_ck["model"] if scfg["init_teacher_from_student"] else src_ck["teacher"])
    bank.load_state_dict(src_ck["bank"])

    base_p = [p for n, p in model.named_parameters() if not n.startswith("metric_proj.")]
    proj_p = list(model.metric_proj.parameters())
    opt = torch.optim.SGD([{"params": base_p, "lr": scfg["lr_start"]}, {"params": proj_p, "lr": scfg["lr_start"] * scfg["proj_lr_scale"]}], momentum=0.9, weight_decay=2e-4, nesterov=True)
    aug = torch.Generator(device="cuda").manual_seed(scfg["seed"] + 62000)
    noise = torch.Generator(device="cuda").manual_seed(scfg["seed"] + 1000)

    l_b, u_b, per = make_batches(d.lrows, d.urows, cont_epochs, scfg["seed"], scfg["labeled_per_batch"], scfg["unlabeled_per_batch"])
    arm_dir = work_root / "10pct" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    history, done, best_ema = [], int(src_ck["done"]), -1.0

    for ep in range(cont_epochs):
        t0 = time.monotonic()
        sync_bank_z_from_teacher(bank, teacher, adapter, blend=0.50)
        model.train()
        teacher.train()
        rows = []
        for step in range(ep * per, (ep + 1) * per):
            lr = lr_at_cont_step(step, per, cont_epochs, scfg)
            opt.param_groups[0]["lr"] = lr
            opt.param_groups[1]["lr"] = lr * scfg["proj_lr_scale"]
            r = step_probed_scheme_a(model, teacher, opt, scaler, aug, noise, adapter, l_b[step], u_b[step], SCHEME_A_CONFIG["cons_weight"], done, bank, scfg)
            rows.append(r)
            done += int(not r["skipped"])
        stu_m, stu_p = evaluate_with_canaries(model, d, is_vanilla=False)
        ema_m, ema_p = evaluate_with_canaries(teacher, d, is_vanilla=False)
        if ep + 1 == cont_epochs:
            np.savez_compressed(arm_dir / f"cont_epoch{cont_epochs}_student.npz", **stu_p)
            np.savez_compressed(arm_dir / f"cont_epoch{cont_epochs}_ema.npz", **ema_p)
        if ema_m["accuracy"] > best_ema:
            best_ema = ema_m["accuracy"]
            save_pt(arm_dir / "best_val.pt", dict(cont_epoch=ep + 1, teacher=teacher.state_dict(), model=model.state_dict(), ema_val=ema_m))
        history.append(dict(epoch=scfg["base_epoch_offset"] + ep + 1, cont_epoch=ep + 1, lr=lr, elapsed=round(time.monotonic() - t0, 1), student=stu_m, ema=ema_m))
        save_pt(arm_dir / "last.pt", dict(model=model.state_dict(), teacher=teacher.state_dict(), bank=bank.state_dict(), history=history, done=done))
        save_json(work_root, f"10pct/{arm}/history.json", history)
        emit(work_root, "epoch_complete", arm=arm, epoch=ep + 1, ema_acc=round(ema_m["accuracy"] * 100, 2))

    replay_audit_arm(work_root, f"10pct/{arm}", d, f"cont_epoch{cont_epochs}_ema.npz", f"cont_epoch{cont_epochs}_student.npz")


if __name__ == "__main__":
    main()
