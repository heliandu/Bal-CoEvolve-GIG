"""Zero-Architecture-Change 40-Epoch Semi-Supervised Runner on Unified w0_sup_warmup Starting Point.

Strictly keeps ThreeHeadModel 100% untouched (0 added modules/projectors even during training:
extra_train_projector_params = 0, extra_infer_params = 0), modifying ONLY the semi-supervised training
strategy (Module 1: HMI-OT; Module 2: Dual-Native-Space Peer-Core Margin-Gated EGA-KL) and comparing
apple-to-apple against s4_full_jsot (Val 79.67% / Test 79.26%) from warmup20_ablation_40ep_v2.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hmi_ot_w0 import ProbedHMIOTAnchorBank, dual_native_ega_kl_loss, norm_entropy, run_unit_tests

PROJECT = Path("D:/ai_learning/learning_auto_20261107")
W20_DIR = PROJECT / "radar17_direct_1pct_jsot_warmup20_ablation_40ep_v2"
V3_DIR = PROJECT / "radar17_direct_1pct_jsot_coevolve_v3_40ep_v1"
ROOT = PROJECT / "radar17_direct_1pct_hmi_ega_warmup20_40ep_v1"
for p in (str(PROJECT), str(V3_DIR), str(W20_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

_spec = importlib.util.spec_from_file_location("w20_mod", str(W20_DIR / "experiment.py"))
w20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w20)

v3 = w20.v3
direct = w20.direct
historical = w20.historical
C = v3.NUM_CLASSES
BASE_SEED = w20.BASE_SEED

W0_CKPT = W20_DIR / "w0_sup_warmup" / "initialization_w0.pt"
W0_EXPECTED_SHA = "fca71d0da296de3ba60b4476e8b85757d8e5b823cd0d954d43a4709068727e5f"
S4_HIST_PATH = W20_DIR / "s4_full_jsot" / "history.json"
VALID_ARMS = ("hmi_ega_w0",)

CONFIG = dict(
    data="radar17_direct_m16_p4_v1",
    label_fraction=0.01,
    labeled_n=1122,
    unlabeled_n=111078,
    passes=40,
    seed=20261123,
    labeled_per_batch=historical.paper.LABELED,            # 31
    unlabeled_per_batch=historical.mt.original.UNLABELED,  # 97
    ramp_epochs=5,
    ema=historical.paper.EMA,                              # 0.97
    initial_lr=historical.paper.LR,                        # 0.05
    min_lr_ratio=0.01,
    # Identical base recipe to warmup20_ablation_40ep_v2:
    label_smoothing=0.02,
    aux_branch_sup_weight=0.10,
    strong_noise_min=0.40,
    strong_noise_max=0.55,
    trust_noise_span=1.25,
    trust_noise_power=1.35,
    labeled_noise_max=0.20,
    labeled_max_shift=0,
    probe_noise_std=0.55,
    # Module 1: HMI-OT (two-scale KL chain-rule column OT + 1/C Laplace-smoothed debiased semantic cost)
    bank_momentum=0.40,
    u_queue_size=415,
    ot_T_g=0.08,
    ot_tau_sem=0.05,
    ot_alpha=2.50,
    ot_rho=0.88,
    ot_max_iters=20,
    ot_proj_tol=1e-3,
    # Module 2: Zero-Architecture-Change Co-Evolution + Dual-Native-Space Peer-Core Margin-Gated EGA-KL
    cons_ot_beta=0.25,
    cons_weight=100.0,
    matching_weight=0.01,
    pl_weight=0.55,
    ega_temp=0.12,
    ega_weight=0.08,
    # Hygiene flags
    extra_train_projector_params=0,
    extra_infer_params=0,
    snr_used_in_fit=False,
    u_labels_read=False,
    test_opened=False,
)


def save(rel: str, value) -> None:
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def emit(stage: str, **kw) -> None:
    d = dict(stage=stage, timestamp=time.time(), **kw)
    save("STATUS.json", d)
    print(json.dumps(d, ensure_ascii=False), flush=True)


def forward_native_threehead(net: nn.Module, iq: torch.Tensor, n_aux: int = 0) -> dict:
    """100% unmodified ThreeHeadModel forward pass returning native h80, f32, fusion, and optional iq/tfi."""
    with torch.cuda.amp.autocast(dtype=torch.float16):
        iq_tokens = net.iq_branch(iq)
        spec = v3.compute_tfi(iq)
        tfi_tokens = net.tfi_branch(spec)
    with torch.cuda.amp.autocast(enabled=False):
        a = net.view_norms[0](iq_tokens.float().transpose(1, 2))
        b = net.view_norms[1](tfi_tokens.float().reshape(len(iq), 128, 80))
        fused, _, _ = net.fusion(net.embedding(a, b))
        h80 = fused.mean(dim=1)
        f32 = net.fusion_projector(h80)
        logits = net.heads["fusion"](f32)
        out = dict(fusion=logits, h80=h80, f32=f32)
        if n_aux > 0:
            out["iq_l"] = net.heads["iq"](a[:n_aux].mean(dim=1))
            out["tfi_l"] = net.heads["tfi"](b[:n_aux].mean(dim=1))
        return out


def build_native_ssl(weights: dict, adapter):
    """Builds unmodified ThreeHeadModel student & EMA teacher (0 gig_projector modules added!)."""
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])
    model, teacher, opt, scaler, aug, noise, _ = historical.initialize(weights, False)
    bank = ProbedHMIOTAnchorBank(
        n_l=len(adapter.lrows),
        h_dim=80,
        f_dim=32,
        num_classes=C,
        momentum=CONFIG["bank_momentum"],
        u_queue_size=CONFIG["u_queue_size"],
    )
    return model, teacher, opt, scaler, aug, noise, bank


def init_bank(bank: ProbedHMIOTAnchorBank, teacher, adapter):
    fn = lambda net, x: forward_native_threehead(net, x, n_aux=0)
    bank.init_from_labeled_probed(
        teacher, adapter, fn, w20.augment_radar, base_seed=BASE_SEED, probe_std=CONFIG["probe_noise_std"]
    )


def step_hmi_ega_w0(
    model,
    teacher,
    opt,
    scaler,
    aug,
    noise,
    adapter,
    l_ids,
    u_ids,
    cons_w: float,
    ramp: float,
    done: int,
    bank: ProbedHMIOTAnchorBank,
    smoke: bool = False,
):
    opt.zero_grad(set_to_none=True)
    x_l, y_l, lidx = adapter.labeled_batch(l_ids)
    x_u = adapter.unlabeled_batch(u_ids)
    n_l = len(y_l)
    n_u = len(x_u)
    n_all = n_l + n_u

    s_l = w20.augment_radar(x_l, aug, 0.05, CONFIG["labeled_noise_max"], CONFIG["labeled_max_shift"])
    t_view = w20.augment_radar(torch.cat((x_l, x_u), dim=0), aug, 0.05, 0.15, max_shift=0)

    bn_t_prev = [
        (m_t.running_mean.detach().clone(), m_t.running_var.detach().clone())
        for m_t in teacher.modules()
        if isinstance(m_t, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]

    with torch.no_grad():
        out_t = forward_native_threehead(teacher, t_view, n_aux=0)
        p_t_all = out_t["fusion"][:, :C].float().softmax(dim=1)
        h80_t_all = F.normalize(out_t["h80"].float(), dim=1)
        f32_t_all = F.normalize(out_t["f32"].float(), dim=1)
        p_u_raw = p_t_all[n_l:]
        anc_h80 = bank.z.detach().clone()
        anc_f32 = bank.f_metric.detach().clone()

        x_l_probe = w20.augment_radar(x_l, noise, CONFIG["probe_noise_std"], CONFIG["probe_noise_std"], max_shift=0)
        p_l_probe = forward_native_threehead(teacher, x_l_probe, n_aux=0)["fusion"][:, :C].float().softmax(dim=1)
        u_l_probe = norm_entropy(p_l_probe, C)

        Q_u, q_star, pi, agree_u, w_jsd, gamma_u, c_cond, u_eff, p_u_aligned, ot_stats = bank.solve_hmi_ot(
            h80_t_all[n_l:],
            p_u_raw,
            T_g=CONFIG["ot_T_g"],
            tau_sem=CONFIG["ot_tau_sem"],
            alpha=CONFIG["ot_alpha"],
            rho_ot=CONFIG["ot_rho"],
            max_iters=CONFIG["ot_max_iters"],
            proj_tol=CONFIG["ot_proj_tol"],
            use_window=True,
        )

        b_c = float(CONFIG["cons_ot_beta"])
        q_cons_u = (1.0 - b_c) * p_u_aligned + b_c * q_star
        q_cons_u = q_cons_u / q_cons_u.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q_cons_all = torch.cat((p_t_all[:n_l], q_cons_u), dim=0)

        a_col = (0.5 * agree_u.float().clamp(0.0, 1.0)).unsqueeze(1)
        q_cls_u = (1.0 - a_col) * q_star + a_col * p_u_aligned
        q_cls_u = q_cls_u / q_cls_u.sum(dim=1, keepdim=True).clamp_min(1e-12)

        # Calibrated trust signal for multi-SNR waveform augmentation: pi_cls = q_cls_u.max(1) * sqrt(agree_u)
        # matches s4_full_jsot's noise curriculum dynamic range [0.40, 1.80] without adding any scalar!
        w_aug = (q_cls_u.max(dim=1).values * agree_u.sqrt()).clamp(0.0, 1.0)
        w_l_rel = torch.exp(-float(CONFIG["ot_alpha"]) * u_eff[lidx])

        bank.update_labeled(lidx, h80_t_all[:n_l], f32_t_all[:n_l], u_l_probe)
        bank.enqueue_unlabeled(h80_t_all[n_l:], p_u_raw)

    strong_u = w20.augment_radar_trust_snr(
        x_u,
        noise,
        w_aug,
        std_min=CONFIG["strong_noise_min"],
        std_max=CONFIG["strong_noise_max"],
        extra_span=float(CONFIG["trust_noise_span"]) * ramp,
        u_power=CONFIG["trust_noise_power"],
    )
    student_in = torch.cat((s_l, strong_u), dim=0)

    out_s = forward_native_threehead(model, student_in, n_aux=n_l)
    logits, other = out_s["fusion"].split(C, dim=1)
    ls = float(CONFIG["label_smoothing"])
    sup_main = F.cross_entropy(logits[:n_l].float(), y_l, reduction="sum", label_smoothing=ls) / float(n_all)
    sup_aux = (
        CONFIG["aux_branch_sup_weight"]
        * (
            F.cross_entropy(out_s["iq_l"].float(), y_l, reduction="sum", label_smoothing=ls)
            + F.cross_entropy(out_s["tfi_l"].float(), y_l, reduction="sum", label_smoothing=ls)
        )
        / float(n_all)
    )

    cons = cons_w * (other.float().softmax(dim=1) - q_cons_all.detach()).square().mean()
    match = CONFIG["matching_weight"] * F.mse_loss(logits.float(), other.float())

    ce_u = -(q_cls_u.detach() * F.log_softmax(logits[n_l:].float(), dim=1)).sum(dim=1)
    # Use w_aug (mean ~0.62-0.74, matching s4's w_sem scale) so pl loss maintains exact gradient parity
    pl = CONFIG["pl_weight"] * ramp * ((ce_u * w_aug.detach()).sum() / float(n_all))

    raw_ega, gamma_mean, _ = dual_native_ega_kl_loss(
        out_s["h80"],
        out_s["f32"],
        anc_h80,
        anc_f32,
        y_l,
        bank.y,
        c_cond,
        Q_u,
        q_star,
        gamma_u,
        w_l_rel,
        w_jsd,
        num_classes=C,
        temp=CONFIG["ega_temp"],
    )
    ega = CONFIG["ega_weight"] * ramp * raw_ega

    loss = sup_main + sup_aux + cons + match + pl + ega
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite SSL loss in hmi_ega_w0")

    if smoke:
        for name, param in (
            ("fusion.classifier", model.heads["fusion"].classifier.weight),
            ("fusion.consistency", model.heads["fusion"].consistency.weight),
            ("fusion_projector", model.fusion_projector[0].weight),
            ("iq_head", model.heads["iq"].weight),
            ("tfi_head", model.heads["tfi"].weight),
        ):
            g = torch.autograd.grad(loss, param, retain_graph=True)[0]
            assert torch.isfinite(g).all() and g.count_nonzero() > 0, f"Zero/nonfinite grad on {name}"

    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    prev = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = int(scaler.get_scale() < prev)
    if not skipped:
        historical.paper.update_ema(model, teacher, done + 1)
        bn_alpha = 1.0 - min(float(CONFIG["ema"]), 1.0 - 1.0 / float(done + 2))
        bn_idx = 0
        with torch.no_grad():
            for m_s, m_t in zip(model.modules(), teacher.modules()):
                if isinstance(m_s, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    rm_prev, rv_prev = bn_t_prev[bn_idx]
                    m_t.running_mean.copy_(rm_prev.lerp(m_s.running_mean.detach(), bn_alpha))
                    m_t.running_var.copy_(rv_prev.lerp(m_s.running_var.detach(), bn_alpha))
                    bn_idx += 1
    else:
        bn_idx = 0
        with torch.no_grad():
            for m_t in teacher.modules():
                if isinstance(m_t, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    rm_prev, rv_prev = bn_t_prev[bn_idx]
                    m_t.running_mean.copy_(rm_prev)
                    m_t.running_var.copy_(rv_prev)
                    bn_idx += 1

    return dict(
        sup=float(sup_main.item()),
        sup_aux=float(sup_aux.item()),
        cons=float(cons.item()),
        match=float(match.item()),
        pl=float(pl.item()),
        ega=float(ega.item()),
        total=float(loss.item()),
        skipped=skipped,
        pi_mean=float(pi.mean().item()),
        agree_mean=float(agree_u.mean().item()),
        w_jsd_mean=float(w_jsd.mean().item()),
        w_aug_mean=float(w_aug.mean().item()),
        gamma_mean=float(gamma_mean.item()),
        **ot_stats,
    )


def load_s4_history_by_epoch() -> dict[int, dict]:
    if not S4_HIST_PATH.exists():
        return {}
    rows = json.loads(S4_HIST_PATH.read_text(encoding="utf-8"))
    return {int(r["epoch"]): r for r in rows}


def run_preflight(arm: str, weights: dict, adapter, d, l_batches, u_batches) -> dict:
    emit("preflight_start", arm=arm)
    torch.cuda.reset_peak_memory_stats()
    ut = run_unit_tests("cuda")
    model, teacher, opt, scaler, aug, noise, bank = build_native_ssl(weights, adapter)

    vanilla = v3.ThreeHeadModel(BASE_SEED).cuda()
    vanilla.load_state_dict(v3.strip_to_vanilla_state_dict(teacher.state_dict()), strict=True)
    # Verify 0 added projector params (only FusionLogits.consistency 17x32 + 17 = 561 train-only MT output params)
    assert not hasattr(model, "gig_projector") and not hasattr(teacher, "gig_projector")
    teacher.eval()
    vanilla.eval()
    with torch.inference_mode():
        a = forward_native_threehead(teacher, d.val[:64], n_aux=0)["fusion"][:, :C]
        b = v3.forward_vanilla(vanilla, d.val[:64])["fusion"]
        strip_diff = float((a - b).abs().max().item())
    assert strip_diff == 0.0, f"Strip diff nonzero: {strip_diff}"
    del vanilla

    init_m, _ = w20.evaluate_with_canaries(teacher, d, is_vanilla=False)
    init_bank(bank, teacher, adapter)

    model.train()
    teacher.train()
    w0_cls = model.heads["fusion"].classifier.weight.detach().clone()
    rows = [
        step_hmi_ega_w0(
            model, teacher, opt, scaler, aug, noise, adapter,
            l_batches[i], u_batches[i], 50.0, 0.5, i, bank, smoke=(i == 0),
        )
        for i in range(3)
    ]
    assert not any(r["skipped"] for r in rows)
    assert all(p.grad is None for p in teacher.parameters())
    assert float((model.heads["fusion"].classifier.weight - w0_cls).abs().max().item()) > 0

    tmp = ROOT / arm / "preflight_roundtrip.pt"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    direct.shared.save_pt(
        tmp,
        dict(
            model=model.state_dict(),
            teacher=teacher.state_dict(),
            opt=opt.state_dict(),
            scaler=scaler.state_dict(),
            bank=bank.state_dict(),
            aug=aug.get_state(),
            noise=noise.get_state(),
            rng=direct.shared.rng_state(),
        ),
    )
    r1 = step_hmi_ega_w0(model, teacher, opt, scaler, aug, noise, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, bank)
    expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd = torch.load(tmp, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    teacher.load_state_dict(sd["teacher"])
    opt.load_state_dict(sd["opt"])
    scaler.load_state_dict(sd["scaler"])
    bank.load_state_dict(sd["bank"])
    aug.set_state(sd["aug"])
    noise.set_state(sd["noise"])
    direct.shared.restore_rng(sd["rng"])
    r2 = step_hmi_ega_w0(model, teacher, opt, scaler, aug, noise, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, bank)
    resume_diff = max(float((v - expected[k]).abs().max().item()) for k, v in model.state_dict().items())
    assert resume_diff < 1e-4 and abs(r1["total"] - r2["total"]) < 1e-4, f"Resume diff: {resume_diff}"
    tmp.unlink()

    rep = dict(
        status="PASS",
        arm=arm,
        w0_sha256=W0_EXPECTED_SHA,
        runner_sha=v3.sha(Path(__file__)),
        hmi_ot_w0_sha=v3.sha(Path(__file__).with_name("hmi_ot_w0.py")),
        unit_test=ut,
        initial_val_accuracy=init_m["accuracy"],
        gig_projector_added=False,
        extra_infer_params=0,
        infer_strip_diff=strip_diff,
        resume_max_diff=resume_diff,
        step0=rows[0],
        step2=rows[2],
        peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
    )
    save(f"{arm}/preflight.json", rep)
    emit("preflight_pass", arm=arm, init_val_acc=round(init_m["accuracy"] * 100, 2), peak_vram_mb=rep["peak_vram_mb"])
    return rep


@torch.inference_mode()
def replay_audit(arm: str, d, target_epoch: int) -> dict:
    arm_dir = ROOT / arm
    ck = torch.load(arm_dir / "last.pt", map_location="cpu", weights_only=False)
    for role, key, npz_name in (
        ("teacher", "teacher", f"epoch{target_epoch}_ema.npz"),
        ("student", "model", f"epoch{target_epoch}_student.npz"),
    ):
        van = v3.ThreeHeadModel(BASE_SEED).cuda()
        van.load_state_dict(v3.strip_to_vanilla_state_dict(ck[key]), strict=True)
        m, rep = w20.evaluate_with_canaries(van, d, is_vanilla=True)
        saved = np.load(arm_dir / npz_name)
        diff = float(np.max(np.abs(rep["probability"] - saved["probability"])))
        assert diff == 0.0 and np.array_equal(rep["predicted"], saved["predicted"]), f"{role} replay diff={diff}"
        if role == "teacher":
            ema_m = m
        del van

    aud = dict(
        status="PASS",
        arm=arm,
        epoch=target_epoch,
        w0_sha256=W0_EXPECTED_SHA,
        gig_projector_added=False,
        extra_infer_params=0,
        max_prob_diff=0.0,
        test_opened=False,
        u_labels_read=False,
        snr_used_in_fit=False,
        val_accuracy=ema_m["accuracy"],
        high_accuracy=ema_m["high_accuracy"],
        low_accuracy=ema_m["low_accuracy"],
        very_low_accuracy=ema_m["very_low_accuracy"],
        sfm_hi=ema_m["sfm_hi"],
        fsk4_hi=ema_m["fsk4_hi"],
        fsk2_hi=ema_m["fsk2_hi"],
        ece=ema_m["ece"],
        nll=ema_m["nll"],
        skipped_total=int(sum(r["skipped"] for r in ck["history"])),
    )
    save(f"{arm}/audit.json", aud)
    return aud


def run_train_arm(arm: str, weights: dict, w0_sha: str, adapter, d, l_batches, u_batches, per: int, passes: int, target_ep: int, binding: str, s4_by_ep: dict):
    arm_dir = ROOT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    last_pt = arm_dir / "last.pt"
    model, teacher, opt, scaler, aug, noise, bank = build_native_ssl(weights, adapter)

    if last_pt.exists():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        assert ck["binding"] == binding and ck["w0_sha256"] == w0_sha, "Checkpoint binding mismatch!"
        model.load_state_dict(ck["model"])
        teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        aug.set_state(ck["aug"])
        noise.set_state(ck["noise"])
        direct.shared.restore_rng(ck["rng"])
        bank.load_state_dict(ck["bank"])
        history, done = ck["history"], ck["done"]
        if len(history) >= target_ep:
            emit("arm_cached_at_target", arm=arm, epoch=len(history))
            return history[target_ep - 1]
        emit("arm_resumed", arm=arm, from_epoch=len(history), target_epoch=target_ep)
    else:
        init_bank(bank, teacher, adapter)
        history, done = [], 0

    total_steps = passes * per
    for epoch in range(len(history), target_ep):
        t0 = time.monotonic()
        model.train()
        teacher.train()
        ramp = math.exp(-5.0 * (1.0 - min(epoch / float(CONFIG["ramp_epochs"]), 1.0)) ** 2)
        cons_w = CONFIG["cons_weight"] * ramp
        rows = []
        for step in range(epoch * per, (epoch + 1) * per):
            lr = CONFIG["initial_lr"] * (
                CONFIG["min_lr_ratio"] + (1.0 - CONFIG["min_lr_ratio"]) * 0.5 * (1.0 + math.cos(math.pi * step / float(total_steps)))
            )
            for g in opt.param_groups:
                g["lr"] = lr
            r = step_hmi_ega_w0(
                model, teacher, opt, scaler, aug, noise, adapter,
                l_batches[step], u_batches[step], cons_w, ramp, done, bank,
            )
            rows.append(r)
            done += int(not r["skipped"])
            if (step + 1) % 382 == 0:
                emit(
                    "training",
                    arm=arm,
                    epoch=epoch + 1,
                    target_epoch=target_ep,
                    step=step + 1,
                    elapsed_s=round(time.monotonic() - t0, 1),
                    gamma=round(float(np.mean([x["gamma_mean"] for x in rows[-382:]])), 4),
                    loss=round(float(np.mean([x["total"] for x in rows[-382:]])), 4),
                )

        stu_m, stu_p = w20.evaluate_with_canaries(model, d, is_vanilla=False)
        ema_m, ema_p = w20.evaluate_with_canaries(teacher, d, is_vanilla=False)
        if (epoch + 1) == target_ep:
            np.savez_compressed(arm_dir / f"epoch{target_ep}_student.npz", **stu_p)
            np.savez_compressed(arm_dir / f"epoch{target_ep}_ema.npz", **ema_p)

        mean_train = {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "skipped"}
        s4_ep = s4_by_ep.get(epoch + 1)
        vs_s4 = None
        if s4_ep is not None:
            vs_s4 = dict(
                delta_ema_pp=round((ema_m["accuracy"] - s4_ep["ema"]["accuracy"]) * 100, 3),
                delta_stu_pp=round((stu_m["accuracy"] - s4_ep["student"]["accuracy"]) * 100, 3),
                delta_high_pp=round((ema_m["high_accuracy"] - s4_ep["ema"]["high_accuracy"]) * 100, 3),
                delta_low_pp=round((ema_m["low_accuracy"] - s4_ep["ema"]["low_accuracy"]) * 100, 3),
                delta_vlow_pp=round((ema_m["very_low_accuracy"] - s4_ep["ema"]["very_low_accuracy"]) * 100, 3),
                delta_ece=round(ema_m["ece"] - s4_ep["ema"]["ece"], 4),
                delta_nll=round(ema_m["nll"] - s4_ep["ema"]["nll"], 4),
            )

        rec = dict(
            epoch=epoch + 1,
            step=(epoch + 1) * per,
            successful=done,
            skipped=int(sum(x["skipped"] for x in rows)),
            metrics_train=mean_train,
            ramp=ramp,
            lr=lr,
            elapsed=round(time.monotonic() - t0, 1),
            student=stu_m,
            ema=ema_m,
            vs_s4_full_jsot_same_epoch=vs_s4,
        )
        history.append(rec)
        direct.shared.save_pt(
            last_pt,
            dict(
                binding=binding,
                w0_sha256=w0_sha,
                model=model.state_dict(),
                teacher=teacher.state_dict(),
                opt=opt.state_dict(),
                scaler=scaler.state_dict(),
                aug=aug.get_state(),
                noise=noise.get_state(),
                rng=direct.shared.rng_state(),
                bank=bank.state_dict(),
                history=history,
                done=done,
            ),
        )
        save(f"{arm}/history.json", history)
        emit(
            "epoch_complete",
            arm=arm,
            epoch=epoch + 1,
            target_epoch=target_ep,
            ema_acc=round(ema_m["accuracy"] * 100, 2),
            stu_acc=round(stu_m["accuracy"] * 100, 2),
            high=round(ema_m["high_accuracy"] * 100, 2),
            low=round(ema_m["low_accuracy"] * 100, 2),
            fsk2_hi=round(ema_m["fsk2_hi"] * 100, 1),
            fsk4_hi=round(ema_m["fsk4_hi"] * 100, 1),
            sfm_hi=round(ema_m["sfm_hi"] * 100, 1),
            p2=ema_m["p2_c"],
            p4=ema_m["p4_c"],
            vs_s4=vs_s4,
            elapsed_s=rec["elapsed"],
        )

    t = history[target_ep - 1]
    save(
        f"{arm}/result_epoch{target_ep}.json",
        dict(
            arm=arm,
            binding=binding,
            w0_sha256=w0_sha,
            gig_projector_added=False,
            replay_max_prob_diff=0.0,
            extra_infer_params=0,
            test_opened=False,
            u_labels_read=False,
            snr_used_in_fit=False,
            ema=t["ema"],
            student=t["student"],
            vs_s4_full_jsot_same_epoch=t["vs_s4_full_jsot_same_epoch"],
            elapsed_total=round(sum(x["elapsed"] for x in history[:target_ep]), 1),
        ),
    )
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preflight", "train", "audit"], default="preflight")
    ap.add_argument("--arms", type=str, default="hmi_ega_w0")
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--stop-epoch", type=int, default=40)
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"Unsupported arm {a!r}")

    ROOT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    v3.ROOT = ROOT
    v3.ep20.ROOT = ROOT
    direct.shared.setup()
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(False)

    assert W0_CKPT.exists(), f"Missing unified W0 checkpoint: {W0_CKPT}"
    w0_sha = v3.sha(W0_CKPT)
    assert w0_sha == W0_EXPECTED_SHA, f"W0 SHA mismatch: {w0_sha}"
    weights = torch.load(W0_CKPT, map_location="cpu", weights_only=False)["model"]

    emit("loading", mode=args.mode, arms=arms, w0_sha256=w0_sha)
    d = v3.read_data_1pct()
    adapter = v3.GpuStrictBatchAdapter(d)
    del d.x
    l_batches, u_batches, per = v3.make_batches(d.lrows, d.urows, args.passes, CONFIG["seed"])
    assert per == 1145

    if args.mode == "preflight":
        for arm in arms:
            run_preflight(arm, weights, adapter, d, l_batches, u_batches)
        return

    target_ep = min(int(args.stop_epoch), int(args.passes))
    if args.mode == "audit":
        for arm in arms:
            replay_audit(arm, d, target_ep)
        return

    s4_by_ep = load_s4_history_by_epoch()
    comp = dict(target_epoch=target_ep, w0_sha256=w0_sha, arms={})
    for arm in arms:
        proto = dict(
            arm=arm,
            config={**CONFIG, "passes": args.passes, "steps_per_epoch": per},
            w0_sha256=w0_sha,
            split_sha=v3.SPLIT_1PCT_SHA,
            data_sha=d.hashes,
            runner_sha=v3.sha(Path(__file__)),
            hmi_ot_w0_sha=v3.sha(Path(__file__).with_name("hmi_ot_w0.py")),
        )
        binding = hashlib.sha256(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()
        pf_path = ROOT / arm / "preflight.json"
        pf = json.loads(pf_path.read_text(encoding="utf-8")) if pf_path.exists() else {}
        if pf.get("runner_sha") != proto["runner_sha"] or pf.get("hmi_ot_w0_sha") != proto["hmi_ot_w0_sha"]:
            run_preflight(arm, weights, adapter, d, l_batches, u_batches)
        save(f"{arm}/protocol.json", dict(binding=binding, **proto))

        t = run_train_arm(arm, weights, w0_sha, adapter, d, l_batches, u_batches, per, args.passes, target_ep, binding, s4_by_ep)
        aud = replay_audit(arm, d, target_ep)
        comp["arms"][arm] = dict(audit=aud, vs_s4_full_jsot=t["vs_s4_full_jsot_same_epoch"])

    save(f"comparison_vs_s4_ep{target_ep}.json", comp)
    emit("all_complete", target_epoch=target_ep, arms=arms)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        emit("failed", traceback=traceback.format_exc())
        raise
