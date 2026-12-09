"""Standalone 40-Epoch Semi-Supervised Runner for Single-Space Parallel Decoupled
HMI-OT + Balanced EGA-KL (M3 Full & M2 HMI-OT Only) on Unified w0_sup_warmup (58.80%).

Usage (Linux / Colab Pro / Windows):
  export PROJECT_ROOT=/path/to/workspace
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  python -u hmi_decoupled/experiment.py --mode preflight --arms m3_full
  python -u hmi_decoupled/experiment.py --mode train --arms m3_full --passes 40 --stop-epoch 40
  python -u hmi_decoupled/experiment.py --mode train --arms m2_hmi_only --passes 40 --stop-epoch 40
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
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

from hmi_decoupled.config import ARM_SPECS, BASE_SEED, CONFIG, DEFAULT_ARM, FUSED_DIM, NUM_CLASSES, W0_EXPECTED_SHA
from hmi_decoupled.data import (
    EVAL_BATCH,
    SPLIT_1PCT_SHA,
    GpuStrictBatchAdapter,
    augment_radar,
    augment_radar_trust_snr,
    make_batches,
    read_data_1pct,
    resolve_w0_ckpt,
    restore_rng,
    rng_state,
    save_pt,
    setup_cuda,
    sha,
)
from hmi_decoupled.hmi_ot_decoupled import (
    SingleSpaceHMIOTBank,
    balanced_single_space_ega_kl_loss,
    build_residual_mlp_projector,
    norm_entropy,
    run_unit_tests,
)
from hmi_decoupled.metrics import rich_metrics
from hmi_decoupled.models import FusionLogits, ThreeHeadModel, tfi

C = NUM_CLASSES


def strip_to_vanilla_decoupled(state_dict: dict) -> dict:
    """Strips train-only metric_proj (if present) and FusionLogits.consistency so state_dict
    loads strict=True into unmodified vanilla single-head ThreeHeadModel (0 extra infer params).
    """
    clean = {}
    for k, v in state_dict.items():
        if k.startswith("metric_proj.") or k.startswith("heads.fusion.consistency."):
            continue
        if k == "heads.fusion.classifier.weight":
            clean["heads.fusion.weight"] = v
        elif k == "heads.fusion.classifier.bias":
            clean["heads.fusion.bias"] = v
        else:
            clean[k] = v
    return clean


def save_json(root: Path, rel: str, value) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def emit(root: Path, stage: str, **kw) -> None:
    d = dict(stage=stage, timestamp=time.time(), **kw)
    save_json(root, "STATUS.json", d)
    print(json.dumps(d, ensure_ascii=False), flush=True)


def forward_vanilla(net: nn.Module, iq: torch.Tensor) -> dict:
    """Pure native single-head ThreeHeadModel forward pass (0 extra inference parameters)."""
    with torch.amp.autocast("cuda", dtype=torch.float16):
        iq_tokens = net.iq_branch(iq)
        spec = tfi(iq)
        tfi_tokens = net.tfi_branch(spec)
    with torch.amp.autocast("cuda", enabled=False):
        a = net.view_norms[0](iq_tokens.float().transpose(1, 2))
        b = net.view_norms[1](tfi_tokens.float().reshape(len(iq), 128, 80))
        fused, _, _ = net.fusion(net.embedding(a, b))
        h80 = fused.mean(dim=1)
        logits = net.heads["fusion"](net.fusion_projector(h80))
        return dict(fusion=logits, h80=h80)


def forward_threehead(net: nn.Module, iq: torch.Tensor, use_proj: bool = True, n_aux: int = 0) -> dict:
    with torch.amp.autocast("cuda", dtype=torch.float16):
        iq_tokens = net.iq_branch(iq)
        spec = tfi(iq)
        tfi_tokens = net.tfi_branch(spec)
    with torch.amp.autocast("cuda", enabled=False):
        a = net.view_norms[0](iq_tokens.float().transpose(1, 2))
        b = net.view_norms[1](tfi_tokens.float().reshape(len(iq), 128, 80))
        fused, _, _ = net.fusion(net.embedding(a, b))
        h80 = fused.mean(dim=1)
        f32 = net.fusion_projector(h80)
        logits = net.heads["fusion"](f32)
        if use_proj:
            delta_z = net.metric_proj(h80)
            z_m = h80 + delta_z
        else:
            delta_z = torch.zeros_like(h80)
            z_m = h80
        out = dict(fusion=logits, h80=h80, z_m=z_m, delta_z=delta_z)
        if n_aux > 0:
            out["iq_l"] = net.heads["iq"](a[:n_aux].mean(dim=1))
            out["tfi_l"] = net.heads["tfi"](b[:n_aux].mean(dim=1))
        return out


@torch.no_grad()
def update_ema(model: nn.Module, teacher: nn.Module, step: int, ema_decay: float = CONFIG["ema"]) -> float:
    alpha = min(float(ema_decay), 1.0 - 1.0 / float(step + 1))
    for online, moving in zip(model.parameters(), teacher.parameters()):
        moving.lerp_(online, 1.0 - alpha)
    return alpha


def _init_base_mean_teacher(weights: dict, initial_lr: float):
    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)
    torch.manual_seed(BASE_SEED)
    torch.cuda.manual_seed_all(BASE_SEED)

    model = ThreeHeadModel(BASE_SEED)
    model.heads["fusion"] = FusionLogits(model.heads["fusion"])
    model.cuda()
    teacher = deepcopy(model).requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9, weight_decay=2e-4, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    aug = torch.Generator(device="cuda").manual_seed(BASE_SEED + 62000)

    prefix = "heads.fusion."
    state = {key: value for key, value in weights.items() if not key.startswith(prefix)}
    for head in ("classifier", "consistency"):
        for name in ("weight", "bias"):
            state[f"{prefix}{head}.{name}"] = weights[prefix + name]
    model.load_state_dict(state)
    teacher.load_state_dict(state)

    noise = torch.Generator(device="cuda").manual_seed(BASE_SEED + 1000)
    return model, teacher, opt, scaler, aug, noise


def build_arm_ssl(arm: str, weights: dict, adapter):
    spec = ARM_SPECS[arm]
    use_proj = bool(spec["use_proj"])
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])
    model, teacher, opt_base, scaler, aug, noise = _init_base_mean_teacher(weights, CONFIG["initial_lr"])

    if use_proj:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(CONFIG["seed"] + 7001)
            model.metric_proj = build_residual_mlp_projector(FUSED_DIM, CONFIG["proj_hidden"], FUSED_DIM).cuda()
        teacher.metric_proj = deepcopy(model.metric_proj).requires_grad_(False)

        base_params = [p for n, p in model.named_parameters() if not n.startswith("metric_proj.")]
        proj_params = list(model.metric_proj.parameters())
        opt = torch.optim.SGD(
            [
                {"params": base_params, "lr": CONFIG["initial_lr"]},
                {"params": proj_params, "lr": CONFIG["initial_lr"] * CONFIG["proj_lr_scale"]},
            ],
            momentum=0.9,
            weight_decay=2e-4,
            nesterov=True,
        )
    else:
        opt = opt_base

    bank = SingleSpaceHMIOTBank(
        n_l=len(adapter.lrows),
        dim=FUSED_DIM,
        num_classes=C,
        momentum=CONFIG["bank_momentum"],
        u_queue_size=CONFIG["u_queue_size"],
    )
    return model, teacher, opt, scaler, aug, noise, bank


def init_bank(arm: str, bank: SingleSpaceHMIOTBank, teacher, adapter):
    spec = ARM_SPECS[arm]
    use_proj = bool(spec["use_proj"])
    fn = lambda net, x: forward_threehead(net, x, use_proj=use_proj, n_aux=0)
    bank.init_from_labeled_probed(
        teacher,
        adapter,
        fn,
        augment_radar,
        feat_key=spec["feat_key"],
        base_seed=BASE_SEED,
        probe_std=CONFIG["probe_noise_std"],
    )


@torch.inference_mode()
def evaluate_with_canaries(net: nn.Module, d, is_vanilla: bool = False):
    was_training = net.training
    net.eval()
    probs = []
    for start in range(0, len(d.val), EVAL_BATCH):
        xb = d.val[start : start + EVAL_BATCH]
        if is_vanilla:
            logits = forward_vanilla(net, xb)["fusion"]
        else:
            logits = forward_threehead(net, xb, use_proj=hasattr(net, "metric_proj"), n_aux=0)["fusion"][:, :C]
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
    if was_training:
        net.train()
    q = np.concatenate(probs, axis=0)
    pred = q.argmax(axis=1).astype(np.int64)
    m = rich_metrics(d, q)
    return m, dict(probability=q.astype(np.float32), predicted=pred)


def step_arm(
    arm: str,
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
    bank: SingleSpaceHMIOTBank,
    smoke: bool = False,
):
    spec = ARM_SPECS[arm]
    use_proj = bool(spec["use_proj"])
    use_ega = bool(spec["use_ega"])
    feat_key = spec["feat_key"]

    opt.zero_grad(set_to_none=True)
    x_l, y_l, lidx = adapter.labeled_batch(l_ids)
    x_u = adapter.unlabeled_batch(u_ids)
    n_l = len(y_l)
    n_u = len(x_u)
    n_all = n_l + n_u

    s_l = augment_radar(x_l, aug, 0.05, CONFIG["labeled_noise_max"], CONFIG["labeled_max_shift"])
    t_view = augment_radar(torch.cat((x_l, x_u), dim=0), aug, 0.05, 0.15, max_shift=0)

    bn_t_prev = [
        (m_t.running_mean.detach().clone(), m_t.running_var.detach().clone())
        for m_t in teacher.modules()
        if isinstance(m_t, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]

    with torch.no_grad():
        out_t = forward_threehead(teacher, t_view, use_proj=use_proj, n_aux=0)
        p_t_all = out_t["fusion"][:, :C].float().softmax(dim=1)
        z_t_all = F.normalize(out_t[feat_key].float(), dim=1)
        p_u_raw = p_t_all[n_l:]
        anc_z = bank.z.detach().clone()

        x_l_probe = augment_radar(x_l, noise, CONFIG["probe_noise_std"], CONFIG["probe_noise_std"], max_shift=0)
        p_l_probe = forward_threehead(teacher, x_l_probe, use_proj=use_proj, n_aux=0)["fusion"][:, :C].float().softmax(dim=1)
        u_l_probe = norm_entropy(p_l_probe, C)

        (
            Q_u,
            q_star,
            q_cls_u,
            p_u_aligned,
            pi,
            agree_u,
            w_cls,
            w_ega,
            gamma_u,
            c_cond,
            u_anc,
            ot_stats,
        ) = bank.solve_hmi_ot(
            z_t_all[n_l:],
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

        w_l_rel = torch.exp(-float(CONFIG["ot_alpha"]) * u_anc[lidx])

        bank.update_labeled(lidx, z_t_all[:n_l], u_l_probe)
        bank.enqueue_unlabeled(z_t_all[n_l:], p_u_raw)

    if use_ega:
        strong_u = augment_radar_trust_snr(
            x_u,
            noise,
            w_cls,
            std_min=CONFIG["strong_noise_min"],
            std_max=CONFIG["strong_noise_max"],
            extra_span=float(CONFIG["trust_noise_span"]) * ramp,
            u_power=CONFIG["trust_noise_power"],
        )
    else:
        strong_u = augment_radar(
            x_u,
            noise,
            CONFIG["strong_noise_min"],
            CONFIG["strong_noise_max"],
            CONFIG["strong_max_shift"],
        )
    student_in = torch.cat((s_l, strong_u), dim=0)

    out_s = forward_threehead(model, student_in, use_proj=use_proj, n_aux=n_l)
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
    pl_w_vec = w_cls if use_ega else w_ega
    pl = CONFIG["pl_weight"] * ramp * ((ce_u * pl_w_vec.detach()).sum() / float(n_all))

    if use_ega:
        raw_ega, raw_ega_l, raw_ega_u, gamma_mean, _ = balanced_single_space_ega_kl_loss(
            out_s["z_m"],
            anc_z,
            y_l,
            bank.y,
            c_cond,
            Q_u,
            q_star,
            gamma_u,
            w_l_rel,
            w_ega,
            num_classes=C,
            temp=CONFIG["ega_temp"],
        )
        ega = CONFIG["ega_weight"] * ramp * raw_ega
        ega_l_val = float(raw_ega_l.item())
        ega_u_val = float(raw_ega_u.item())
        gamma_val = float(gamma_mean.item())
    else:
        ega = logits.sum() * 0.0
        ega_l_val = 0.0
        ega_u_val = 0.0
        gamma_val = float(gamma_u.mean().item())

    loss = sup_main + sup_aux + cons + match + pl + ega
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite SSL loss")

    if smoke:
        if use_proj and use_ega:
            g_ega_proj = torch.autograd.grad(ega, model.metric_proj[-1].weight, retain_graph=True)[0]
            g_ega_back = torch.autograd.grad(ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
            g_ega_fproj = torch.autograd.grad(ega, model.fusion_projector[1].weight, retain_graph=True, allow_unused=True)[0]
            assert torch.isfinite(g_ega_proj).all() and g_ega_proj.count_nonzero() > 0
            assert torch.isfinite(g_ega_back).all() and g_ega_back.count_nonzero() > 0
            assert g_ega_fproj is None, "EGA-KL must be completely decoupled from fusion_projector!"
        check_list = [
            ("fusion.classifier", model.heads["fusion"].classifier.weight),
            ("fusion.consistency", model.heads["fusion"].consistency.weight),
            ("fusion_projector", model.fusion_projector[1].weight),
            ("iq_head", model.heads["iq"].weight),
            ("tfi_head", model.heads["tfi"].weight),
        ]
        if use_proj:
            check_list.append(("metric_proj", model.metric_proj[-1].weight))
        for name, param in check_list:
            g = torch.autograd.grad(loss, param, retain_graph=True)[0]
            assert torch.isfinite(g).all() and g.count_nonzero() > 0, f"Zero/nonfinite grad on {name}"

    with torch.no_grad():
        if use_proj:
            proj_delta_ratio = float(
                (out_s["delta_z"].float().norm(dim=1) / out_s["h80"].float().norm(dim=1).clamp_min(1e-6)).mean().item()
            )
            h_z_cos = float(F.cosine_similarity(out_s["h80"].float(), out_s["z_m"].float(), dim=1).mean().item())
        else:
            proj_delta_ratio = 0.0
            h_z_cos = 1.0

    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    prev = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = int(scaler.get_scale() < prev)
    if not skipped:
        update_ema(model, teacher, done + 1)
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
        ega_l_raw=ega_l_val,
        ega_u_raw=ega_u_val,
        total=float(loss.item()),
        skipped=skipped,
        pi_mean=float(pi.mean().item()),
        agree_mean=float(agree_u.mean().item()),
        w_cls_mean=float(w_cls.mean().item()),
        w_ega_mean=float(w_ega.mean().item()),
        gamma_mean=gamma_val,
        proj_delta_ratio=proj_delta_ratio,
        h_z_cos=h_z_cos,
        **ot_stats,
    )


def run_preflight(work_root: Path, arm: str, weights: dict, adapter, d, l_batches, u_batches) -> dict:
    emit(work_root, "preflight_start", arm=arm)
    use_proj = bool(ARM_SPECS[arm]["use_proj"])
    torch.cuda.reset_peak_memory_stats()
    ut = run_unit_tests("cuda")
    model, teacher, opt, scaler, aug, noise, bank = build_arm_ssl(arm, weights, adapter)

    vanilla = ThreeHeadModel(BASE_SEED).cuda()
    vanilla.load_state_dict(strip_to_vanilla_decoupled(teacher.state_dict()), strict=True)
    teacher.eval()
    vanilla.eval()
    with torch.inference_mode():
        a = forward_threehead(teacher, d.val[:64], use_proj=use_proj, n_aux=0)["fusion"][:, :C]
        b = forward_vanilla(vanilla, d.val[:64])["fusion"]
        strip_diff = float((a - b).abs().max().item())
    assert strip_diff == 0.0, f"Strip diff nonzero: {strip_diff}"
    del vanilla

    init_m, _ = evaluate_with_canaries(teacher, d, is_vanilla=False)
    init_bank(arm, bank, teacher, adapter)

    model.train()
    teacher.train()
    w0_cls = model.heads["fusion"].classifier.weight.detach().clone()
    t0_proj = teacher.metric_proj[-1].weight.detach().clone() if use_proj else None
    rows = [
        step_arm(
            arm, model, teacher, opt, scaler, aug, noise, adapter,
            l_batches[i], u_batches[i], 50.0, 0.5, i, bank, smoke=(i == 0),
        )
        for i in range(3)
    ]
    assert not any(r["skipped"] for r in rows)
    assert all(p.grad is None for p in teacher.parameters())
    assert float((model.heads["fusion"].classifier.weight - w0_cls).abs().max().item()) > 0
    if use_proj:
        assert float((teacher.metric_proj[-1].weight - t0_proj).abs().max().item()) > 0

    tmp = work_root / arm / "preflight_roundtrip.pt"
    save_pt(
        tmp,
        dict(
            model=model.state_dict(),
            teacher=teacher.state_dict(),
            opt=opt.state_dict(),
            scaler=scaler.state_dict(),
            bank=bank.state_dict(),
            aug=aug.get_state(),
            noise=noise.get_state(),
            rng=rng_state(),
        ),
    )
    r1 = step_arm(arm, model, teacher, opt, scaler, aug, noise, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, bank)
    expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd = torch.load(tmp, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    teacher.load_state_dict(sd["teacher"])
    opt.load_state_dict(sd["opt"])
    scaler.load_state_dict(sd["scaler"])
    bank.load_state_dict(sd["bank"])
    aug.set_state(sd["aug"])
    noise.set_state(sd["noise"])
    restore_rng(sd["rng"])
    r2 = step_arm(arm, model, teacher, opt, scaler, aug, noise, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, bank)
    resume_diff = max(float((v - expected[k]).abs().max().item()) for k, v in model.state_dict().items())
    assert resume_diff < 1e-4 and abs(r1["total"] - r2["total"]) < 1e-4, f"Resume diff: {resume_diff}"
    tmp.unlink()

    train_proj_params = int(sum(p.numel() for p in model.metric_proj.parameters())) if use_proj else 0
    rep = dict(
        status="PASS",
        arm=arm,
        spec=ARM_SPECS[arm],
        w0_sha256=W0_EXPECTED_SHA,
        runner_sha=sha(Path(__file__)),
        hmi_ot_decoupled_sha=sha(Path(__file__).with_name("hmi_ot_decoupled.py")),
        unit_test=ut,
        initial_val_accuracy=init_m["accuracy"],
        train_only_metric_proj_params=train_proj_params,
        extra_infer_params=0,
        infer_strip_diff=strip_diff,
        resume_max_diff=resume_diff,
        step0=rows[0],
        step2=rows[2],
        peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
    )
    save_json(work_root, f"{arm}/preflight.json", rep)
    emit(work_root, "preflight_pass", arm=arm, init_val_acc=round(init_m["accuracy"] * 100, 2), peak_vram_mb=rep["peak_vram_mb"])
    return rep


@torch.inference_mode()
def replay_audit(work_root: Path, arm: str, d, target_epoch: int) -> dict:
    arm_dir = work_root / arm
    ck = torch.load(arm_dir / "last.pt", map_location="cpu", weights_only=False)
    for role, key, npz_name in (
        ("teacher", "teacher", f"epoch{target_epoch}_ema.npz"),
        ("student", "model", f"epoch{target_epoch}_student.npz"),
    ):
        van = ThreeHeadModel(BASE_SEED).cuda()
        van.load_state_dict(strip_to_vanilla_decoupled(ck[key]), strict=True)
        m, rep = evaluate_with_canaries(van, d, is_vanilla=True)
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
    save_json(work_root, f"{arm}/audit.json", aud)
    return aud


def run_train_arm(
    work_root: Path,
    arm: str,
    weights: dict,
    w0_sha: str,
    adapter,
    d,
    l_batches,
    u_batches,
    per: int,
    passes: int,
    target_ep: int,
    binding: str,
):
    use_proj = bool(ARM_SPECS[arm]["use_proj"])
    arm_dir = work_root / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    last_pt = arm_dir / "last.pt"
    model, teacher, opt, scaler, aug, noise, bank = build_arm_ssl(arm, weights, adapter)

    if last_pt.exists():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        assert ck["binding"] == binding and ck["w0_sha256"] == w0_sha, "Checkpoint binding mismatch!"
        model.load_state_dict(ck["model"])
        teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        aug.set_state(ck["aug"])
        noise.set_state(ck["noise"])
        restore_rng(ck["rng"])
        bank.load_state_dict(ck["bank"])
        history, done = ck["history"], ck["done"]
        if len(history) >= target_ep:
            emit(work_root, "arm_cached_at_target", arm=arm, epoch=len(history))
            return history[target_ep - 1]
        emit(work_root, "arm_resumed", arm=arm, from_epoch=len(history), target_epoch=target_ep)
    else:
        init_bank(arm, bank, teacher, adapter)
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
            opt.param_groups[0]["lr"] = lr
            if use_proj:
                opt.param_groups[1]["lr"] = lr * CONFIG["proj_lr_scale"]
            r = step_arm(
                arm, model, teacher, opt, scaler, aug, noise, adapter,
                l_batches[step], u_batches[step], cons_w, ramp, done, bank,
            )
            rows.append(r)
            done += int(not r["skipped"])
            if (step + 1) % 382 == 0:
                emit(
                    work_root,
                    "training",
                    arm=arm,
                    epoch=epoch + 1,
                    target_epoch=target_ep,
                    step=step + 1,
                    elapsed_s=round(time.monotonic() - t0, 1),
                    w_ega=round(float(np.mean([x["w_ega_mean"] for x in rows[-382:]])), 4),
                    ega_l=round(float(np.mean([x["ega_l_raw"] for x in rows[-382:]])), 4),
                    ega_u=round(float(np.mean([x["ega_u_raw"] for x in rows[-382:]])), 4),
                    proj_dr=round(float(np.mean([x["proj_delta_ratio"] for x in rows[-382:]])), 4),
                    loss=round(float(np.mean([x["total"] for x in rows[-382:]])), 4),
                )

        stu_m, stu_p = evaluate_with_canaries(model, d, is_vanilla=False)
        ema_m, ema_p = evaluate_with_canaries(teacher, d, is_vanilla=False)
        if (epoch + 1) == target_ep:
            np.savez_compressed(arm_dir / f"epoch{target_ep}_student.npz", **stu_p)
            np.savez_compressed(arm_dir / f"epoch{target_ep}_ema.npz", **ema_p)

        mean_train = {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "skipped"}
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
        )
        history.append(rec)
        save_pt(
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
                rng=rng_state(),
                bank=bank.state_dict(),
                history=history,
                done=done,
            ),
        )
        save_json(work_root, f"{arm}/history.json", history)
        emit(
            work_root,
            "epoch_complete",
            arm=arm,
            epoch=epoch + 1,
            target_epoch=target_ep,
            ema_acc=round(ema_m["accuracy"] * 100, 2),
            stu_acc=round(stu_m["accuracy"] * 100, 2),
            high=round(ema_m["high_accuracy"] * 100, 2),
            low=round(ema_m["low_accuracy"] * 100, 2),
            vlow=round(ema_m["very_low_accuracy"] * 100, 2),
            fsk2_hi=round(ema_m["fsk2_hi"] * 100, 1),
            fsk4_hi=round(ema_m["fsk4_hi"] * 100, 1),
            sfm_hi=round(ema_m["sfm_hi"] * 100, 1),
            ece=round(ema_m["ece"], 4),
            proj_dr=round(mean_train["proj_delta_ratio"], 4),
            elapsed_s=rec["elapsed"],
        )

    t = history[target_ep - 1]
    save_json(
        work_root,
        f"{arm}/result_epoch{target_ep}.json",
        dict(
            arm=arm,
            spec=ARM_SPECS[arm],
            binding=binding,
            w0_sha256=w0_sha,
            extra_infer_params=0,
            replay_max_prob_diff=0.0,
            test_opened=False,
            u_labels_read=False,
            snr_used_in_fit=False,
            ema=t["ema"],
            student=t["student"],
            elapsed_total=round(sum(x["elapsed"] for x in history[:target_ep]), 1),
        ),
    )
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preflight", "train", "audit"], default="preflight")
    ap.add_argument("--arms", type=str, default=DEFAULT_ARM)
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--stop-epoch", type=int, default=40)
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--split-path", type=str, default=None)
    ap.add_argument("--w0-ckpt", type=str, default=None)
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"Unsupported arm {a!r}")

    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "work_results" / "hmi_decoupled_40ep")
    work_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    setup_cuda()
    torch.use_deterministic_algorithms(False)

    w0_ckpt = resolve_w0_ckpt(project_root, args.w0_ckpt)
    assert w0_ckpt.exists(), f"Missing unified W0 checkpoint: {w0_ckpt}"
    w0_sha = sha(w0_ckpt)
    assert w0_sha == W0_EXPECTED_SHA, f"W0 SHA mismatch: {w0_sha}"
    weights = torch.load(w0_ckpt, map_location="cpu", weights_only=False)["model"]

    emit(work_root, "loading", mode=args.mode, arms=arms, w0_sha256=w0_sha)
    d = read_data_1pct(project_root, split_override=args.split_path, data_override=args.data_dir)
    adapter = GpuStrictBatchAdapter(d)
    del d.x
    l_batches, u_batches, per = make_batches(
        d.lrows, d.urows, args.passes, CONFIG["seed"], CONFIG["labeled_per_batch"], CONFIG["unlabeled_per_batch"]
    )
    assert per == 1145

    save_json(
        work_root,
        "split_audit.json",
        dict(
            labeled_n=len(d.lrows),
            unlabeled_n=len(d.urows),
            val_n=d.nv,
            split_sha256=SPLIT_1PCT_SHA,
            u_labels_read=False,
            snr_used_in_fit=False,
            test_opened=False,
        ),
    )

    if args.mode == "preflight":
        for arm in arms:
            run_preflight(work_root, arm, weights, adapter, d, l_batches, u_batches)
        return

    target_ep = min(int(args.stop_epoch), int(args.passes))
    if args.mode == "audit":
        for arm in arms:
            replay_audit(work_root, arm, d, target_ep)
        return

    for arm in arms:
        proto_cfg = {k: v for k, v in CONFIG.items() if k != "stop_epoch"}
        proto = dict(
            arm=arm,
            spec=ARM_SPECS[arm],
            config={**proto_cfg, "passes": args.passes, "steps_per_epoch": per},
            w0_sha256=w0_sha,
            split_sha=SPLIT_1PCT_SHA,
            data_sha=d.hashes,
            runner_sha=sha(Path(__file__)),
            hmi_ot_decoupled_sha=sha(Path(__file__).with_name("hmi_ot_decoupled.py")),
        )
        binding = hashlib.sha256(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()
        pf_path = work_root / arm / "preflight.json"
        pf = json.loads(pf_path.read_text(encoding="utf-8")) if pf_path.exists() else {}
        if pf.get("runner_sha") != proto["runner_sha"] or pf.get("hmi_ot_decoupled_sha") != proto["hmi_ot_decoupled_sha"]:
            run_preflight(work_root, arm, weights, adapter, d, l_batches, u_batches)
        save_json(work_root, f"{arm}/protocol.json", dict(binding=binding, **proto))

        run_train_arm(work_root, arm, weights, w0_sha, adapter, d, l_batches, u_batches, per, args.passes, target_ep, binding)
        replay_audit(work_root, arm, d, target_ep)


if __name__ == "__main__":
    main()
