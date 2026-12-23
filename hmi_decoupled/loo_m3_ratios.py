"""Exact Multi-Ratio Runner (5% & 10% Parallel on Single GPU) for Latest LOO-M3 [0.30, 0.50]
(Plan A M3 with Leave-One-Out Clean-Anchored Adaptive Relational Distillation).

Bit-exact hyperparameter & algorithmic parity with `radar17_direct_1pct_m3_planA_rd_loo_s030_050_v1`
(`run_m3_planA_rd_loo_s030_050.py`, SHA256 `8cd8fb28bfe176b14b1578223f9343736bb1b1dfcb633a2aff5fde8c47d036bd`):
  - ZERO hyperparameter modifications (BS=128 = 31 L + 97 U, 40 epochs, initial_lr=0.05, min_lr_ratio=0.01,
    ema=0.97, ramp_epochs=5, aux_branch_sup_weight=0.10, strong_noise=[0.30, 0.50], labeled_noise=[0.05, 0.20],
    t_view=[0.05, 0.15], probe_noise_std=0.55, bank_momentum=0.40, u_queue_size=415, ot_T_g=0.08,
    ot_tau_sem=0.05, ot_alpha=2.50, ot_rho=0.88, cons_weight=100.0, pl_weight=0.55, ega_weight=0.35,
    ega_l_share=0.45, ega_u_share=0.55, rd_temp=0.12).
  - Strictly nested splits L_1% ⊂ L_5% (5,610 L) ⊂ L_10% (11,220 L) with exact per-ratio w0 SHA256 verification.
  - Saves milestone checkpoints (ep8/16/24/30/35/40) and runs bit-exact vanilla ThreeHeadModel replay audits
    at BOTH Epoch 30 and Epoch 40 (`extra_infer_params = 0`, `max_prob_diff == 0.0`, `test_opened = False`).
  - Parallel supervisor (`--ratios 5pct,10pct`) runs 5% and 10% concurrently on one GPU, syncs isolated
    per-ratio outputs to Google Drive, and outputs validation summary + 11-SNR accuracy curve on completion.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hmi_decoupled.data import (
    EVAL_BATCH,
    GpuStrictBatchAdapter,
    augment_radar,
    make_batches,
    read_mat_signals,
    resolve_data_dir,
    restore_rng,
    rng_state,
    save_pt,
    seed_all,
    setup_cuda,
    sha,
)
from hmi_decoupled.f32_relational import f32_adaptive_relational_loss
from hmi_decoupled.hmi_ot_decoupled import SingleSpaceHMIOTBank, norm_entropy, run_unit_tests
from hmi_decoupled.metrics import rich_metrics
from hmi_decoupled.models import FusionLogits, ThreeHeadModel, tfi
from hmi_decoupled.staircase_experiment import ensure_split_2p5pct, ensure_w0_for_ratio
from hmi_decoupled.unified_config import BASE_SEED, MANIFEST_SHA, NUM_CLASSES, SPLIT_SHAS, W0_SHAS
from hmi_decoupled.unified_experiment import forward_vanilla, resolve_split_file, resolve_w0_file

C = NUM_CLASSES
NOISE_SEED = BASE_SEED + 68000  # 20329121 (exact match to historical.base.NOISE_SEED)
SPLIT_2P5PCT_LABELED_CONTENT_SHA = "f6d09d4a899783bb4dff036a0fe5bbc446309014809bfc0ac136608c1f77cae8"
SPLIT_2P5PCT_UNLABELED_CONTENT_SHA = "b2bb5b008a7fb0bbe7d054a29d245bc6b72958462da10145ff80e9b8c7d5a3ca"

RATIO_META = {
    "1pct": dict(fraction=0.01, per_class=66, labeled_n=1122, unlabeled_n=111078),
    "2p5pct": dict(fraction=0.025, per_class=165, labeled_n=2805, unlabeled_n=109395),
    "5pct": dict(fraction=0.05, per_class=330, labeled_n=5610, unlabeled_n=106590),
    "10pct": dict(fraction=0.10, per_class=660, labeled_n=11220, unlabeled_n=100980),
}

# Exact unmodified hyperparameters from run_m3_planA_rd_loo_s030_050.py
CONFIG = dict(
    data="radar17_direct_m16_p4_v1",
    passes=40,
    seed=20261123,
    probe_seed_offset=31337,
    labeled_per_batch=31,
    unlabeled_per_batch=97,
    ramp_epochs=5,
    ema=0.97,
    initial_lr=0.05,
    min_lr_ratio=0.01,
    label_smoothing=0.02,
    aux_branch_sup_weight=0.10,
    matching_weight=0.0,
    strong_noise_min=0.30,
    strong_noise_max=0.50,
    strong_max_shift=0,
    labeled_noise_max=0.20,
    labeled_max_shift=0,
    probe_noise_std=0.55,
    bank_momentum=0.40,
    u_queue_size=415,
    ot_T_g=0.08,
    ot_tau_sem=0.05,
    ot_alpha=2.50,
    ot_rho=0.88,
    ot_max_iters=20,
    ot_proj_tol=1e-3,
    cons_weight=100.0,
    pl_weight=0.55,
    ega_weight=0.35,
    ega_l_share=0.45,
    ega_u_share=0.55,
    rd_mode="anchor",
    rd_temp=0.12,
    rd_gate="pi",
    rd_use_capacity_prior=False,
    extra_infer_params=0,
    snr_used_in_fit=False,
    u_labels_read=False,
    test_opened=False,
)


def atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def save_json(root: Path, rel: str, value) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.15 * (attempt + 1))


def sync_from_drive(work_root: Path, drive_sync_dir: Path | None, arm: str) -> None:
    if drive_sync_dir is None:
        return
    src_dir = drive_sync_dir / arm
    dst_dir = work_root / arm
    if (dst_dir / "last.pt").exists() or not (src_dir / "last.pt").exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file() and not item.name.endswith(".tmp"):
            atomic_copy_file(item, dst_dir / item.name)
    print(f"[drive-sync] Restored {arm} from {src_dir}", flush=True)


def sync_to_drive(work_root: Path, drive_sync_dir: Path | None, arm: str, ratio: str) -> None:
    if drive_sync_dir is None:
        return
    drive_sync_dir.mkdir(parents=True, exist_ok=True)
    src_dir = work_root / arm
    dst_dir = drive_sync_dir / arm
    if src_dir.exists():
        dst_dir.mkdir(parents=True, exist_ok=True)
        for item in src_dir.iterdir():
            if not item.is_file() or item.name.endswith(".tmp"):
                continue
            dst_f = dst_dir / item.name
            # Immutable milestone snapshots (ep8/16/24/30/35.pt, epoch*.npz) only need copying once
            if item.name.startswith("ep") and item.name.endswith(".pt") and dst_f.exists() and dst_f.stat().st_size == item.stat().st_size:
                continue
            if item.name.startswith("epoch") and item.name.endswith(".npz") and dst_f.exists() and dst_f.stat().st_size == item.stat().st_size:
                continue
            atomic_copy_file(item, dst_f)
    for name in (f"STATUS_{arm}.json", f"nested_split_audit_{ratio}.json"):
        src_f = work_root / name
        if src_f.exists():
            atomic_copy_file(src_f, drive_sync_dir / name)


def emit(work_root: Path, arm: str, stage: str, **kw) -> None:
    d = dict(stage=stage, timestamp=time.time(), arm=arm, **kw)
    save_json(work_root, f"STATUS_{arm}.json", d)
    save_json(work_root, f"{arm}/STATUS.json", d)
    print(json.dumps(d, ensure_ascii=False), flush=True)


def loo_clean_anchored_relational_loss(
    f_s: torch.Tensor,
    n_l: int,
    lidx: torch.Tensor,
    y_l: torch.Tensor,
    z_t_l: torch.Tensor,
    z_anc: torch.Tensor,
    f_anc: torch.Tensor,
    bank_y: torch.Tensor,
    y_oh: torch.Tensor,
    c_cond: torch.Tensor,
    w_l_rel: torch.Tensor,
    Q_u: torch.Tensor,
    q_star: torch.Tensor,
    pi_u: torch.Tensor,
    p_u: torch.Tensor,
    *,
    temp: float = 0.12,
    t_g: float = 0.08,
    l_share: float = 0.45,
    u_share: float = 0.55,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact LOO clean-anchored + unlabeled OT relational distillation on f32."""
    raw_u, u_stats = f32_adaptive_relational_loss(
        f_s,
        n_l,
        f_anc,
        y_oh,
        c_cond,
        Q_u,
        q_star,
        pi_u,
        p_u=p_u,
        mode="anchor",
        temp=temp,
        use_capacity_prior=False,
        gate="pi",
    )

    f_l = F.normalize(f_s[:n_l].float(), dim=1)
    anc = F.normalize(f_anc.detach().float(), dim=1)
    sim_l = (f_l @ anc.T) / float(temp)

    row_ar = torch.arange(n_l, device=f_s.device)
    self_mask = torch.zeros_like(sim_l, dtype=torch.bool)
    self_mask[row_ar, lidx] = True
    sim_l = sim_l.masked_fill(self_mask, -1e9)
    log_s_l = F.log_softmax(sim_l, dim=1)

    same_cls = (y_l.unsqueeze(1) == bank_y.detach().unsqueeze(0)) & (~self_mask)
    zt = F.normalize(z_t_l.detach().float(), dim=1)
    za = F.normalize(z_anc.detach().float(), dim=1)
    log_c = torch.log(c_cond.detach().float().clamp_min(1e-12)).unsqueeze(0)
    sim_t_l = (zt @ za.T) / float(t_g) + log_c
    sim_t_l = sim_t_l.masked_fill(~same_cls, -1e9)
    t_l = F.softmax(sim_t_l, dim=1)
    log_t_l = torch.log(t_l.clamp_min(1e-8))
    kl_l = (t_l * (log_t_l - log_s_l)).sum(dim=1)
    wl = w_l_rel.detach().float().clamp(0.0, 1.0)
    raw_l = (kl_l * wl).sum() / float(n_l)

    loss = float(l_share) * raw_l + float(u_share) * raw_u
    with torch.no_grad():
        stats = dict(
            **u_stats,
            rd_l_kl=kl_l.detach().mean(),
            rd_l_raw=raw_l.detach(),
            rd_u_raw=raw_u.detach(),
        )
    return loss, stats


def check_loo_relational(device: torch.device | str = "cuda") -> dict:
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(20261223)
    n_l, n_u, n_anc, c = 10, 16, 68, 17
    f_s = torch.randn((n_l + n_u, 32), device=dev, generator=g, requires_grad=True)
    z_t_l = F.normalize(torch.randn((n_l, 80), device=dev, generator=g), dim=1).requires_grad_(True)
    z_anc = F.normalize(torch.randn((n_anc, 80), device=dev, generator=g), dim=1).requires_grad_(True)
    f_anc = F.normalize(torch.randn((n_anc, 32), device=dev, generator=g), dim=1).requires_grad_(True)
    bank_y = torch.arange(n_anc, device=dev) % c
    y_oh = F.one_hot(bank_y, c).float()
    lidx = torch.arange(n_l, device=dev)
    y_l = bank_y[lidx]
    c_cond = torch.full((n_anc,), 1.0 / (n_anc // c), device=dev, requires_grad=True)
    w_l_rel = torch.full((n_l,), 0.85, device=dev, requires_grad=True)
    Q_u = F.softmax(torch.randn((n_u, n_anc), device=dev, generator=g), dim=1).requires_grad_(True)
    q_star = (Q_u.detach() @ y_oh).requires_grad_(True)
    pi_u = torch.full((n_u,), 0.8, device=dev, requires_grad=True)
    p_u = F.softmax(torch.randn((n_u, c), device=dev, generator=g), dim=1).requires_grad_(True)

    loss, _ = loo_clean_anchored_relational_loss(
        f_s, n_l, lidx, y_l, z_t_l, z_anc, f_anc, bank_y, y_oh, c_cond, w_l_rel, Q_u, q_star, pi_u, p_u,
        temp=CONFIG["rd_temp"], t_g=CONFIG["ot_T_g"], l_share=CONFIG["ega_l_share"], u_share=CONFIG["ega_u_share"],
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    g_fs = torch.autograd.grad(loss, f_s, retain_graph=True)[0]
    g_l_norm = float(g_fs[:n_l].norm().item())
    g_u_norm = float(g_fs[n_l:].norm().item())
    assert g_l_norm > 0 and g_u_norm > 0 and torch.isfinite(g_fs).all()
    for name, t in [
        ("z_t_l", z_t_l), ("z_anc", z_anc), ("f_anc", f_anc), ("c_cond", c_cond),
        ("w_l_rel", w_l_rel), ("Q_u", Q_u), ("q_star", q_star), ("pi_u", pi_u),
    ]:
        assert torch.autograd.grad(loss, t, retain_graph=True, allow_unused=True)[0] is None, f"Leaked grad into {name}!"

    z_anc2 = z_anc.detach().clone()
    f_anc2 = f_anc.detach().clone()
    z_anc2[lidx[0]] = -z_anc2[lidx[0]]
    f_anc2[lidx[0]] = -f_anc2[lidx[0]]
    w0_only = torch.zeros_like(w_l_rel)
    w0_only[0] = 1.0
    la, _ = loo_clean_anchored_relational_loss(
        f_s, n_l, lidx, y_l, z_t_l, z_anc, f_anc, bank_y, y_oh, c_cond, w0_only, Q_u, q_star, pi_u, p_u,
        temp=CONFIG["rd_temp"], t_g=CONFIG["ot_T_g"], l_share=1.0, u_share=0.0,
    )
    lb, _ = loo_clean_anchored_relational_loss(
        f_s, n_l, lidx, y_l, z_t_l, z_anc2, f_anc2, bank_y, y_oh, c_cond, w0_only, Q_u, q_star, pi_u, p_u,
        temp=CONFIG["rd_temp"], t_g=CONFIG["ot_T_g"], l_share=1.0, u_share=0.0,
    )
    diff = abs(float(la.item()) - float(lb.item()))
    assert diff < 1e-6, f"LOO self-anchor mask failed: diff={diff}"
    return dict(status="PASS", loo_self_invariance_diff=diff, grad_norm_l_vs_u=[round(g_l_norm, 4), round(g_u_norm, 4)])


class HMIOTWithF32Anchors(SingleSpaceHMIOTBank):
    def __init__(self, *args, f32_dim: int = 32, **kwargs):
        super().__init__(*args, **kwargs)
        self.f32_dim = int(f32_dim)
        self.f_anc = torch.zeros((self.n_l, self.f32_dim), device=self.device, dtype=torch.float32)

    @torch.inference_mode()
    def init_from_labeled_probed(
        self, teacher, adapter, forward_fn, augment_fn,
        feat_key: str = "h80", base_seed: int = 20261121, probe_std: float = 0.55,
    ) -> None:
        super().init_from_labeled_probed(
            teacher, adapter, forward_fn, augment_fn,
            feat_key=feat_key, base_seed=base_seed, probe_std=probe_std,
        )
        was_training = teacher.training
        teacher.eval()
        fs = []
        xl_all = adapter.x[adapter.lrows_gpu]
        for start in range(0, len(xl_all), 256):
            xb = xl_all[start : start + 256]
            fs.append(F.normalize(forward_fn(teacher, xb)["f32"].float(), dim=1))
        self.f_anc.copy_(torch.cat(fs, dim=0))
        if was_training:
            teacher.train()

    @torch.no_grad()
    def update_labeled_f32(self, lidx: torch.Tensor, f_new: torch.Tensor) -> None:
        m = self.momentum
        fn = F.normalize(f_new.detach().float(), dim=1)
        self.f_anc[lidx] = F.normalize(m * self.f_anc[lidx] + (1.0 - m) * fn, dim=1)

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["f_anc"] = self.f_anc.detach().cpu()
        return sd

    def load_state_dict(self, sd: dict) -> None:
        super().load_state_dict(sd)
        self.f_anc.copy_(sd["f_anc"].to(self.device))


def strip_to_vanilla_decoupled(state_dict: dict) -> dict:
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


def forward_threehead(net: nn.Module, iq: torch.Tensor, n_aux: int = 0) -> dict:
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
        out = dict(fusion=logits, h80=h80, f32=f32)
        if n_aux > 0:
            out["iq_l"] = net.heads["iq"](a[:n_aux].mean(dim=1))
            out["tfi_l"] = net.heads["tfi"](b[:n_aux].mean(dim=1))
        return out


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
            logits = forward_threehead(net, xb, n_aux=0)["fusion"][:, :C]
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
    if was_training:
        net.train()
    q = np.concatenate(probs, axis=0)
    pred = q.argmax(axis=1).astype(np.int64)
    m = rich_metrics(d, q)
    costas_i = list(d.names).index("Costas")
    hi_costas = (d.snr >= 0) & (d.truth == costas_i)
    m["costas_hi"] = float((pred[hi_costas] == costas_i).mean())
    pairs = {x["class"]: x["correct"] for x in m.get("pair", [])}
    m["p2_c"] = int(pairs.get("P2", 0))
    m["p4_c"] = int(pairs.get("P4", 0))
    return m, dict(probability=q.astype(np.float32), predicted=pred)


@torch.no_grad()
def update_ema_params(model: nn.Module, teacher: nn.Module, step: int) -> float:
    alpha = min(float(CONFIG["ema"]), 1.0 - 1.0 / float(step + 1))
    for online, moving in zip(model.parameters(), teacher.parameters()):
        moving.lerp_(online, 1.0 - alpha)
    return alpha


def build_ssl(weights: dict, adapter):
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])

    # Exact parity with historical.initialize(weights, False) -> mt.original.initialize -> paper.make_models
    seed_all(BASE_SEED)
    model = ThreeHeadModel(BASE_SEED)
    model.heads["fusion"] = FusionLogits(model.heads["fusion"])
    model.cuda()
    teacher = deepcopy(model).requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=CONFIG["initial_lr"], momentum=0.9, weight_decay=2e-4, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    aug = torch.Generator(device="cuda").manual_seed(BASE_SEED + 62000)

    prefix = "heads.fusion."
    state = {key: value for key, value in weights.items() if not key.startswith(prefix)}
    for head in ("classifier", "consistency"):
        for name in ("weight", "bias"):
            state[f"{prefix}{head}.{name}"] = weights[prefix + name]
    model.load_state_dict(state)
    teacher.load_state_dict(state)

    noise = torch.Generator(device="cuda").manual_seed(NOISE_SEED)
    probe_gen = torch.Generator(device="cuda").manual_seed(int(CONFIG["seed"]) + int(CONFIG["probe_seed_offset"]))
    bank = HMIOTWithF32Anchors(
        n_l=len(adapter.lrows),
        dim=80,
        f32_dim=32,
        num_classes=C,
        momentum=CONFIG["bank_momentum"],
        u_queue_size=CONFIG["u_queue_size"],
    )
    return model, teacher, opt, scaler, aug, noise, probe_gen, bank


def init_bank(bank: HMIOTWithF32Anchors, teacher, adapter) -> None:
    bank.init_from_labeled_probed(
        teacher, adapter, lambda net, x: forward_threehead(net, x, n_aux=0), augment_radar,
        feat_key="h80", base_seed=BASE_SEED, probe_std=CONFIG["probe_noise_std"],
    )


def step_m3_loo(
    model, teacher, opt, scaler, aug, noise, probe_gen, adapter,
    l_ids, u_ids, cons_w: float, ramp: float, done: int, bank: HMIOTWithF32Anchors, smoke: bool = False,
) -> dict:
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
        out_t = forward_threehead(teacher, t_view, n_aux=0)
        p_t_all = out_t["fusion"][:, :C].float().softmax(dim=1)
        z_t_all = F.normalize(out_t["h80"].float(), dim=1)
        p_u_raw = p_t_all[n_l:]
        anc_z = bank.z.detach().clone()
        anc_f32 = bank.f_anc.detach().clone()

        x_l_probe = augment_radar(x_l, probe_gen, CONFIG["probe_noise_std"], CONFIG["probe_noise_std"], max_shift=0)
        p_l_probe = forward_threehead(teacher, x_l_probe, n_aux=0)["fusion"][:, :C].float().softmax(dim=1)
        u_l_probe = norm_entropy(p_l_probe, C)

        (
            Q_u, q_star, _q_cls_u, _p_u_aligned, pi, _agree_u,
            _w_cls, _w_ega, _gamma_u, c_cond, u_anc, ot_stats,
        ) = bank.solve_hmi_ot(
            z_t_all[n_l:], p_u_raw,
            T_g=CONFIG["ot_T_g"], tau_sem=CONFIG["ot_tau_sem"], alpha=CONFIG["ot_alpha"],
            rho_ot=CONFIG["ot_rho"], max_iters=CONFIG["ot_max_iters"], proj_tol=CONFIG["ot_proj_tol"],
            use_window=True,
        )
        w_l_rel = torch.exp(-float(CONFIG["ot_alpha"]) * u_anc[lidx])
        q_cons_all = p_t_all
        bank.update_labeled(lidx, z_t_all[:n_l], u_l_probe)
        bank.update_labeled_f32(lidx, out_t["f32"][:n_l])
        bank.enqueue_unlabeled(z_t_all[n_l:], p_u_raw)

    strong_u = augment_radar(
        x_u, noise, CONFIG["strong_noise_min"], CONFIG["strong_noise_max"], CONFIG["strong_max_shift"],
    )
    out_s = forward_threehead(model, torch.cat((s_l, strong_u), dim=0), n_aux=n_l)
    logits, other = out_s["fusion"].split(C, dim=1)
    ls = float(CONFIG["label_smoothing"])

    sup_main = F.cross_entropy(logits[:n_l].float(), y_l, reduction="sum", label_smoothing=ls) / float(n_all)
    sup_aux = (
        float(CONFIG["aux_branch_sup_weight"])
        * (
            F.cross_entropy(out_s["iq_l"].float(), y_l, reduction="sum", label_smoothing=ls)
            + F.cross_entropy(out_s["tfi_l"].float(), y_l, reduction="sum", label_smoothing=ls)
        )
        / float(n_all)
    )
    cons = float(cons_w) * (other.float().softmax(dim=1) - q_cons_all.detach()).square().mean()
    ce_u = -(q_star.detach() * F.log_softmax(logits[n_l:].float(), dim=1)).sum(dim=1)
    pl = float(CONFIG["pl_weight"]) * float(ramp) * ((ce_u * pi.detach()).sum() / float(n_all))

    raw_ega, rd_diag = loo_clean_anchored_relational_loss(
        out_s["f32"], n_l, lidx, y_l, z_t_all[:n_l], anc_z, anc_f32, bank.y, bank.y_oh, c_cond, w_l_rel,
        Q_u, q_star, pi, p_u_raw,
        temp=CONFIG["rd_temp"], t_g=CONFIG["ot_T_g"], l_share=CONFIG["ega_l_share"], u_share=CONFIG["ega_u_share"],
    )
    ega = float(CONFIG["ega_weight"]) * float(ramp) * raw_ega

    loss = sup_main + sup_aux + cons + pl + ega
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite SSL loss")

    if smoke:
        g_rd_f32 = torch.autograd.grad(raw_ega, out_s["f32"], retain_graph=True)[0]
        g_rd_fp = torch.autograd.grad(raw_ega, model.fusion_projector[1].weight, retain_graph=True)[0]
        g_rd_fus = torch.autograd.grad(raw_ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
        g_rd_cls = torch.autograd.grad(raw_ega, model.heads["fusion"].classifier.weight, retain_graph=True, allow_unused=True)[0]
        g_rd_cons = torch.autograd.grad(raw_ega, model.heads["fusion"].consistency.weight, retain_graph=True, allow_unused=True)[0]
        assert torch.isfinite(g_rd_f32[:n_l]).all() and g_rd_f32[:n_l].count_nonzero() > 0, "LOO labeled slice missing grad!"
        assert torch.isfinite(g_rd_f32[n_l:]).all() and g_rd_f32[n_l:].count_nonzero() > 0, "Unlabeled slice missing grad!"
        assert torch.isfinite(g_rd_fp).all() and g_rd_fp.count_nonzero() > 0
        assert torch.isfinite(g_rd_fus).all() and g_rd_fus.count_nonzero() > 0
        assert g_rd_cls is None and g_rd_cons is None, "RD leaked grad into classifier/consistency heads!"
        for name, param in (
            ("fusion.classifier", model.heads["fusion"].classifier.weight),
            ("fusion.consistency", model.heads["fusion"].consistency.weight),
            ("fusion_projector", model.fusion_projector[1].weight),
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
        update_ema_params(model, teacher, done + 1)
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
        pl=float(pl.item()),
        ega=float(ega.item()),
        rd_l_raw=float(rd_diag["rd_l_raw"].item()),
        rd_u_raw=float(rd_diag["rd_u_raw"].item()),
        rd_cls_agree=float(rd_diag["rd_cls_agree"].item()),
        total=float(loss.item()),
        skipped=skipped,
        pi_mean=float(pi.mean().item()),
        ot_steps=float(ot_stats.get("ot_steps", 0)),
        class_mass_l1=float(ot_stats.get("class_mass_l1", 0.0)),
    )


def verify_nested_splits(project_root: Path, splits_dir: str | None, work_root: Path, ratio: str) -> dict:
    p1 = resolve_split_file(project_root, "1pct", splits_dir)
    p5 = resolve_split_file(project_root, "5pct", splits_dir)
    p10 = resolve_split_file(project_root, "10pct", splits_dir)
    for r, p in (("1pct", p1), ("5pct", p5), ("10pct", p10)):
        assert sha(p) == SPLIT_SHAS[r], f"Split SHA mismatch on {r}: {sha(p)}"
    s1 = np.load(p1, allow_pickle=False)
    s5 = np.load(p5, allow_pickle=False)
    s10 = np.load(p10, allow_pickle=False)
    assert np.intersect1d(s1["labeled_id"], s5["labeled_id"]).size == 1122
    assert np.intersect1d(s5["labeled_id"], s10["labeled_id"]).size == 5610
    aud = dict(
        split_1pct_sha=SPLIT_SHAS["1pct"],
        split_5pct_sha=SPLIT_SHAS["5pct"],
        split_10pct_sha=SPLIT_SHAS["10pct"],
        l1_in_l5=1122,
        l5_in_l10=5610,
        snr_used_in_fit=False,
        u_labels_read=False,
        test_opened=False,
    )
    save_json(work_root, f"nested_split_audit_{ratio}.json", aud)
    return aud


def load_ratio_data(
    project_root: Path,
    ratio: str,
    data_dir: str | None,
    splits_dir: str | None,
    work_root: Path | None = None,
    drive_sync_dir: Path | None = None,
):
    rspec = RATIO_META[ratio]
    data_path = resolve_data_dir(project_root, data_dir)
    manifest_path = data_path / "manifest.json"
    assert sha(manifest_path) == MANIFEST_SHA, f"manifest SHA mismatch at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    cfg = manifest["config"]
    assert cfg["channel"]["paths"] == 1 and cfg["channel"]["delay_samples"] == 0

    hashes = {}
    for sp in ("train", "val"):
        for name in (f"Signal_{sp}.mat", f"Metadata_{sp}.npz"):
            fpath = data_path / name
            h = sha(fpath)
            assert h == manifest["files"][name]["sha256"], name
            hashes[name] = h

    with np.load(data_path / "Metadata_train.npz", allow_pickle=False) as f:
        train_ids = f["sample_id"].ravel().copy()
        train_labels = f["Label"].ravel().astype(np.int64).copy()
        train_keys = f["clean_hash"].ravel().copy()
        index = {int(v): i for i, v in enumerate(train_ids)}

    if ratio == "2p5pct":
        assert work_root is not None, "work_root required for 2p5pct split generation"
        base_meta = dict(train_ids=train_ids, train_labels=train_labels, id_to_row=index)
        sp_path, sp_sha = ensure_split_2p5pct(
            base_meta, project_root, splits_dir, work_root, drive_sync_dir=drive_sync_dir
        )
    else:
        sp_path = resolve_split_file(project_root, ratio, splits_dir)
        sp_sha = sha(sp_path)
        assert sp_sha == SPLIT_SHAS[ratio], f"Split SHA mismatch for {ratio}: {sp_sha}"

    with np.load(sp_path, allow_pickle=False) as f:
        lids, uids = f["labeled_id"].copy(), f["unlabeled_id"].copy()
    if ratio == "2p5pct":
        lid_sha = hashlib.sha256(np.ascontiguousarray(lids, dtype="<u8").tobytes()).hexdigest()
        uid_sha = hashlib.sha256(np.ascontiguousarray(uids, dtype="<u8").tobytes()).hexdigest()
        assert lid_sha == SPLIT_2P5PCT_LABELED_CONTENT_SHA, f"2.5% labeled_id content SHA mismatch: {lid_sha}"
        assert uid_sha == SPLIT_2P5PCT_UNLABELED_CONTENT_SHA, f"2.5% unlabeled_id content SHA mismatch: {uid_sha}"
    lrows = np.array([index[int(v)] for v in lids], dtype=np.int64)
    urows = np.array([index[int(v)] for v in uids], dtype=np.int64)
    yl = train_labels[lrows].copy()

    assert len(lrows) == rspec["labeled_n"] and len(urows) == rspec["unlabeled_n"]
    assert np.unique(lrows).size == rspec["labeled_n"] and np.unique(urows).size == rspec["unlabeled_n"]
    assert not np.intersect1d(lrows, urows).size
    assert np.array_equal(np.bincount(yl, minlength=C), np.full(C, rspec["per_class"]))

    with np.load(data_path / "Metadata_val.npz", allow_pickle=False) as f:
        val_ids, yv, snr_v, val_keys = [f[k].ravel().copy() for k in ("sample_id", "Label", "Snr", "clean_hash")]
    assert not np.intersect1d(train_ids, val_ids).size
    assert not np.intersect1d(train_keys, val_keys).size

    hashes[f"split_{ratio}.npz"] = sp_sha
    hashes["manifest.json"] = sha(manifest_path)

    return SimpleNamespace(
        ratio=ratio,
        names=cfg["classes"],
        levels=cfg["snrs_db"],
        n=len(train_ids),
        nv=len(val_ids),
        lrows=lrows,
        urows=urows,
        y=torch.as_tensor(yl, device="cuda"),
        val_ids=val_ids,
        truth=yv.astype(np.int64),
        snr=snr_v,
        x=read_mat_signals(data_path, "train", len(train_ids)).cuda(),
        val=read_mat_signals(data_path, "val", len(val_ids)).cuda(),
        hashes=hashes,
        split_sha=sp_sha,
    )


@torch.inference_mode()
def replay_audit_ckpt(work_root: Path, arm: str, ratio: str, w0_sha: str, d, ckpt_path: Path, target_epoch: int) -> dict:
    arm_dir = work_root / arm
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for role, key, npz_name in (
        ("teacher", "teacher", f"epoch{target_epoch}_ema.npz"),
        ("student", "model", f"epoch{target_epoch}_student.npz"),
    ):
        van = ThreeHeadModel(BASE_SEED).cuda()
        van.load_state_dict(strip_to_vanilla_decoupled(ck[key]), strict=True)
        m, rep = evaluate_with_canaries(van, d, is_vanilla=True)
        saved = np.load(arm_dir / npz_name)
        diff = float(np.max(np.abs(rep["probability"] - saved["probability"])))
        assert diff == 0.0 and np.array_equal(rep["predicted"], saved["predicted"]), f"{role} ep{target_epoch} replay diff={diff}"
        if role == "teacher":
            ema_m = m
        del van

    aud = dict(
        status="PASS",
        arm=arm,
        ratio=ratio,
        epoch=target_epoch,
        w0_sha256=w0_sha,
        split_sha=d.split_sha,
        extra_infer_params=0,
        max_prob_diff=0.0,
        test_opened=False,
        u_labels_read=False,
        snr_used_in_fit=False,
        val_accuracy=ema_m["accuracy"],
        high_accuracy=ema_m["high_accuracy"],
        mid_accuracy=ema_m["mid_accuracy"],
        low_accuracy=ema_m["low_accuracy"],
        sfm_hi=ema_m["sfm_hi"],
        fsk4_hi=ema_m["fsk4_hi"],
        fsk2_hi=ema_m["fsk2_hi"],
        costas_hi=ema_m["costas_hi"],
        ece=ema_m["ece"],
        nll=ema_m["nll"],
        skipped_total=int(sum(r["skipped"] for r in ck["history"])),
    )
    save_json(work_root, f"{arm}/audit_ep{target_epoch}.json", aud)
    if target_epoch == CONFIG["passes"]:
        save_json(work_root, f"{arm}/audit.json", aud)
    return aud


def run_single_ratio(
    ratio: str,
    work_root: Path,
    project_root: Path,
    data_dir: str | None,
    splits_dir: str | None,
    weights_dir: str | None,
    drive_sync_dir: Path | None,
    preflight_only: bool = False,
) -> None:
    arm = f"loo_m3_{ratio}"
    arm_dir = work_root / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    sync_from_drive(work_root, drive_sync_dir, arm)

    verify_nested_splits(project_root, splits_dir, work_root, ratio)
    emit(work_root, arm, "loading_tensors", ratio=ratio)
    d = load_ratio_data(project_root, ratio, data_dir, splits_dir, work_root=work_root, drive_sync_dir=drive_sync_dir)
    adapter = GpuStrictBatchAdapter(d)

    if ratio == "2p5pct":
        # Check if cached w0_sup_2p5pct already exists in sibling Drive folder to avoid recomputing
        if drive_sync_dir is not None and not (work_root / "w0_sup_2p5pct" / "initialization_w0_2p5pct.pt").exists():
            for sibling in (drive_sync_dir / "w0_sup_2p5pct", drive_sync_dir.parent / "results_clean_staircase_38ep" / "w0_sup_2p5pct"):
                if (sibling / "initialization_w0_2p5pct.pt").exists() and (sibling / "result_w0_2p5pct.json").exists():
                    atomic_copy_file(sibling / "initialization_w0_2p5pct.pt", work_root / "w0_sup_2p5pct" / "initialization_w0_2p5pct.pt")
                    atomic_copy_file(sibling / "result_w0_2p5pct.json", work_root / "w0_sup_2p5pct" / "result_w0_2p5pct.json")
                    break
        w0_ckpt, w0_sha = ensure_w0_for_ratio(work_root, ratio, adapter, d, d.split_sha, drive_sync_dir=drive_sync_dir)
    else:
        w0_ckpt = resolve_w0_file(project_root, ratio, weights_dir)
        w0_sha = sha(w0_ckpt)
        assert w0_sha == W0_SHAS[ratio], f"W0 SHA mismatch on {ratio}: {w0_sha} != {W0_SHAS[ratio]}"
    weights = torch.load(w0_ckpt, map_location="cpu", weights_only=False)["model"]
    del d.x

    passes = int(CONFIG["passes"])
    l_batches, u_batches, per = make_batches(
        d.lrows, d.urows, passes, CONFIG["seed"],
        labeled_per_batch=CONFIG["labeled_per_batch"],
        unlabeled_per_batch=CONFIG["unlabeled_per_batch"],
    )

    cfg_full = {
        **CONFIG,
        "ratio": ratio,
        "label_fraction": RATIO_META[ratio]["fraction"],
        "labeled_n": RATIO_META[ratio]["labeled_n"],
        "unlabeled_n": RATIO_META[ratio]["unlabeled_n"],
        "steps_per_epoch": per,
    }

    # Preflight
    if not (arm_dir / "preflight.json").exists():
        emit(work_root, arm, "preflight_start", ratio=ratio, steps_per_ep=per)
        torch.cuda.reset_peak_memory_stats()
        ut = run_unit_tests("cuda")
        loo_ut = check_loo_relational("cuda")
        m_pf, t_pf, o_pf, sc_pf, a_pf, n_pf, pg_pf, b_pf = build_ssl(weights, adapter)

        van = ThreeHeadModel(BASE_SEED).cuda()
        van.load_state_dict(strip_to_vanilla_decoupled(t_pf.state_dict()), strict=True)
        t_pf.eval()
        van.eval()
        with torch.inference_mode():
            va = forward_threehead(t_pf, d.val[:64], n_aux=0)["fusion"][:, :C]
            vb = forward_vanilla(van, d.val[:64])["fusion"]
            strip_diff = float((va - vb).abs().max().item())
        assert strip_diff == 0.0, f"Strip diff nonzero: {strip_diff}"
        del van

        init_m, _ = evaluate_with_canaries(t_pf, d, is_vanilla=False)
        init_bank(b_pf, t_pf, adapter)

        m_pf.train()
        t_pf.train()
        f_anc_before = b_pf.f_anc.detach().clone()
        rows = [
            step_m3_loo(
                m_pf, t_pf, o_pf, sc_pf, a_pf, n_pf, pg_pf, adapter,
                l_batches[i], u_batches[i], 50.0, 0.5, i, b_pf, smoke=(i == 0),
            )
            for i in range(3)
        ]
        assert not any(r["skipped"] for r in rows)
        assert all(p.grad is None for p in t_pf.parameters())
        assert float((b_pf.f_anc - f_anc_before).abs().max().item()) > 0

        tmp = arm_dir / "_preflight_roundtrip.pt"
        save_pt(
            tmp,
            dict(
                model=m_pf.state_dict(), teacher=t_pf.state_dict(), opt=o_pf.state_dict(),
                scaler=sc_pf.state_dict(), bank=b_pf.state_dict(), aug=a_pf.get_state(),
                noise=n_pf.get_state(), probe_gen=pg_pf.get_state(), rng=rng_state(),
            ),
        )
        r1 = step_m3_loo(m_pf, t_pf, o_pf, sc_pf, a_pf, n_pf, pg_pf, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, b_pf)
        expected = {k: v.detach().clone() for k, v in m_pf.state_dict().items()}
        sd = torch.load(tmp, map_location="cpu", weights_only=False)
        m_pf.load_state_dict(sd["model"]); t_pf.load_state_dict(sd["teacher"])
        o_pf.load_state_dict(sd["opt"]); sc_pf.load_state_dict(sd["scaler"])
        b_pf.load_state_dict(sd["bank"]); a_pf.set_state(sd["aug"])
        n_pf.set_state(sd["noise"]); pg_pf.set_state(sd["probe_gen"])
        restore_rng(sd["rng"])
        r2 = step_m3_loo(m_pf, t_pf, o_pf, sc_pf, a_pf, n_pf, pg_pf, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, b_pf)
        resume_diff = max(float((v - expected[k]).abs().max().item()) for k, v in m_pf.state_dict().items())
        assert resume_diff < 1e-4 and abs(r1["total"] - r2["total"]) < 1e-4, f"Resume diff: {resume_diff}"
        tmp.unlink(missing_ok=True)

        peak_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
        rep = dict(
            status="PASS",
            arm=arm,
            ratio=ratio,
            config=cfg_full,
            w0_sha256=w0_sha,
            split_sha=d.split_sha,
            runner_sha=sha(Path(__file__)),
            unit_test=ut,
            loo_relational_unit_test=loo_ut,
            initial_val_accuracy=init_m["accuracy"],
            extra_infer_params=0,
            infer_strip_diff=strip_diff,
            resume_max_diff=resume_diff,
            mean_sup=round(float(np.mean([r["sup"] for r in rows])), 4),
            mean_sup_aux=round(float(np.mean([r["sup_aux"] for r in rows])), 4),
            mean_cons=round(float(np.mean([r["cons"] for r in rows])), 4),
            mean_pl=round(float(np.mean([r["pl"] for r in rows])), 4),
            mean_ega=round(float(np.mean([r["ega"] for r in rows])), 4),
            mean_rd_l=round(float(np.mean([r["rd_l_raw"] for r in rows])), 4),
            mean_rd_u=round(float(np.mean([r["rd_u_raw"] for r in rows])), 4),
            peak_vram_mb=peak_mb,
            test_opened=False,
        )
        save_json(work_root, f"{arm}/preflight.json", rep)
        emit(
            work_root, arm, "preflight_pass", ratio=ratio,
            w0_val=round(init_m["accuracy"] * 100, 2), peak_vram_mb=peak_mb,
            loo_diff=loo_ut["loo_self_invariance_diff"], resume_diff=round(resume_diff, 7),
        )
        sync_to_drive(work_root, drive_sync_dir, arm, ratio)
        del m_pf, t_pf, o_pf, sc_pf, b_pf
        torch.cuda.empty_cache()

    if preflight_only:
        return

    proto = dict(
        arm=arm,
        ratio=ratio,
        config=cfg_full,
        w0_sha256=w0_sha,
        split_sha=d.split_sha,
        data_sha=d.hashes,
        runner_sha=sha(Path(__file__)),
    )
    binding = hashlib.sha256(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()
    save_json(work_root, f"{arm}/protocol.json", dict(binding=binding, **proto))

    last_pt = arm_dir / "last.pt"
    model, teacher, opt, scaler, aug, noise, probe_gen, bank = build_ssl(weights, adapter)

    if last_pt.exists():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        assert ck["binding"] == binding and ck["w0_sha256"] == w0_sha, "Checkpoint binding mismatch!"
        model.load_state_dict(ck["model"]); teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        aug.set_state(ck["aug"]); noise.set_state(ck["noise"])
        probe_gen.set_state(ck["probe_gen"]); restore_rng(ck["rng"])
        bank.load_state_dict(ck["bank"]); history, done = ck["history"], int(ck["done"])
        if len(history) >= passes and (arm_dir / "audit.json").exists():
            emit(work_root, arm, "ratio_cached_complete", ratio=ratio, epoch=len(history))
            sync_to_drive(work_root, drive_sync_dir, arm, ratio)
            return
    else:
        init_bank(bank, teacher, adapter)
        history, done = [], 0

    emit(
        work_root, arm, "train_start", ratio=ratio, from_ep=len(history), target_ep=passes,
        bs=128, steps_per_ep=per, strong_noise=[CONFIG["strong_noise_min"], CONFIG["strong_noise_max"]],
        ega_w=CONFIG["ega_weight"], ega_l_share=CONFIG["ega_l_share"], ega_u_share=CONFIG["ega_u_share"],
    )

    total_steps = passes * per
    eval_eps = {1, 8, 16, 24, 30, 35, passes}
    snap_eps = {8, 16, 24, 30, 35, passes}

    for epoch in range(len(history), passes):
        ep_num = epoch + 1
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
            r = step_m3_loo(
                model, teacher, opt, scaler, aug, noise, probe_gen, adapter,
                l_batches[step], u_batches[step], cons_w, ramp, done, bank,
            )
            rows.append(r)
            done += int(not r["skipped"])

        mean_train = {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "skipped"}
        rec = dict(
            epoch=ep_num,
            step=ep_num * per,
            successful=done,
            skipped=int(sum(x["skipped"] for x in rows)),
            metrics_train=mean_train,
            ramp=ramp,
            lr=lr,
            elapsed=round(time.monotonic() - t0, 1),
        )
        if ep_num in eval_eps:
            ema_m, ema_p = evaluate_with_canaries(teacher, d, is_vanilla=False)
            stu_m, stu_p = evaluate_with_canaries(model, d, is_vanilla=False)
            rec["ema"] = ema_m
            rec["student"] = stu_m
            if ep_num in snap_eps:
                np.savez_compressed(arm_dir / f"epoch{ep_num}_ema.npz", **ema_p)
                np.savez_compressed(arm_dir / f"epoch{ep_num}_student.npz", **stu_p)

        history.append(rec)
        pkg = dict(
            binding=binding, w0_sha256=w0_sha, model=model.state_dict(), teacher=teacher.state_dict(),
            opt=opt.state_dict(), scaler=scaler.state_dict(), aug=aug.get_state(),
            noise=noise.get_state(), probe_gen=probe_gen.get_state(), rng=rng_state(),
            bank=bank.state_dict(), history=history, done=done,
        )
        save_pt(last_pt, pkg)
        if ep_num in (8, 16, 24, 30, 35):
            save_pt(arm_dir / f"ep{ep_num}.pt", pkg)
        save_json(work_root, f"{arm}/history.json", history)

        if "ema" in rec:
            ps = rec["ema"]["per_snr"]
            def _sa(k):
                return round((ps.get(str(k)) or ps.get(int(k)))["accuracy"] * 100, 2)
            emit(
                work_root, arm, "epoch_eval", ratio=ratio, epoch=ep_num, target_ep=passes,
                ema_acc=round(rec["ema"]["accuracy"] * 100, 2),
                low=round(rec["ema"]["low_accuracy"] * 100, 2),
                mid=round(rec["ema"]["mid_accuracy"] * 100, 2),
                high=round(rec["ema"]["high_accuracy"] * 100, 2),
                snr_m4=_sa(-4), snr_m2=_sa(-2), snr_0=_sa(0), snr_p2=_sa(2), snr_p4=_sa(4),
                sfm_hi=round(rec["ema"]["sfm_hi"] * 100, 1),
                costas_hi=round(rec["ema"]["costas_hi"] * 100, 1),
                fsk2_hi=round(rec["ema"]["fsk2_hi"] * 100, 1),
                fsk4_hi=round(rec["ema"]["fsk4_hi"] * 100, 1),
                t2_hi=round(rec["ema"].get("t2_hi", 0.0) * 100, 1),
                ega=round(mean_train["ega"], 4),
                rd_l=round(mean_train["rd_l_raw"], 3),
                rd_u=round(mean_train["rd_u_raw"], 3),
                pi_mean=round(mean_train["pi_mean"], 3),
                ece=round(rec["ema"]["ece"], 4),
                nll=round(rec["ema"]["nll"], 4),
                skipped=rec["skipped"],
                elapsed_s=rec["elapsed"],
            )
        else:
            emit(
                work_root, arm, "epoch_train", ratio=ratio, epoch=ep_num, target_ep=passes,
                sup=round(mean_train["sup"], 4), sup_aux=round(mean_train["sup_aux"], 4),
                cons=round(mean_train["cons"], 4), pl=round(mean_train["pl"], 4),
                ega=round(mean_train["ega"], 4), rd_l=round(mean_train["rd_l_raw"], 3),
                rd_u=round(mean_train["rd_u_raw"], 3), pi_mean=round(mean_train["pi_mean"], 3),
                skipped=rec["skipped"], elapsed_s=rec["elapsed"],
            )

        if ep_num == 30 and (arm_dir / "ep30.pt").exists():
            aud30 = replay_audit_ckpt(work_root, arm, ratio, w0_sha, d, arm_dir / "ep30.pt", 30)
            emit(work_root, arm, "audit_ep30_pass", ratio=ratio, val_ema_acc=round(aud30["val_accuracy"] * 100, 2))
        sync_to_drive(work_root, drive_sync_dir, arm, ratio)

    if (arm_dir / "ep30.pt").exists() and not (arm_dir / "audit_ep30.json").exists():
        replay_audit_ckpt(work_root, arm, ratio, w0_sha, d, arm_dir / "ep30.pt", 30)
    aud40 = replay_audit_ckpt(work_root, arm, ratio, w0_sha, d, last_pt, passes)

    save_json(
        work_root,
        f"{arm}/result_epoch{passes}.json",
        dict(
            arm=arm,
            ratio=ratio,
            config=cfg_full,
            binding=binding,
            w0_sha256=w0_sha,
            split_sha=d.split_sha,
            extra_infer_params=0,
            replay_max_prob_diff=0.0,
            test_opened=False,
            u_labels_read=False,
            snr_used_in_fit=False,
            ema=history[-1]["ema"],
            student=history[-1]["student"],
            audit_ep30=json.loads((arm_dir / "audit_ep30.json").read_text(encoding="utf-8")) if (arm_dir / "audit_ep30.json").exists() else None,
            audit=aud40,
            elapsed_total=round(sum(x["elapsed"] for x in history), 1),
        ),
    )
    sync_to_drive(work_root, drive_sync_dir, arm, ratio)
    emit(work_root, arm, "ratio_complete", ratio=ratio, epoch=passes, val_ema_acc=round(aud40["val_accuracy"] * 100, 2))
    sync_to_drive(work_root, drive_sync_dir, arm, ratio)


def summarize_and_plot(work_root: Path, drive_sync: Path | None, ratios: list[str], expect_ep: int = 40) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    snr_keys = ["-16", "-14", "-12", "-10", "-8", "-6", "-4", "-2", "0", "2", "4"]
    snrs = np.array([int(k) for k in snr_keys], dtype=np.int32)
    palette = {
        "1pct": ("#0072B2", "^"),
        "2p5pct": ("#CC79A7", "D"),
        "5pct": ("#D55E00", "s"),
        "10pct": ("#009E73", "o"),
    }

    summary = dict(split="val", test_opened=False, model="LOO-M3 [0.30, 0.50]", epoch=expect_ep, ratios={})
    rows_csv = []
    for r in ratios:
        arm = f"loo_m3_{r}"
        res_p = work_root / arm / f"result_epoch{expect_ep}.json"
        if not res_p.exists() and drive_sync is not None:
            res_p = drive_sync / arm / f"result_epoch{expect_ep}.json"
        res = json.loads(res_p.read_text(encoding="utf-8"))
        aud = res["audit"]
        assert aud["status"] == "PASS" and aud["max_prob_diff"] == 0.0 and aud["extra_infer_params"] == 0
        m = res["ema"]
        ms = res["student"]
        per_snr = {k: round(m["per_snr"][k]["accuracy"] * 100, 2) for k in snr_keys}
        summary["ratios"][r] = dict(
            val_ema_pct=round(m["accuracy"] * 100, 4),
            val_student_pct=round(ms["accuracy"] * 100, 4),
            low_pct=round(m["low_accuracy"] * 100, 4),
            mid_pct=round(m["mid_accuracy"] * 100, 4),
            high_pct=round(m["high_accuracy"] * 100, 4),
            macro_f1_pct=round(m["macro_f1"] * 100, 4),
            nll=round(m["nll"], 6),
            ece=round(m["ece"], 6),
            sfm_hi_pct=round(m["sfm_hi"] * 100, 2),
            costas_hi_pct=round(m["costas_hi"] * 100, 2),
            fsk2_hi_pct=round(m["fsk2_hi"] * 100, 2),
            fsk4_hi_pct=round(m["fsk4_hi"] * 100, 2),
            t2_hi_pct=round(m.get("t2_hi", 0.0) * 100, 2),
            per_snr_pct=per_snr,
            audit_ep30_val_pct=round(res["audit_ep30"]["val_accuracy"] * 100, 4) if res.get("audit_ep30") else None,
        )
        rows_csv.append(
            [
                r, expect_ep, round(m["accuracy"] * 100, 2), round(ms["accuracy"] * 100, 2),
                round(m["low_accuracy"] * 100, 2), round(m["mid_accuracy"] * 100, 2), round(m["high_accuracy"] * 100, 2),
                round(m["macro_f1"] * 100, 2), round(m["ece"], 4), round(m["nll"], 4),
            ] + [per_snr[k] for k in snr_keys]
        )

    json_out = work_root / "loo_m3_ratios_val_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_out = work_root / "loo_m3_ratios_val_summary.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ratio", "epoch", "val_ema_pct", "val_student_pct", "low_pct", "mid_pct", "high_pct", "macro_f1_pct", "ece", "nll"] + [f"snr_{k}dB_pct" for k in snr_keys])
        w.writerows(rows_csv)

    png_out = work_root / "loo_m3_ratios_val_snr_curve.png"
    pdf_out = work_root / "loo_m3_ratios_val_snr_curve.pdf"
    rc = {
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.95,
        "grid.color": "#DCDCDC",
        "grid.linewidth": 0.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
    with mpl.rc_context(rc):
        fig, ax = plt.subplots(figsize=(7.4, 5.0), layout="constrained")
        hi_vals = []
        for r in ratios:
            col, mk = palette.get(r, ("#333333", "o"))
            rec = summary["ratios"][r]
            y_snr = np.array([rec["per_snr_pct"][k] for k in snr_keys], dtype=np.float64)
            hi_vals.append(y_snr[snrs >= -4])
            ax.plot(
                snrs, y_snr, color=col, linestyle="-", linewidth=2.2, marker=mk, markersize=6.2,
                label=f"LOO-M3 {r.replace('2p5pct', '2.5%').replace('pct', '%')} (Val {rec['val_ema_pct']:.2f}%)", zorder=4,
            )
        ax.set_xlim(-16.7, 4.7)
        ax.set_ylim(0.0, 102.0)
        ax.set_xticks(snrs)
        ax.set_yticks(np.arange(0, 101, 10))
        ax.set_xlabel("SNR (dB)", fontsize=11.0)
        ax.set_ylabel("Validation Accuracy (%)", fontsize=11.0)
        ax.set_title(f"LOO-M3 [0.30, 0.50] Multi-Ratio Validation ({expect_ep} ep, BS=128)", fontsize=11.2, pad=8)
        ax.grid(True, linestyle="--", alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=9.6, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CCCCCC")

        axins = ax.inset_axes([0.46, 0.11, 0.50, 0.43])
        zmask = snrs >= -4
        for r in ratios:
            col, mk = palette.get(r, ("#333333", "o"))
            rec = summary["ratios"][r]
            y_snr = np.array([rec["per_snr_pct"][k] for k in snr_keys], dtype=np.float64)
            axins.plot(snrs[zmask], y_snr[zmask], color=col, linestyle="-", linewidth=1.8, marker=mk, markersize=4.8)
        all_hi = np.concatenate(hi_vals)
        axins.set_xlim(-4.45, 4.45)
        axins.set_ylim(max(0.0, float(np.floor(all_hi.min() - 1.5))), min(100.5, float(np.ceil(all_hi.max() + 0.8))))
        axins.set_xticks([-4, -2, 0, 2, 4])
        axins.tick_params(labelsize=8.2)
        axins.set_title("High-SNR Zoom (-4 to +4 dB)", fontsize=8.6, pad=3)
        axins.grid(True, linestyle=":", alpha=0.75)

        fig.savefig(png_out, dpi=300)
        fig.savefig(pdf_out)
        plt.close(fig)

    print(f"\n=== LOO-M3 [0.30, 0.50] Validation Summary (Ep {expect_ep}, BS=128, test_opened=False) ===", flush=True)
    for r in ratios:
        rec = summary["ratios"][r]
        print(
            f"{r:<6} | EMA={rec['val_ema_pct']:6.2f}% | Stu={rec['val_student_pct']:6.2f}% | "
            f"Ep30={rec['audit_ep30_val_pct'] if rec['audit_ep30_val_pct'] is not None else 0.0:6.2f}% | "
            f"Lo={rec['low_pct']:5.2f}% | Mid={rec['mid_pct']:5.2f}% | Hi={rec['high_pct']:5.2f}% | "
            f"F1={rec['macro_f1_pct']:5.2f}% | NLL={rec['nll']:.4f} | ECE={rec['ece']:.4f}",
            flush=True,
        )
        print("  per-SNR: " + " ".join(f"{k}:{rec['per_snr_pct'][k]:5.2f}" for k in snr_keys), flush=True)

    if drive_sync is not None:
        for p in (json_out, csv_out, png_out, pdf_out):
            atomic_copy_file(p, drive_sync / p.name)
        print(f"Synced validation summary & SNR curve to {drive_sync}", flush=True)


def _stream(tag: str, pipe) -> None:
    try:
        for line in iter(pipe.readline, ""):
            if not line:
                break
            print(f"[{tag}] {line.rstrip()}", flush=True)
    finally:
        pipe.close()


def run_parallel(args) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_sync = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None
    ratios = [r.strip() for r in args.ratios.split(",") if r.strip()]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PROJECT_ROOT"] = str(Path(args.project_root).resolve())
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    procs, threads = {}, []
    print(f"=== Launching parallel LOO-M3 [0.30, 0.50] (40ep, BS=128) for ratios: {ratios} ===", flush=True)
    for idx, r in enumerate(ratios):
        if idx > 0:
            time.sleep(8.0)
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--ratio", r,
            "--project-root", str(args.project_root),
            "--work-dir", str(work_dir),
        ]
        if args.data_dir:
            cmd.extend(["--data-dir", str(args.data_dir)])
        if args.splits_dir:
            cmd.extend(["--splits-dir", str(args.splits_dir)])
        if args.weights_dir:
            cmd.extend(["--weights-dir", str(args.weights_dir)])
        if drive_sync is not None:
            cmd.extend(["--drive-sync-dir", str(drive_sync)])
        if args.preflight_only:
            cmd.append("--preflight-only")
        p = subprocess.Popen(cmd, cwd=str(repo_root), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        procs[r] = p
        t = threading.Thread(target=_stream, args=(r, p.stdout), daemon=True)
        t.start()
        threads.append(t)
        print(f"[spawned] {r} -> PID {p.pid}", flush=True)

    last_smi = time.monotonic()
    while any(p.poll() is None for p in procs.values()):
        time.sleep(10)
        if time.monotonic() - last_smi >= 120.0:
            last_smi = time.monotonic()
            try:
                smi = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                    text=True,
                ).strip()
                alive = [r for r, p in procs.items() if p.poll() is None]
                print(f"[gpu-monitor] {smi} | active={alive}", flush=True)
            except Exception:
                pass

    for t in threads:
        t.join(timeout=5.0)
    codes = {r: p.returncode for r, p in procs.items()}
    print(f"=== All LOO-M3 ratio processes exited: {codes} ===", flush=True)
    if any(c != 0 for c in codes.values()):
        raise SystemExit(f"LOO-M3 ratio failed: {codes}")

    if not args.preflight_only:
        summarize_and_plot(work_dir, drive_sync, ratios, expect_ep=int(CONFIG["passes"]))
        print("=== LOO_M3_PARALLEL_VAL_COMPLETE (test_opened=False) ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", choices=("1pct", "2p5pct", "5pct", "10pct"), default=None)
    ap.add_argument("--ratios", type=str, default=None, help="Comma-separated ratios to run in parallel (e.g. 5pct,10pct)")
    ap.add_argument("--summarize-ratios", type=str, default=None, help="Optional comma-separated ratios to include in final summary/plot after --ratio completes")
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--splits-dir", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--work-dir", type=str, default="/content/work_results/loo_m3_s030_050_5_10pct")
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    if args.ratios:
        run_parallel(args)
        return

    assert args.ratio is not None, "Specify --ratio <1pct|2p5pct|5pct|10pct> or --ratios 5pct,10pct"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    setup_cuda()
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(False)

    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    drive_sync_dir = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None

    run_single_ratio(
        args.ratio, work_root, project_root,
        args.data_dir, args.splits_dir, args.weights_dir, drive_sync_dir,
        preflight_only=bool(args.preflight_only),
    )
    if not args.preflight_only:
        sum_ratios = (
            [r.strip() for r in args.summarize_ratios.split(",") if r.strip()]
            if args.summarize_ratios
            else [args.ratio]
        )
        summarize_and_plot(work_root, drive_sync_dir, sum_ratios, expect_ep=int(CONFIG["passes"]))
        print("=== LOO_M3_SINGLE_VAL_COMPLETE (test_opened=False) ===", flush=True)


if __name__ == "__main__":
    main()
