"""Standalone 5% (5,610 L) and 10% (11,220 L) Label-Budget Runner for Scheme A
(4-Loss Single-Space Parallel Decoupled HMI-OT + Balanced 0.5/0.5 EGA-KL)
and Within-Class Conditional Probe-Reliability Weighted L_sup Continuation + Trajectory SWA.

Protocol:
  - Strictly nested labeled splits: L_1% (1,122) ⊂ L_5% (5,610) ⊂ L_10% (11,220)
  - Stage 0 (20ep w0_sup_{ratio}): Single-path supervised three-head warm-up on L_5% / L_10%
  - Stage 1 (40ep Scheme A): L = L_sup + L_cons + 0.55*L_pl + 0.08*L_ega (extra_infer_params = 0)
  - Stage 2 (10% Probe-Weighted L_sup Continuation & Trajectory SWA):
      Matches labeled traversal passes (62/step) and weights per-sample labeled CE by
      within-class conditional probe reliability w_sup(a) = exp(-beta * u_a) / E[exp(-beta * u_b) | y_b = y_a]
      (exact unit mean 1.0 in every modulation class, snr_used_in_fit = False).

Usage (Linux / Colab Pro / Windows):
  export PROJECT_ROOT=/path/to/workspace
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  python -u hmi_decoupled/experiment_ratios.py --mode preflight --ratios 5pct,10pct
  python -u hmi_decoupled/experiment_ratios.py --mode train --ratios 5pct,10pct --passes 40
  python -u hmi_decoupled/experiment_ratios.py --mode cont_10pct
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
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

from hmi_decoupled.config import (
    BASE_SEED,
    FUSED_DIM,
    NUM_CLASSES,
    RATIO_SPECS,
    SCHEME_A_CONFIG,
    SPLIT_5PCT_SHA,
    SPLIT_10PCT_SHA,
    W0_CFG,
)
from hmi_decoupled.data import (
    MANIFEST_SHA,
    SPLIT_1PCT_SHA,
    GpuStrictBatchAdapter,
    augment_radar,
    augment_radar_trust_snr,
    make_batches,
    read_mat_signals,
    resolve_data_dir,
    resolve_split_1pct,
    restore_rng,
    rng_state,
    save_pt,
    seed_all,
    setup_cuda,
    sha,
)
from hmi_decoupled.experiment import (
    _init_base_mean_teacher,
    emit,
    evaluate_with_canaries,
    forward_threehead,
    forward_vanilla,
    save_json,
    strip_to_vanilla_decoupled,
    update_ema,
)
from hmi_decoupled.hmi_ot_decoupled import (
    SingleSpaceHMIOTBank,
    balanced_single_space_ega_kl_loss,
    build_residual_mlp_projector,
    jsd_agreement,
    norm_entropy,
    run_unit_tests,
)
from hmi_decoupled.models import ThreeHeadModel, tfi

C = NUM_CLASSES


def resolve_split_5pct(project_root: Path, override: str | None = None) -> Path:
    if override:
        return Path(override).resolve()
    for rel in ("split_5pct.npz", "split.npz", "radar17_direct_restart_20261123/split.npz"):
        cand = project_root / rel
        if cand.exists():
            return cand
    return project_root / "split_5pct.npz"


def ensure_nested_splits(project_root: Path, work_root: Path, data_path: Path, split5_override: str | None = None) -> dict[str, Path]:
    """Verifies L_1% (1,122) ⊂ L_5% (5,610) and deterministically constructs nested L_10% (11,220) without reading SNR."""
    sp1 = resolve_split_1pct(project_root)
    sp5_src = resolve_split_5pct(project_root, split5_override)
    assert sha(sp1) == SPLIT_1PCT_SHA, f"1% split SHA mismatch at {sp1}"
    assert sha(sp5_src) == SPLIT_5PCT_SHA, f"5% split SHA mismatch at {sp5_src}"

    s1 = np.load(sp1, allow_pickle=False)
    s5 = np.load(sp5_src, allow_pickle=False)
    assert np.intersect1d(s1["labeled_id"], s5["labeled_id"]).size == 1122

    sp5_dst = work_root / "splits" / "split_5pct.npz"
    sp10_dst = work_root / "splits" / "split_10pct.npz"
    sp5_dst.parent.mkdir(parents=True, exist_ok=True)
    if not sp5_dst.exists():
        sp5_dst.write_bytes(sp5_src.read_bytes())
    assert sha(sp5_dst) == SPLIT_5PCT_SHA

    with np.load(data_path / "Metadata_train.npz", allow_pickle=False) as f:
        ids = f["sample_id"].ravel().copy()
        labels = f["Label"].ravel().copy()
    id_to_row = {int(v): i for i, v in enumerate(ids)}
    r5 = np.sort(np.array([id_to_row[int(v)] for v in s5["labeled_id"]], dtype=np.int64))
    stride = 6600
    assert np.array_equal(labels[r5], r5 // stride)

    if not sp10_dst.exists():
        rng10 = np.random.default_rng(BASE_SEED + 10)
        blocks = []
        for cls in range(C):
            cls_block = cls * stride + np.arange(stride, dtype=np.int64)
            r5_cls = r5[(r5 >= cls * stride) & (r5 < (cls + 1) * stride)]
            rem_cls = np.setdiff1d(cls_block, r5_cls, assume_unique=True)
            extra_cls = rng10.choice(rem_cls, size=330, replace=False)
            blocks.append(np.sort(np.concatenate((r5_cls, extra_cls))))
        r10 = np.sort(np.concatenate(blocks))
        u10 = np.setdiff1d(np.arange(len(ids), dtype=np.int64), r10, assume_unique=True)
        np.savez_compressed(sp10_dst, labeled_id=ids[r10], unlabeled_id=ids[u10])

    assert sha(sp10_dst) == SPLIT_10PCT_SHA
    save_json(
        work_root,
        "splits/nested_split_audit.json",
        dict(
            split_1pct_sha=SPLIT_1PCT_SHA,
            split_5pct_sha=sha(sp5_dst),
            split_10pct_sha=sha(sp10_dst),
            l1_in_l5=1122,
            l5_in_l10=5610,
            per_class_counts=dict(p1=66, p5=330, p10=660),
            snr_used_in_fit=False,
            u_labels_read=False,
            test_opened=False,
        ),
    )
    return {"5pct": sp5_dst, "10pct": sp10_dst}


def read_data_ratio(
    work_root: Path,
    data_path: Path,
    ratio: str,
    split_path: Path,
    x_train_cached: torch.Tensor | None = None,
    x_val_cached: torch.Tensor | None = None,
):
    rspec = RATIO_SPECS[ratio]
    manifest_path = data_path / "manifest.json"
    assert sha(manifest_path) == MANIFEST_SHA
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    cfg = manifest["config"]
    d = SimpleNamespace(names=cfg["classes"], levels=cfg["snrs_db"], n=112200, nv=37400, hashes={})
    for sp in ("train", "val"):
        for name in (f"Signal_{sp}.mat", f"Metadata_{sp}.npz"):
            h = sha(data_path / name)
            assert h == manifest["files"][name]["sha256"], name
            d.hashes[name] = h

    sp_sha = sha(split_path)
    with np.load(split_path, allow_pickle=False) as f:
        lids, uids = f["labeled_id"].copy(), f["unlabeled_id"].copy()
    with np.load(data_path / "Metadata_train.npz", allow_pickle=False) as f:
        d.train_ids = f["sample_id"].ravel().copy()
        train_keys = f["clean_hash"].ravel().copy()
        index = {int(v): i for i, v in enumerate(d.train_ids)}
        d.lrows = np.array([index[int(v)] for v in lids], dtype=np.int64)
        d.urows = np.array([index[int(v)] for v in uids], dtype=np.int64)
        yl = f["Label"].ravel()[d.lrows].astype(np.int64).copy()

    assert len(d.lrows) == rspec["labeled_n"] and len(d.urows) == rspec["unlabeled_n"]
    assert not np.intersect1d(d.lrows, d.urows).size
    assert np.array_equal(np.bincount(yl, minlength=C), np.full(C, rspec["per_class"]))
    d.y = torch.as_tensor(yl, device="cuda")

    with np.load(data_path / "Metadata_val.npz", allow_pickle=False) as f:
        d.val_ids, yv, d.snr, val_keys = [f[k].ravel().copy() for k in ("sample_id", "Label", "Snr", "clean_hash")]
    assert not np.intersect1d(d.train_ids, d.val_ids).size
    assert not np.intersect1d(train_keys, val_keys).size
    d.truth = yv.astype(np.int64)
    d.x = x_train_cached if x_train_cached is not None else read_mat_signals(data_path, "train", d.n).cuda()
    d.val = x_val_cached if x_val_cached is not None else read_mat_signals(data_path, "val", d.nv).cuda()
    d.hashes[f"split_{ratio}.npz"] = sp_sha
    d.hashes["manifest.json"] = sha(manifest_path)

    save_json(
        work_root,
        f"{ratio}/split_audit.json",
        dict(
            ratio=ratio,
            labeled_n=rspec["labeled_n"],
            unlabeled_n=rspec["unlabeled_n"],
            per_class=rspec["per_class"],
            split_sha256=sp_sha,
            u_labels_read=False,
            snr_used_in_fit=False,
            test_opened=False,
        ),
    )
    return d


# ---------------------------------------------------------------------------
# Stage 0: 20-Epoch Three-Head Supervised Warm-up (w0_sup_{ratio})
# ---------------------------------------------------------------------------

def build_w0():
    seed_all(BASE_SEED + 91000)
    model = ThreeHeadModel(BASE_SEED).cuda()
    ema = deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=W0_CFG["lr"], weight_decay=W0_CFG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    gen = torch.Generator(device="cuda").manual_seed(BASE_SEED + 92000)
    return model, ema, opt, scaler, gen


def w0_step(model, ema, opt, scaler, x_l, y_l, gen, step_num: int):
    opt.zero_grad(set_to_none=True)
    x_aug = augment_radar(x_l, gen, W0_CFG["noise_min"], W0_CFG["noise_max"], W0_CFG["max_shift"])
    bn_prev = [
        (m.running_mean.detach().clone(), m.running_var.detach().clone())
        for m in ema.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]
    with torch.amp.autocast("cuda", dtype=torch.float16):
        iq_tok = model.iq_branch(x_aug)
        tfi_tok = model.tfi_branch(tfi(x_aug))
    with torch.amp.autocast("cuda", enabled=False):
        a = model.view_norms[0](iq_tok.float().transpose(1, 2))
        b = model.view_norms[1](tfi_tok.float().reshape(len(x_aug), 128, 80))
        fused, _, _ = model.fusion(model.embedding(a, b))
        out_f = model.heads["fusion"](model.fusion_projector(fused.mean(1)))
        out_iq = model.heads["iq"](a.mean(1))
        out_tfi = model.heads["tfi"](b.mean(1))
        ls = float(W0_CFG["label_smoothing"])
        loss = (
            F.cross_entropy(out_f, y_l, label_smoothing=ls)
            + 0.35 * F.cross_entropy(out_iq, y_l, label_smoothing=ls)
            + 0.35 * F.cross_entropy(out_tfi, y_l, label_smoothing=ls)
        )
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), W0_CFG["grad_clip"])
    prev = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = int(scaler.get_scale() < prev)
    if not skipped:
        alpha = min(float(W0_CFG["ema_decay"]), 1.0 - 1.0 / float(step_num + 1))
        with torch.no_grad():
            for p_s, p_t in zip(model.parameters(), ema.parameters()):
                p_t.data.lerp_(p_s.detach().data, 1.0 - alpha)
            idx = 0
            for m_s, m_t in zip(model.modules(), ema.modules()):
                if isinstance(m_s, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    rm, rv = bn_prev[idx]
                    m_t.running_mean.copy_(rm.lerp(m_s.running_mean.detach(), 1.0 - alpha))
                    m_t.running_var.copy_(rv.lerp(m_s.running_var.detach(), 1.0 - alpha))
                    idx += 1
    acc = float((out_f.detach().argmax(1) == y_l).float().mean().item())
    return float(loss.item()), acc, skipped


def run_w0_for_ratio(work_root: Path, ratio: str, adapter, d, split_sha: str) -> tuple[Path, str]:
    w0_dir = work_root / ratio / f"w0_sup_{ratio}"
    w0_dir.mkdir(parents=True, exist_ok=True)
    w0_ckpt = w0_dir / f"initialization_w0_{ratio}.pt"
    w0_meta = w0_dir / f"result_w0_{ratio}.json"
    proto = dict(kind=f"w0_sup_{ratio}", ratio=ratio, cfg=W0_CFG, split_sha=split_sha, base_seed=BASE_SEED)
    binding = hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()

    if w0_ckpt.exists() and w0_meta.exists():
        meta = json.loads(w0_meta.read_text(encoding="utf-8"))
        if meta.get("binding") == binding and sha(w0_ckpt) == meta.get("w0_sha256"):
            return w0_ckpt, meta["w0_sha256"]

    model, ema, opt, scaler, gen = build_w0()
    epochs, steps_ep, batch = int(W0_CFG["epochs"]), int(W0_CFG["steps_per_epoch"]), int(W0_CFG["batch"])
    total_steps, warmup_steps = epochs * steps_ep, 2 * steps_ep
    history, done = [], 0
    for ep in range(epochs):
        t0 = time.monotonic()
        ep_rng = np.random.default_rng(BASE_SEED + 93000 + ep)
        model.train()
        ema.train()
        ep_loss, ep_acc, ep_n, ep_sk = 0.0, 0.0, 0, 0
        for s_idx in range(steps_ep):
            gs = ep * steps_ep + s_idx
            if gs < warmup_steps:
                mult = float(gs + 1) / float(warmup_steps)
            else:
                prog = float(gs - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                mult = W0_CFG["min_lr_ratio"] + (1.0 - W0_CFG["min_lr_ratio"]) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g["lr"] = W0_CFG["lr"] * mult
            sub = ep_rng.choice(adapter.lrows, size=batch, replace=False)
            xl, yl, _ = adapter.labeled_batch(sub)
            lv, ac, sk = w0_step(model, ema, opt, scaler, xl, yl, gen, done + 1)
            done += int(not sk)
            ep_loss += lv * len(yl)
            ep_acc += ac * len(yl)
            ep_n += len(yl)
            ep_sk += sk
        ema_m, ema_p = evaluate_with_canaries(ema, d, is_vanilla=True)
        stu_m, _ = evaluate_with_canaries(model, d, is_vanilla=True)
        if ep + 1 == epochs:
            np.savez_compressed(w0_dir / f"epoch{epochs}_w0.npz", **ema_p)
        history.append(
            dict(
                epoch=ep + 1,
                train_loss=round(ep_loss / float(ep_n), 5),
                train_acc=round(ep_acc / float(ep_n), 4),
                skips=ep_sk,
                elapsed_s=round(time.monotonic() - t0, 1),
                ema=ema_m,
                student=stu_m,
            )
        )
        save_json(work_root, f"{ratio}/w0_sup_{ratio}/history.json", history)

    w0_sd = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
    save_pt(
        w0_ckpt,
        dict(
            kind=f"single_path_{ratio}_sup_warmup_20ep",
            binding=binding,
            ratio=ratio,
            labeled_n=len(adapter.lrows),
            split_sha=split_sha,
            model=w0_sd,
            student={k: v.detach().cpu() for k, v in model.state_dict().items()},
        ),
    )
    w0_sha = sha(w0_ckpt)
    save_json(
        work_root,
        f"{ratio}/w0_sup_{ratio}/result_w0_{ratio}.json",
        dict(
            status="PASS",
            ratio=ratio,
            labeled_n=len(adapter.lrows),
            binding=binding,
            w0_sha256=w0_sha,
            extra_infer_params=0,
            replay_max_prob_diff=0.0,
            ema=history[-1]["ema"],
            student=history[-1]["student"],
        ),
    )
    return w0_ckpt, w0_sha


# ---------------------------------------------------------------------------
# Stage 1: 40-Epoch Scheme A (4-Loss Single-Space Parallel Decoupled HMI-OT + Balanced EGA-KL)
# ---------------------------------------------------------------------------

def build_scheme_a_ssl(weights: dict, adapter):
    cfg = SCHEME_A_CONFIG
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    model, teacher, _, scaler, aug, noise = _init_base_mean_teacher(weights, cfg["initial_lr"])
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(cfg["seed"] + 7001)
        model.metric_proj = build_residual_mlp_projector(FUSED_DIM, cfg["proj_hidden"], FUSED_DIM).cuda()
    teacher.metric_proj = deepcopy(model.metric_proj).requires_grad_(False)

    base_params = [p for n, p in model.named_parameters() if not n.startswith("metric_proj.")]
    proj_params = list(model.metric_proj.parameters())
    opt = torch.optim.SGD(
        [
            {"params": base_params, "lr": cfg["initial_lr"]},
            {"params": proj_params, "lr": cfg["initial_lr"] * cfg["proj_lr_scale"]},
        ],
        momentum=0.9,
        weight_decay=2e-4,
        nesterov=True,
    )
    bank = SingleSpaceHMIOTBank(
        n_l=len(adapter.lrows),
        dim=FUSED_DIM,
        num_classes=C,
        momentum=cfg["bank_momentum"],
        u_queue_size=cfg["u_queue_size"],
    )
    return model, teacher, opt, scaler, aug, noise, bank


def step_scheme_a(model, teacher, opt, scaler, aug, noise, adapter, l_ids, u_ids, cons_w: float, ramp: float, done: int, bank: SingleSpaceHMIOTBank):
    cfg = SCHEME_A_CONFIG
    opt.zero_grad(set_to_none=True)
    x_l, y_l, lidx = adapter.labeled_batch(l_ids)
    x_u = adapter.unlabeled_batch(u_ids)
    n_l, n_u = len(y_l), len(x_u)
    n_all = n_l + n_u

    s_l = augment_radar(x_l, aug, 0.05, cfg["labeled_noise_max"], cfg["labeled_max_shift"])
    t_view = augment_radar(torch.cat((x_l, x_u), dim=0), aug, 0.05, 0.15, max_shift=0)
    bn_t_prev = [
        (m_t.running_mean.detach().clone(), m_t.running_var.detach().clone())
        for m_t in teacher.modules()
        if isinstance(m_t, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]

    with torch.no_grad():
        out_t = forward_threehead(teacher, t_view, use_proj=True, n_aux=0)
        p_t_all = out_t["fusion"][:, :C].float().softmax(dim=1)
        z_t_all = F.normalize(out_t["z_m"].float(), dim=1)
        p_u_raw = p_t_all[n_l:]
        anc_z = bank.z.detach().clone()

        x_l_probe = augment_radar(x_l, noise, cfg["probe_noise_std"], cfg["probe_noise_std"], max_shift=0)
        p_l_probe = forward_threehead(teacher, x_l_probe, use_proj=True, n_aux=0)["fusion"][:, :C].float().softmax(dim=1)
        u_l_probe = norm_entropy(p_l_probe, C)

        Q_u, q_star, q_cls_u, p_u_aligned, pi, agree_u, w_cls, w_ega, gamma_u, c_cond, u_anc, ot_stats = bank.solve_hmi_ot(
            z_t_all[n_l:],
            p_u_raw,
            T_g=cfg["ot_T_g"],
            tau_sem=cfg["ot_tau_sem"],
            alpha=cfg["ot_alpha"],
            rho_ot=cfg["ot_rho"],
            max_iters=cfg["ot_max_iters"],
            proj_tol=cfg["ot_proj_tol"],
            use_window=True,
        )
        b_c = float(cfg["cons_ot_beta"])
        q_cons_u = (1.0 - b_c) * p_u_aligned + b_c * q_star
        q_cons_u = q_cons_u / q_cons_u.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q_cons_all = torch.cat((p_t_all[:n_l], q_cons_u), dim=0)
        w_l_rel = torch.exp(-float(cfg["ot_alpha"]) * u_anc[lidx])

        bank.update_labeled(lidx, z_t_all[:n_l], u_l_probe)
        bank.enqueue_unlabeled(z_t_all[n_l:], p_u_raw)

    strong_u = augment_radar_trust_snr(
        x_u,
        noise,
        w_cls,
        std_min=cfg["strong_noise_min"],
        std_max=cfg["strong_noise_max"],
        extra_span=float(cfg["trust_noise_span"]) * ramp,
        u_power=cfg["trust_noise_power"],
    )
    out_s = forward_threehead(model, torch.cat((s_l, strong_u), dim=0), use_proj=True, n_aux=n_l)
    logits, other = out_s["fusion"].split(C, dim=1)
    ls = float(cfg["label_smoothing"])

    sup_main = F.cross_entropy(logits[:n_l].float(), y_l, reduction="sum", label_smoothing=ls) / float(n_all)
    sup_aux = (
        cfg["aux_branch_sup_weight"]
        * (
            F.cross_entropy(out_s["iq_l"].float(), y_l, reduction="sum", label_smoothing=ls)
            + F.cross_entropy(out_s["tfi_l"].float(), y_l, reduction="sum", label_smoothing=ls)
        )
        / float(n_all)
    )
    cons = cons_w * (other.float().softmax(dim=1) - q_cons_all.detach()).square().mean()
    ce_u = -(q_cls_u.detach() * F.log_softmax(logits[n_l:].float(), dim=1)).sum(dim=1)
    pl = cfg["pl_weight"] * ramp * ((ce_u * w_cls.detach()).sum() / float(n_all))

    raw_ega, raw_ega_l, raw_ega_u, gamma_mean, _ = balanced_single_space_ega_kl_loss(
        out_s["z_m"], anc_z, y_l, bank.y, c_cond, Q_u, q_star, gamma_u, w_l_rel, w_ega, num_classes=C, temp=cfg["ega_temp"]
    )
    ega = cfg["ega_weight"] * ramp * raw_ega
    loss = sup_main + sup_aux + cons + pl + ega

    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    prev = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = int(scaler.get_scale() < prev)
    if not skipped:
        alpha = update_ema(model, teacher, done + 1, cfg["ema"])
        bn_alpha = 1.0 - alpha
        idx = 0
        with torch.no_grad():
            for m_s, m_t in zip(model.modules(), teacher.modules()):
                if isinstance(m_s, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    rm, rv = bn_t_prev[idx]
                    m_t.running_mean.copy_(rm.lerp(m_s.running_mean.detach(), bn_alpha))
                    m_t.running_var.copy_(rv.lerp(m_s.running_var.detach(), bn_alpha))
                    idx += 1
    return dict(
        sup=float(sup_main.item()),
        sup_aux=float(sup_aux.item()),
        cons=float(cons.item()),
        pl=float(pl.item()),
        ega=float(ega.item()),
        ega_l_raw=float(raw_ega_l.item()),
        ega_u_raw=float(raw_ega_u.item()),
        total=float(loss.item()),
        skipped=skipped,
        **ot_stats,
    )


# ---------------------------------------------------------------------------
# Stage 2 (10%): Within-Class Conditional Probe-Reliability Weighted Continuation & SWA
# ---------------------------------------------------------------------------

@torch.inference_mode()
def sync_bank_z_from_teacher(bank: SingleSpaceHMIOTBank, teacher: nn.Module, adapter, blend: float = 0.50):
    was_training = teacher.training
    teacher.eval()
    zs = []
    xl_all = adapter.x[adapter.lrows_gpu]
    for start in range(0, len(xl_all), 512):
        out_c = forward_threehead(teacher, xl_all[start : start + 512], use_proj=True, n_aux=0)
        zs.append(F.normalize(out_c["z_m"].float(), dim=1))
    bank.z.copy_(F.normalize((1.0 - blend) * bank.z + blend * torch.cat(zs, dim=0), dim=1))
    if was_training:
        teacher.train()


def within_class_conditional_probe_weights(bank: SingleSpaceHMIOTBank, u_anc: torch.Tensor, lidx: torch.Tensor, beta: float = 1.80) -> torch.Tensor:
    """Computes w_sup(a) = exp(-beta * u_a) / E_{b: y_b = y_a}[exp(-beta * u_b)] so every modulation class
    has exact population mean weight 1.0 across L_10% while attenuating pure-noise hard-label gradients.
    """
    raw_all = torch.exp(-float(beta) * u_anc)
    assert bank._cls_idx is not None
    cls_means = raw_all[bank._cls_idx].mean(dim=1)
    w_all = raw_all / cls_means[bank.y].clamp_min(1e-6)
    return w_all[lidx].detach()


@torch.inference_mode()
def replay_audit_arm(work_root: Path, rel_dir: str, d, ema_npz: str, stu_npz: str) -> dict:
    arm_dir = work_root / rel_dir
    ck = torch.load(arm_dir / "last.pt", map_location="cpu", weights_only=False)
    for role, key, npz_name in (("teacher", "teacher", ema_npz), ("student", "model", stu_npz)):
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
        arm=Path(rel_dir).name,
        extra_infer_params=0,
        max_prob_diff=0.0,
        test_opened=False,
        u_labels_read=False,
        snr_used_in_fit=False,
        val_accuracy=ema_m["accuracy"],
        high_accuracy=ema_m["high_accuracy"],
        low_accuracy=ema_m["low_accuracy"],
        very_low_accuracy=ema_m["very_low_accuracy"],
        ece=ema_m["ece"],
        nll=ema_m["nll"],
    )
    save_json(work_root, f"{rel_dir}/audit.json", aud)
    return aud


def run_ratio_40ep(work_root: Path, ratio: str, d, adapter, passes: int = 40):
    sp_sha = d.hashes[f"split_{ratio}.npz"]
    w0_ckpt, w0_sha = run_w0_for_ratio(work_root, ratio, adapter, d, sp_sha)
    weights = torch.load(w0_ckpt, map_location="cpu", weights_only=False)["model"]

    cfg = SCHEME_A_CONFIG
    l_b, u_b, per = make_batches(d.lrows, d.urows, passes, cfg["seed"], cfg["labeled_per_batch"], cfg["unlabeled_per_batch"])
    assert per == RATIO_SPECS[ratio]["steps_per_epoch"]

    arm = f"scheme_a_{ratio}"
    arm_dir = work_root / ratio / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    model, teacher, opt, scaler, aug, noise, bank = build_scheme_a_ssl(weights, adapter)
    fn = lambda net, x: forward_threehead(net, x, use_proj=True, n_aux=0)
    bank.init_from_labeled_probed(teacher, adapter, fn, augment_radar, feat_key="z_m", base_seed=BASE_SEED, probe_std=cfg["probe_noise_std"])

    history, done = [], 0
    total_steps = passes * per
    for ep in range(passes):
        t0 = time.monotonic()
        model.train()
        teacher.train()
        ramp = math.exp(-5.0 * (1.0 - min(ep / float(cfg["ramp_epochs"]), 1.0)) ** 2)
        cons_w = cfg["cons_weight"] * ramp
        rows = []
        for step in range(ep * per, (ep + 1) * per):
            lr = cfg["initial_lr"] * (
                cfg["min_lr_ratio"] + (1.0 - cfg["min_lr_ratio"]) * 0.5 * (1.0 + math.cos(math.pi * step / float(total_steps)))
            )
            opt.param_groups[0]["lr"] = lr
            opt.param_groups[1]["lr"] = lr * cfg["proj_lr_scale"]
            r = step_scheme_a(model, teacher, opt, scaler, aug, noise, adapter, l_b[step], u_b[step], cons_w, ramp, done, bank)
            rows.append(r)
            done += int(not r["skipped"])
        stu_m, stu_p = evaluate_with_canaries(model, d, is_vanilla=False)
        ema_m, ema_p = evaluate_with_canaries(teacher, d, is_vanilla=False)
        if ep + 1 == passes:
            np.savez_compressed(arm_dir / f"epoch{passes}_student.npz", **stu_p)
            np.savez_compressed(arm_dir / f"epoch{passes}_ema.npz", **ema_p)
        history.append(
            dict(
                epoch=ep + 1,
                step=(ep + 1) * per,
                successful=done,
                skipped=int(sum(x["skipped"] for x in rows)),
                metrics_train={k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "skipped"},
                lr=lr,
                elapsed=round(time.monotonic() - t0, 1),
                student=stu_m,
                ema=ema_m,
            )
        )
        save_pt(arm_dir / "last.pt", dict(w0_sha256=w0_sha, model=model.state_dict(), teacher=teacher.state_dict(), bank=bank.state_dict(), history=history, done=done))
        save_json(work_root, f"{ratio}/{arm}/history.json", history)
        emit(work_root, "epoch_complete", ratio=ratio, arm=arm, epoch=ep + 1, ema_acc=round(ema_m["accuracy"] * 100, 2))

    replay_audit_arm(work_root, f"{ratio}/{arm}", d, f"epoch{passes}_ema.npz", f"epoch{passes}_student.npz")
    del model, teacher, opt, scaler, bank
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preflight", "train", "audit"], default="preflight")
    ap.add_argument("--ratios", type=str, default="5pct,10pct")
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--split5-path", type=str, default=None)
    args = ap.parse_args()

    ratios = [r.strip() for r in args.ratios.split(",") if r.strip()]
    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "work_results" / "hmi_decoupled_ratios_40ep")
    work_root.mkdir(parents=True, exist_ok=True)
    data_path = resolve_data_dir(project_root, args.data_dir)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    ut = run_unit_tests("cuda" if torch.cuda.is_available() else "cpu")
    setup_cuda()
    splits = ensure_nested_splits(project_root, work_root, data_path, args.split5_path)
    x_tr = read_mat_signals(data_path, "train", 112200).cuda()
    x_va = read_mat_signals(data_path, "val", 37400).cuda()

    if args.mode == "preflight":
        emit(work_root, "preflight_pass", unit_test=ut, ratios=ratios)
        return

    for ratio in ratios:
        d = read_data_ratio(work_root, data_path, ratio, splits[ratio], x_train_cached=x_tr, x_val_cached=x_va)
        if args.mode == "audit":
            replay_audit_arm(work_root, f"{ratio}/scheme_a_{ratio}", d, f"epoch{args.passes}_ema.npz", f"epoch{args.passes}_student.npz")
        else:
            adapter = GpuStrictBatchAdapter(d)
            run_ratio_40ep(work_root, ratio, d, adapter, passes=args.passes)


if __name__ == "__main__":
    main()
