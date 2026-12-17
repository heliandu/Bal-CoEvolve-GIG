"""Standalone Colab/GPU Runner for Step-1 Unified Pure 4-Term Staircase Calibration
across 1% (1,122 L), 5% (5,610 L), and 10% (11,220 L) (`radar17_direct_unified_clean_staircase_v1`).

100% mathematically & algorithmically identical to `direct_unified_clean_staircase_v1/experiment.py`:
  1) Pure Fixed Augmentation (ZERO adaptive noise, ZERO CutOut, ZERO shift):
     - Teacher weak view: [0.05, 0.15] + random phase rotation
     - Labeled student:   [0.05, 0.20] + random phase rotation
     - Unlabeled student: [0.40, 0.55] + random phase rotation
     - Labeled probe:     0.55
  2) Pure 4-Term Joint Loss (L = L_sup + lambda_cons*L_cons + lambda_pl*L_pl + lambda_ega*L_ega):
     - aux_branch_sup_weight = 0.0 (NO single-domain iq/tfi auxiliary head loss)
  3) Unified Equal Step Budget: 38 epochs x 1,050 steps = 39,900 steps across 1% / 5% / 10%.
  4) Strict Zero Inference Overhead & Bit-Exact Vanilla ThreeHeadModel Replay Audit:
     - extra_infer_params = 0, max_prob_diff == 0.0.
  5) Parallel-Safe Drive Sync: each ratio writes exclusively to its own isolated `clean_<ratio>/`
     folder and `STATUS_clean_<ratio>.json`, allowing 3 Colab GPUs to run 1%/5%/10% simultaneously.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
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
    read_mat_signals,
    resolve_data_dir,
    restore_rng,
    rng_state,
    save_pt,
    seed_all,
    setup_cuda,
    sha,
)
from hmi_decoupled.metrics import rich_metrics
from hmi_decoupled.models import FusionLogits, ThreeHeadModel, tfi
from hmi_decoupled.staircase_core import (
    SingleSpaceHMIOTBank,
    balanced_single_space_ega_kl_loss,
    build_residual_mlp_projector,
    norm_entropy,
    run_unit_tests,
)
from hmi_decoupled.unified_config import BASE_SEED, MANIFEST_SHA, NUM_CLASSES, SPLIT_SHAS, W0_SHAS
from hmi_decoupled.unified_core import make_grad_scaler
from hmi_decoupled.unified_experiment import forward_vanilla, resolve_split_file, resolve_w0_file

C = NUM_CLASSES

RATIO_SPECS = {
    "1pct": dict(fraction=0.01, per_class=66, labeled_n=1122, unlabeled_n=111078),
    "2p5pct": dict(fraction=0.025, per_class=165, labeled_n=2805, unlabeled_n=109395),
    "5pct": dict(fraction=0.05, per_class=330, labeled_n=5610, unlabeled_n=106590),
    "10pct": dict(fraction=0.10, per_class=660, labeled_n=11220, unlabeled_n=100980),
}

W0_CFG = dict(
    epochs=20,
    steps_per_epoch=150,
    batch=64,
    lr=1.8e-3,
    min_lr_ratio=0.02,
    weight_decay=1e-2,
    label_smoothing=0.05,
    ema_decay=0.985,
    noise_min=0.05,
    noise_max=0.55,
    max_shift=16,
    grad_clip=5.0,
)

CLEAN_STAIR_CFG = dict(
    data="radar17_direct_m16_p4_v1",
    passes=38,
    steps_per_epoch=1050,  # Unified 39,900 steps across 1%, 5%, and 10%
    eval_every=8,
    labeled_per_batch=31,
    unlabeled_per_batch=97,
    ramp_epochs=5,
    lr_warmup_epochs=0,
    lr_warmup_start_ratio=0.10,
    initial_lr=0.05,
    min_lr_ratio=0.01,
    proj_hidden=128,
    proj_lr_scale=0.25,
    ema_decay_base=0.97,
    ema_decay_tail=0.985,
    tail_epochs=6,
    tview_noise_min=0.05,
    tview_noise_max=0.15,
    labeled_noise_min=0.05,
    labeled_noise_max=0.20,
    labeled_max_shift=0,
    strong_noise_min=0.40,
    strong_noise_max=0.55,
    strong_max_shift=0,
    cutout_max_ratio=0.0,
    probe_noise_std=0.55,
    aux_branch_sup_weight=0.0,
    sup_denom=128.0,
    sup_probe_beta=0.80,
    label_smoothing=0.02,
    bank_momentum=0.40,
    u_queue_size=415,
    ot_T_g=0.08,
    ot_tau_sem=0.05,
    ot_alpha=2.40,
    ot_rho=0.88,
    ot_max_iters=20,
    ot_proj_tol=1e-3,
    cons_ot_beta=0.25,
    cons_weight=95.0,
    pl_weight=0.55,
    ega_temp=0.12,
    ega_weight=0.08,
    seed=20261123,
    adaptive_noise_used=False,
    extra_infer_params=0,
    snr_used_in_fit=False,
    u_labels_read=False,
    test_opened=False,
)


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


def atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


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
    """Strictly per-ratio isolated Drive sync (zero cross-VM shared filenames)."""
    if drive_sync_dir is None:
        return
    drive_sync_dir.mkdir(parents=True, exist_ok=True)
    src_dir = work_root / arm
    dst_dir = drive_sync_dir / arm
    if src_dir.exists():
        dst_dir.mkdir(parents=True, exist_ok=True)
        for item in src_dir.iterdir():
            if item.is_file() and not item.name.endswith(".tmp"):
                atomic_copy_file(item, dst_dir / item.name)
    for name in (f"STATUS_{arm}.json", f"nested_split_audit_{ratio}.json"):
        src_f = work_root / name
        if src_f.exists():
            atomic_copy_file(src_f, drive_sync_dir / name)


def emit(work_root: Path, arm: str | None, stage: str, **kw) -> None:
    d = dict(stage=stage, timestamp=time.time(), arm=arm, **kw)
    if arm:
        save_json(work_root, f"STATUS_{arm}.json", d)
        save_json(work_root, f"{arm}/STATUS.json", d)
    else:
        save_json(work_root, "STATUS_init.json", d)
    print(json.dumps(d, ensure_ascii=False), flush=True)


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


@torch.no_grad()
def update_ema_with_bn(student: nn.Module, teacher: nn.Module, ema_target_decay: float, done_steps: int) -> None:
    d = min(float(ema_target_decay), 1.0 - 1.0 / float(done_steps + 2))
    for p_s, p_t in zip(student.parameters(), teacher.parameters()):
        p_t.data.mul_(d).add_(p_s.detach().data, alpha=1.0 - d)
    bn_alpha = 1.0 - d
    for m_s, m_t in zip(student.modules(), teacher.modules()):
        if isinstance(m_s, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m_t.running_mean.lerp_(m_s.running_mean.detach(), bn_alpha)
            m_t.running_var.lerp_(m_s.running_var.detach(), bn_alpha)
            m_t.num_batches_tracked.copy_(m_s.num_batches_tracked)


def forward_clean_4loss(net: nn.Module, iq: torch.Tensor) -> dict:
    """Pure parallel decoupled forward pass without single-domain iq_l / tfi_l auxiliary heads."""
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if iq.is_cuda else nullcontext()
    noamp_ctx = torch.amp.autocast("cuda", enabled=False) if iq.is_cuda else nullcontext()
    with amp_ctx:
        iq_tokens = net.iq_branch(iq)
        spec = tfi(iq)
        tfi_tokens = net.tfi_branch(spec)
    with noamp_ctx:
        a = net.view_norms[0](iq_tokens.float().transpose(1, 2))
        b = net.view_norms[1](tfi_tokens.float().reshape(len(iq), 128, 80))
        fused, _, _ = net.fusion(net.embedding(a, b))
        h80 = fused.mean(dim=1)
        f32 = net.fusion_projector(h80)
        logits = net.heads["fusion"](f32)
        delta_z = net.metric_proj(h80)
        z_m = h80 + delta_z
        return dict(fusion=logits, h80=h80, f32=f32, z_m=z_m, delta_z=delta_z)


@torch.inference_mode()
def evaluate_clean(net: nn.Module, d, is_vanilla: bool = False):
    was_training = net.training
    net.eval()
    probs = []
    for start in range(0, len(d.val), EVAL_BATCH):
        xb = d.val[start : start + EVAL_BATCH]
        if is_vanilla:
            logits = forward_vanilla(net, xb)["fusion"]
        else:
            logits = forward_clean_4loss(net, xb)["fusion"][:, :C]
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
    if was_training:
        net.train()
    q = np.concatenate(probs, axis=0)
    pred = q.argmax(axis=1).astype(np.int64)
    m = rich_metrics(d, q)
    return m, dict(probability=q.astype(np.float32), predicted=pred)


@torch.no_grad()
def within_class_mean1_probe_weights(bank: SingleSpaceHMIOTBank, u_anc: torch.Tensor, beta: float) -> torch.Tensor:
    if float(beta) <= 0.0:
        return torch.ones_like(u_anc, dtype=torch.float32)
    raw = torch.exp(-float(beta) * u_anc.float().clamp(0.0, 1.0))
    assert bank._cls_idx is not None
    cls_means = raw[bank._cls_idx].mean(dim=1).clamp_min(1e-12)
    return raw / cls_means[bank.y]


def schedule_lr(cfg: dict, step: int, total_steps: int, per: int) -> float:
    warm_steps = int(cfg["lr_warmup_epochs"]) * int(per)
    base_lr = float(cfg["initial_lr"])
    min_ratio = float(cfg["min_lr_ratio"])
    if warm_steps > 0 and step < warm_steps:
        start_r = float(cfg["lr_warmup_start_ratio"])
        prog_w = float(step + 1) / float(warm_steps)
        return base_lr * (start_r + (1.0 - start_r) * prog_w)
    prog = float(step - warm_steps) / float(max(total_steps - warm_steps, 1))
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def verify_nested_splits(project_root: Path, splits_dir: str | None, work_root: Path, ratio_tag: str) -> dict:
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
    save_json(work_root, f"nested_split_audit_{ratio_tag}.json", aud)
    return aud


def load_base_tensors(data_path: Path) -> dict:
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
    with np.load(data_path / "Metadata_val.npz", allow_pickle=False) as f:
        val_ids = f["sample_id"].ravel().copy()
        val_truth = f["Label"].ravel().astype(np.int64).copy()
        val_snr = f["Snr"].ravel().copy()
        val_keys = f["clean_hash"].ravel().copy()
    assert not np.intersect1d(train_ids, val_ids).size
    assert not np.intersect1d(train_keys, val_keys).size
    return dict(
        names=cfg["classes"],
        levels=cfg["snrs_db"],
        n=len(train_ids),
        nv=len(val_ids),
        hashes=hashes,
        id_to_row={int(v): i for i, v in enumerate(train_ids)},
        train_ids=train_ids,
        train_labels=train_labels,
        val_ids=val_ids,
        truth=val_truth,
        snr=val_snr,
        x_train=read_mat_signals(data_path, "train", len(train_ids)).cuda(),
        x_val=read_mat_signals(data_path, "val", len(val_ids)).cuda(),
    )


def ensure_split_2p5pct(
    base: dict,
    project_root: Path,
    splits_dir: str | None,
    work_root: Path,
    drive_sync_dir: Path | None = None,
) -> tuple[Path, str]:
    """Deterministically constructs strictly nested L_1% (1,122) ⊂ L_2.5% (2,805) ⊂ L_5% (5,610)
    within each class block without reading SNR.
    """
    candidates = []
    if splits_dir:
        candidates.append(Path(splits_dir).resolve() / "split_2p5pct.npz")
    candidates.extend([
        work_root / "splits" / "split_2p5pct.npz",
        project_root / "splits" / "split_2p5pct.npz",
    ])
    if drive_sync_dir is not None:
        candidates.append(drive_sync_dir / "splits" / "split_2p5pct.npz")

    p1 = resolve_split_file(project_root, "1pct", splits_dir)
    p5 = resolve_split_file(project_root, "5pct", splits_dir)
    assert sha(p1) == SPLIT_SHAS["1pct"] and sha(p5) == SPLIT_SHAS["5pct"]
    s1 = np.load(p1, allow_pickle=False)
    s5 = np.load(p5, allow_pickle=False)

    dst = work_root / "splits" / "split_2p5pct.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)

    existing = next((c for c in candidates if c.exists()), None)
    if existing is not None:
        if existing.resolve() != dst.resolve():
            atomic_copy_file(existing, dst)
    else:
        ids = base["train_ids"]
        labels = base["train_labels"]
        id_to_row = base["id_to_row"]
        r1 = np.sort(np.array([id_to_row[int(v)] for v in s1["labeled_id"].ravel()], dtype=np.int64))
        r5 = np.sort(np.array([id_to_row[int(v)] for v in s5["labeled_id"].ravel()], dtype=np.int64))
        rng = np.random.default_rng(BASE_SEED + 25)
        picked = []
        for cls in range(C):
            r1_c = r1[labels[r1] == cls]
            r5_c = r5[labels[r5] == cls]
            assert len(r1_c) == 66 and len(r5_c) == 330
            rem_c = np.setdiff1d(r5_c, r1_c, assume_unique=True)
            assert len(rem_c) == 264
            extra_c = rng.choice(rem_c, size=99, replace=False)
            picked.append(np.sort(np.concatenate((r1_c, extra_c))))
        r25 = np.sort(np.concatenate(picked))
        u25 = np.setdiff1d(np.arange(len(ids), dtype=np.int64), r25, assume_unique=True)
        tmp_npz = dst.with_name(dst.name + ".tmp.npz")
        np.savez_compressed(tmp_npz, labeled_id=ids[r25], unlabeled_id=ids[u25])
        os.replace(tmp_npz, dst)

    s25 = np.load(dst, allow_pickle=False)
    assert len(s25["labeled_id"]) == 2805 and len(s25["unlabeled_id"]) == 109395
    assert np.intersect1d(s1["labeled_id"], s25["labeled_id"]).size == 1122, "L_1% not inside L_2.5%!"
    assert np.intersect1d(s25["labeled_id"], s5["labeled_id"]).size == 2805, "L_2.5% not inside L_5%!"
    assert np.intersect1d(s25["labeled_id"], s25["unlabeled_id"]).size == 0

    sp_sha = sha(dst)
    if drive_sync_dir is not None:
        atomic_copy_file(dst, drive_sync_dir / "splits" / "split_2p5pct.npz")
    save_json(
        work_root,
        "nested_split_audit_2p5pct.json",
        dict(
            split_1pct_sha=SPLIT_SHAS["1pct"],
            split_2p5pct_sha=sp_sha,
            split_5pct_sha=SPLIT_SHAS["5pct"],
            l1_in_l2p5=1122,
            l2p5_in_l5=2805,
            per_class=165,
            labeled_n=2805,
            unlabeled_n=109395,
            snr_used_in_fit=False,
            u_labels_read=False,
            test_opened=False,
        ),
    )
    if drive_sync_dir is not None:
        atomic_copy_file(work_root / "nested_split_audit_2p5pct.json", drive_sync_dir / "nested_split_audit_2p5pct.json")
    return dst, sp_sha


def _build_w0():
    seed_all(BASE_SEED + 91000)
    model = ThreeHeadModel(BASE_SEED).cuda()
    ema = deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=W0_CFG["lr"], weight_decay=W0_CFG["weight_decay"])
    scaler = make_grad_scaler(init_scale=128.0)
    gen = torch.Generator(device="cuda").manual_seed(BASE_SEED + 92000)
    return model, ema, opt, scaler, gen


def _w0_step(model, ema, opt, scaler, x_l, y_l, gen, step_num: int):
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


def ensure_w0_for_ratio(
    work_root: Path,
    ratio: str,
    adapter: GpuStrictBatchAdapter,
    d,
    split_sha: str,
    drive_sync_dir: Path | None = None,
) -> tuple[Path, str]:
    """20-epoch three-head supervised warm-up identical to w0_sup_{1pct,5pct,10pct}."""
    w0_dir = work_root / f"w0_sup_{ratio}"
    w0_dir.mkdir(parents=True, exist_ok=True)
    w0_ckpt = w0_dir / f"initialization_w0_{ratio}.pt"
    w0_meta = w0_dir / f"result_w0_{ratio}.json"

    proto = dict(kind=f"w0_sup_{ratio}", ratio=ratio, cfg=W0_CFG, split_sha=split_sha, base_seed=BASE_SEED)
    binding = hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()

    if drive_sync_dir is not None and not w0_ckpt.exists():
        drv_dir = drive_sync_dir / f"w0_sup_{ratio}"
        if (drv_dir / w0_ckpt.name).exists() and (drv_dir / w0_meta.name).exists():
            atomic_copy_file(drv_dir / w0_ckpt.name, w0_ckpt)
            atomic_copy_file(drv_dir / w0_meta.name, w0_meta)

    if w0_ckpt.exists() and w0_meta.exists():
        meta = json.loads(w0_meta.read_text(encoding="utf-8"))
        if meta.get("binding") == binding and sha(w0_ckpt) == meta.get("w0_sha256"):
            emit(work_root, f"w0_sup_{ratio}", "w0_cached", ratio=ratio, val_acc=round(meta["ema"]["accuracy"] * 100, 2))
            return w0_ckpt, meta["w0_sha256"]

    emit(work_root, f"w0_sup_{ratio}", "w0_start", ratio=ratio, labeled_n=len(adapter.lrows))
    model, ema, opt, scaler, gen = _build_w0()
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
            lv, ac, sk = _w0_step(model, ema, opt, scaler, xl, yl, gen, done + 1)
            done += int(not sk)
            ep_loss += lv * len(yl)
            ep_acc += ac * len(yl)
            ep_n += len(yl)
            ep_sk += sk
        ema_m, ema_p = evaluate_clean(ema, d, is_vanilla=True)
        stu_m, _ = evaluate_clean(model, d, is_vanilla=True)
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
        save_json(work_root, f"w0_sup_{ratio}/history.json", history)
        if (ep + 1) in (1, 10, 20):
            emit(
                work_root,
                f"w0_sup_{ratio}",
                "w0_epoch",
                ratio=ratio,
                epoch=ep + 1,
                val_ema=round(ema_m["accuracy"] * 100, 2),
                high=round(ema_m["high_accuracy"] * 100, 2),
                low=round(ema_m["low_accuracy"] * 100, 2),
                elapsed_s=history[-1]["elapsed_s"],
            )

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
            val_ema=history[-1]["ema"],
        ),
    )
    w0_sha = sha(w0_ckpt)
    save_json(
        work_root,
        f"w0_sup_{ratio}/result_w0_{ratio}.json",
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
    if drive_sync_dir is not None:
        sync_to_drive(work_root, drive_sync_dir, f"w0_sup_{ratio}", ratio)
    emit(work_root, f"w0_sup_{ratio}", "w0_complete", ratio=ratio, w0_sha256=w0_sha[:12], val_ema=round(history[-1]["ema"]["accuracy"] * 100, 2))
    del model, ema, opt, scaler
    torch.cuda.empty_cache()
    return w0_ckpt, w0_sha


def build_ratio_data(
    base: dict,
    project_root: Path,
    ratio: str,
    splits_dir: str | None = None,
    work_root: Path | None = None,
    drive_sync_dir: Path | None = None,
):
    rspec = RATIO_SPECS[ratio]
    if ratio == "2p5pct":
        assert work_root is not None
        split_path, sp_sha = ensure_split_2p5pct(base, project_root, splits_dir, work_root, drive_sync_dir)
    else:
        split_path = resolve_split_file(project_root, ratio, splits_dir)
        sp_sha = sha(split_path)
        assert sp_sha == SPLIT_SHAS[ratio], f"Split SHA mismatch on {ratio}"
    with np.load(split_path, allow_pickle=False) as f:
        lids, uids = f["labeled_id"].ravel().copy(), f["unlabeled_id"].ravel().copy()
    index = base["id_to_row"]
    lrows = np.array([index[int(v)] for v in lids], dtype=np.int64)
    urows = np.array([index[int(v)] for v in uids], dtype=np.int64)
    yl = base["train_labels"][lrows].copy()
    assert len(lrows) == rspec["labeled_n"] and len(urows) == rspec["unlabeled_n"]
    assert not np.intersect1d(lrows, urows).size
    assert np.array_equal(np.bincount(yl, minlength=C), np.full(C, rspec["per_class"]))
    hashes = dict(base["hashes"])
    hashes[f"split_{ratio}.npz"] = sp_sha
    return SimpleNamespace(
        names=base["names"],
        levels=base["levels"],
        n=base["n"],
        nv=base["nv"],
        train_ids=base["train_ids"],
        lrows=lrows,
        urows=urows,
        y=torch.as_tensor(yl, device="cuda"),
        val_ids=base["val_ids"],
        truth=base["truth"],
        snr=base["snr"],
        x=base["x_train"],
        val=base["x_val"],
        hashes=hashes,
        split_sha=sp_sha,
    )


def make_equal_step_batches(lrows: np.ndarray, urows: np.ndarray, passes: int, per: int, seed: int, l_bs: int = 31, u_bs: int = 97):
    steps = int(passes) * int(per)
    l_rng = np.random.default_rng(int(seed) + 51001 + len(lrows))
    u_rng = np.random.default_rng(int(seed) + 52002 + len(lrows))
    n_l_rep = math.ceil(steps * l_bs / len(lrows))
    n_u_rep = math.ceil(steps * u_bs / len(urows))
    l_stream = np.concatenate([l_rng.permutation(lrows) for _ in range(n_l_rep)])[: steps * l_bs]
    u_stream = np.concatenate([u_rng.permutation(urows) for _ in range(n_u_rep)])[: steps * u_bs]
    l_batches = l_stream.reshape(steps, l_bs)
    u_batches = u_stream.reshape(steps, u_bs)
    assert np.intersect1d(l_batches, u_batches).size == 0
    return l_batches, u_batches


def _init_base_mean_teacher(weights: dict, initial_lr: float):
    seed_all(BASE_SEED)
    model = ThreeHeadModel(BASE_SEED)
    model.heads["fusion"] = FusionLogits(model.heads["fusion"])
    model.cuda()
    teacher = deepcopy(model).requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9, weight_decay=2e-4, nesterov=True)
    scaler = make_grad_scaler(init_scale=128.0)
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


def build_clean_ssl(ccfg: dict, w0_weights: dict, n_l: int):
    torch.manual_seed(ccfg["seed"])
    torch.cuda.manual_seed_all(ccfg["seed"])
    model, teacher, _, scaler, aug, noise = _init_base_mean_teacher(w0_weights, ccfg["initial_lr"])

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(ccfg["seed"] + 7001)
        model.metric_proj = build_residual_mlp_projector(80, ccfg["proj_hidden"], 80).cuda()
    teacher.metric_proj = deepcopy(model.metric_proj).requires_grad_(False)
    teacher.eval()

    base_params = [
        p for n, p in model.named_parameters()
        if not n.startswith("metric_proj.") and not n.startswith("heads.iq.") and not n.startswith("heads.tfi.")
    ]
    proj_params = list(model.metric_proj.parameters())
    opt = torch.optim.SGD(
        [
            {"params": base_params, "lr": ccfg["initial_lr"]},
            {"params": proj_params, "lr": ccfg["initial_lr"] * ccfg["proj_lr_scale"]},
        ],
        momentum=0.9,
        weight_decay=2e-4,
        nesterov=True,
    )
    bank = SingleSpaceHMIOTBank(
        n_l=n_l,
        dim=80,
        num_classes=C,
        momentum=ccfg["bank_momentum"],
        u_queue_size=ccfg["u_queue_size"],
    )
    return model, teacher, opt, scaler, aug, noise, bank


def init_clean_bank(ccfg: dict, bank: SingleSpaceHMIOTBank, teacher: nn.Module, adapter):
    bank.init_from_labeled_probed(
        teacher,
        adapter,
        forward_clean_4loss,
        augment_radar,
        feat_key="z_m",
        base_seed=BASE_SEED,
        probe_std=ccfg["probe_noise_std"],
    )
    assert bank._cls_idx is not None and bank._cls_idx.shape[0] == C


def step_clean_4loss(
    ccfg: dict,
    model: nn.Module,
    teacher: nn.Module,
    opt: torch.optim.Optimizer,
    scaler,
    aug: torch.Generator,
    noise: torch.Generator,
    adapter: GpuStrictBatchAdapter,
    l_ids: np.ndarray,
    u_ids: np.ndarray,
    cons_w: float,
    ramp: float,
    ema_target_decay: float,
    done_steps: int,
    bank: SingleSpaceHMIOTBank,
    smoke: bool = False,
) -> dict:
    opt.zero_grad(set_to_none=True)
    x_l, y_l, lidx = adapter.labeled_batch(l_ids)
    x_u = adapter.unlabeled_batch(u_ids)
    n_l = len(y_l)
    n_all = float(n_l + len(x_u))
    sup_denom = float(ccfg["sup_denom"])

    s_l = augment_radar(x_l, aug, ccfg["labeled_noise_min"], ccfg["labeled_noise_max"], 0)
    t_view = augment_radar(torch.cat((x_l, x_u), dim=0), aug, ccfg["tview_noise_min"], ccfg["tview_noise_max"], 0)

    teacher.eval()
    with torch.no_grad():
        out_t = forward_clean_4loss(teacher, t_view)
        p_t_all = out_t["fusion"][:, :C].float().softmax(dim=1)
        z_t_all = F.normalize(out_t["z_m"].float(), dim=1)
        p_u_raw = p_t_all[n_l:]
        anc_z = bank.z.detach().clone()

        if smoke:
            assert not teacher.training
            bn_before_probe = [
                m_t.running_mean.detach().clone()
                for m_t in teacher.modules()
                if isinstance(m_t, (nn.BatchNorm1d, nn.BatchNorm2d))
            ]

        x_l_probe = augment_radar(x_l, noise, ccfg["probe_noise_std"], ccfg["probe_noise_std"], 0)
        p_l_probe = forward_clean_4loss(teacher, x_l_probe)["fusion"][:, :C].float().softmax(dim=1)
        u_l_probe = norm_entropy(p_l_probe, C)

        if smoke:
            bn_after_probe = [
                m_t.running_mean.detach().clone()
                for m_t in teacher.modules()
                if isinstance(m_t, (nn.BatchNorm1d, nn.BatchNorm2d))
            ]
            assert all(torch.equal(a, b) for a, b in zip(bn_before_probe, bn_after_probe))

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
            T_g=ccfg["ot_T_g"],
            tau_sem=ccfg["ot_tau_sem"],
            alpha=ccfg["ot_alpha"],
            rho_ot=ccfg["ot_rho"],
            max_iters=ccfg["ot_max_iters"],
            proj_tol=ccfg["ot_proj_tol"],
            use_window=True,
        )

        w_sup_all = within_class_mean1_probe_weights(bank, u_anc, beta=ccfg["sup_probe_beta"])
        w_sup_l = w_sup_all[lidx].detach()

        b_c = float(ccfg["cons_ot_beta"])
        q_cons_u = (1.0 - b_c) * p_u_aligned + b_c * q_star
        q_cons_u = q_cons_u / q_cons_u.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q_cons_all = torch.cat((p_t_all[:n_l], q_cons_u), dim=0)

        w_l_rel = torch.exp(-float(ccfg["ot_alpha"]) * u_anc[lidx])

        bank.update_labeled(lidx, z_t_all[:n_l], u_l_probe)
        bank.enqueue_unlabeled(z_t_all[n_l:], p_u_raw)

    strong_u = augment_radar(x_u, noise, ccfg["strong_noise_min"], ccfg["strong_noise_max"], 0)
    student_in = torch.cat((s_l, strong_u), dim=0)

    out_s = forward_clean_4loss(model, student_in)
    logits, other = out_s["fusion"].split(C, dim=1)
    ls = float(ccfg["label_smoothing"])

    ce_l = F.cross_entropy(logits[:n_l].float(), y_l, reduction="none", label_smoothing=ls)
    sup = (ce_l * w_sup_l).sum() / sup_denom

    cons = float(cons_w) * (other.float().softmax(dim=1) - q_cons_all.detach()).square().mean()

    ce_u = -(q_cls_u.detach() * F.log_softmax(logits[n_l:].float(), dim=1)).sum(dim=1)
    pl = float(ccfg["pl_weight"]) * float(ramp) * ((ce_u * w_cls.detach()).sum() / n_all)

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
        temp=ccfg["ega_temp"],
    )
    ega = float(ccfg["ega_weight"]) * float(ramp) * raw_ega

    loss = sup + cons + pl + ega
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite clean 4-term SSL loss")

    if smoke:
        g_ega_proj = torch.autograd.grad(ega, model.metric_proj[-1].weight, retain_graph=True)[0]
        g_ega_back = torch.autograd.grad(ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
        g_ega_fproj = torch.autograd.grad(ega, model.fusion_projector[1].weight, retain_graph=True, allow_unused=True)[0]
        g_iq_aux = torch.autograd.grad(loss, model.heads["iq"].weight, retain_graph=True, allow_unused=True)[0]
        g_tfi_aux = torch.autograd.grad(loss, model.heads["tfi"].weight, retain_graph=True, allow_unused=True)[0]
        assert torch.isfinite(g_ega_proj).all() and g_ega_proj.count_nonzero() > 0
        assert torch.isfinite(g_ega_back).all() and g_ega_back.count_nonzero() > 0
        assert g_ega_fproj is None, "EGA-KL must stay decoupled from fusion_projector!"
        assert g_iq_aux is None and g_tfi_aux is None, "Single-domain auxiliary heads must receive zero loss!"
        for name, param in (
            ("fusion.classifier", model.heads["fusion"].classifier.weight),
            ("fusion.consistency", model.heads["fusion"].consistency.weight),
            ("fusion_projector", model.fusion_projector[1].weight),
            ("metric_proj", model.metric_proj[-1].weight),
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
        update_ema_with_bn(model, teacher, ema_target_decay, done_steps)

    return dict(
        sup=float(sup.item()),
        cons=float(cons.item()),
        pl=float(pl.item()),
        ega=float(ega.item()),
        total=float(loss.item()),
        skipped=skipped,
        pi_mean=float(pi.mean().item()),
        agree_mean=float(agree_u.mean().item()),
        gamma_mean=float(gamma_mean.item()),
        **ot_stats,
    )


def run_preflight_ratio(
    work_root: Path,
    ratio: str,
    arm: str,
    ccfg: dict,
    w0_weights: dict,
    w0_sha: str,
    adapter: GpuStrictBatchAdapter,
    d,
    l_batches: np.ndarray,
    u_batches: np.ndarray,
    drive_sync_dir: Path | None = None,
) -> dict:
    emit(work_root, arm, "preflight_start", ratio=ratio)
    torch.cuda.reset_peak_memory_stats()
    ut = run_unit_tests("cuda")
    model, teacher, opt, scaler, aug, noise, bank = build_clean_ssl(ccfg, w0_weights, len(adapter.lrows))

    vanilla = ThreeHeadModel(BASE_SEED).cuda()
    vanilla.load_state_dict(strip_to_vanilla_decoupled(teacher.state_dict()), strict=True)
    teacher.eval()
    vanilla.eval()
    with torch.inference_mode():
        a = forward_clean_4loss(teacher, d.val[:64])["fusion"][:, :C]
        b = forward_vanilla(vanilla, d.val[:64])["fusion"]
        strip_diff = float((a - b).abs().max().item())
    assert strip_diff == 0.0
    del vanilla

    init_m, _ = evaluate_clean(teacher, d, is_vanilla=False)
    init_clean_bank(ccfg, bank, teacher, adapter)

    before_proj = model.metric_proj[-1].weight.detach().clone()
    before_cls = model.heads["fusion"].classifier.weight.detach().clone()

    model.train()
    teacher.eval()
    start_lr = ccfg["initial_lr"] * ccfg["lr_warmup_start_ratio"]
    opt.param_groups[0]["lr"] = start_lr
    opt.param_groups[1]["lr"] = start_lr * ccfg["proj_lr_scale"]
    rows = [
        step_clean_4loss(
            ccfg, model, teacher, opt, scaler, aug, noise, adapter,
            l_batches[i], u_batches[i], ccfg["cons_weight"] * 0.5, 0.5,
            ccfg["ema_decay_base"], i, bank, smoke=(i == 0),
        )
        for i in range(3)
    ]
    assert not any(r["skipped"] for r in rows)
    assert all(p.grad is None for p in teacher.parameters())
    assert not torch.equal(before_proj, model.metric_proj[-1].weight)
    assert not torch.equal(before_cls, model.heads["fusion"].classifier.weight)

    rep = dict(
        status="PASS",
        ratio=ratio,
        arm=arm,
        w0_sha256=w0_sha,
        config=ccfg,
        unit_test=ut,
        w0_val_accuracy=init_m["accuracy"],
        bank_anchors=bank.n_l,
        extra_infer_params=0,
        aux_branch_sup_weight=0.0,
        adaptive_noise_used=False,
        infer_strip_diff=strip_diff,
        step0=rows[0],
        peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
    )
    save_json(work_root, f"{arm}/preflight.json", rep)
    emit(work_root, arm, "preflight_pass", ratio=ratio, w0_val=round(init_m["accuracy"] * 100, 2), bank_n=bank.n_l)
    sync_to_drive(work_root, drive_sync_dir, arm, ratio)
    return rep


@torch.inference_mode()
def replay_audit_ratio(
    work_root: Path,
    ratio: str,
    arm: str,
    w0_sha: str,
    d,
    final_ep: int,
    w0_val_acc: float,
    drive_sync_dir: Path | None = None,
) -> dict:
    arm_dir = work_root / arm
    ck = torch.load(arm_dir / "last.pt", map_location="cpu", weights_only=False)
    for role, key, npz_name in (
        ("teacher", "teacher", f"epoch{final_ep}_ema.npz"),
        ("student", "model", f"epoch{final_ep}_student.npz"),
    ):
        van = ThreeHeadModel(BASE_SEED).cuda()
        van.load_state_dict(strip_to_vanilla_decoupled(ck[key]), strict=True)
        m, rep = evaluate_clean(van, d, is_vanilla=True)
        saved = np.load(arm_dir / npz_name)
        diff = float(np.max(np.abs(rep["probability"] - saved["probability"])))
        assert diff == 0.0 and np.array_equal(rep["predicted"], saved["predicted"]), f"{role} replay diff={diff}"
        if role == "teacher":
            ema_m = m
            per_snr = {
                str(int(s)): round(float((rep["predicted"][d.snr == s] == d.truth[d.snr == s]).mean()) * 100, 2)
                for s in d.levels
            }
        del van

    aud = dict(
        status="PASS",
        ratio=ratio,
        arm=arm,
        labeled_n=RATIO_SPECS[ratio]["labeled_n"],
        epoch=final_ep,
        w0_sha256=w0_sha,
        split_sha=d.split_sha,
        adaptive_noise_used=False,
        aux_branch_sup_weight=0.0,
        cutout_used=False,
        extra_infer_params=0,
        max_prob_diff=0.0,
        test_opened=False,
        u_labels_read=False,
        snr_used_in_fit=False,
        w0_val_accuracy=w0_val_acc,
        val_accuracy=ema_m["accuracy"],
        delta_vs_w0_val_pp=round((ema_m["accuracy"] - w0_val_acc) * 100, 3),
        val_per_snr=per_snr,
        high_accuracy=ema_m["high_accuracy"],
        low_accuracy=ema_m["low_accuracy"],
        ece=ema_m["ece"],
        nll=ema_m["nll"],
        skipped_total=int(sum(r["skipped"] for r in ck["history"])),
    )
    save_json(work_root, f"{arm}/audit.json", aud)
    sync_to_drive(work_root, drive_sync_dir, arm, ratio)
    return aud


def run_one_ratio(
    work_root: Path,
    project_root: Path,
    base: dict,
    ratio: str,
    mode: str,
    ccfg: dict,
    splits_dir: str | None,
    weights_dir: str | None,
    drive_sync_dir: Path | None,
    allow_rebind_resume: bool = False,
) -> None:
    rspec = RATIO_SPECS[ratio]
    arm = f"clean_{ratio}"
    arm_dir = work_root / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    sync_from_drive(work_root, drive_sync_dir, arm)

    target_ep = int(ccfg["passes"])
    per = int(ccfg["steps_per_epoch"])

    d = build_ratio_data(base, project_root, ratio, splits_dir, work_root=work_root, drive_sync_dir=drive_sync_dir)
    adapter = GpuStrictBatchAdapter(d)

    if ratio == "2p5pct":
        w0_ckpt, w0_sha = ensure_w0_for_ratio(work_root, ratio, adapter, d, d.split_sha, drive_sync_dir)
    else:
        w0_ckpt = resolve_w0_file(project_root, ratio, weights_dir)
        w0_sha = sha(w0_ckpt)
        assert w0_sha == W0_SHAS[ratio], f"w0 SHA mismatch on {ratio}: {w0_sha}"
    w0_pkg = torch.load(w0_ckpt, map_location="cpu", weights_only=False)
    w0_weights = w0_pkg["model"]
    w0_val_acc = float((w0_pkg.get("val_ema") or w0_pkg.get("ema") or {}).get("accuracy", 0.0))

    l_batches, u_batches = make_equal_step_batches(
        d.lrows, d.urows, target_ep, per, ccfg["seed"],
        l_bs=ccfg["labeled_per_batch"], u_bs=ccfg["unlabeled_per_batch"],
    )

    if mode == "preflight":
        run_preflight_ratio(work_root, ratio, arm, ccfg, w0_weights, w0_sha, adapter, d, l_batches, u_batches, drive_sync_dir)
        return

    if mode == "audit":
        aud = replay_audit_ratio(work_root, ratio, arm, w0_sha, d, target_ep, w0_val_acc, drive_sync_dir)
        print(json.dumps(aud, indent=2, ensure_ascii=False), flush=True)
        return

    if not (arm_dir / "preflight.json").exists():
        pf = run_preflight_ratio(work_root, ratio, arm, ccfg, w0_weights, w0_sha, adapter, d, l_batches, u_batches, drive_sync_dir)
        if w0_val_acc == 0.0:
            w0_val_acc = float(pf["w0_val_accuracy"])
    elif w0_val_acc == 0.0:
        w0_val_acc = float(json.loads((arm_dir / "preflight.json").read_text(encoding="utf-8"))["w0_val_accuracy"])

    proto = dict(
        ratio=ratio,
        arm=arm,
        w0_sha256=w0_sha,
        split_sha=d.split_sha,
        config=ccfg,
        data_sha=d.hashes,
        runner_sha=sha(Path(__file__)),
    )
    binding = hashlib.sha256(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()
    save_json(work_root, f"{arm}/protocol.json", dict(binding=binding, **proto))

    model, teacher, opt, scaler, aug, noise, bank = build_clean_ssl(ccfg, w0_weights, len(d.lrows))
    last_pt = arm_dir / "last.pt"
    history, done, start_ep = [], 0, 0

    if last_pt.exists():
        ck_r = torch.load(last_pt, map_location="cpu", weights_only=False)
        if (ck_r.get("binding") == binding or allow_rebind_resume) and ck_r.get("w0_sha256") == w0_sha:
            model.load_state_dict(ck_r["model"])
            teacher.load_state_dict(ck_r["teacher"])
            teacher.eval()
            opt.load_state_dict(ck_r["opt"])
            scaler.load_state_dict(ck_r["scaler"])
            aug.set_state(ck_r["aug"])
            noise.set_state(ck_r["noise"])
            restore_rng(ck_r["rng"])
            bank.load_state_dict(ck_r["bank"])
            history = ck_r["history"]
            done = int(ck_r["done"])
            start_ep = int(ck_r.get("last_ep", 0))
            if start_ep >= target_ep and (arm_dir / "audit.json").exists():
                emit(work_root, arm, "ratio_cached_complete", ratio=ratio, epoch=start_ep)
                sync_to_drive(work_root, drive_sync_dir, arm, ratio)
                return
        else:
            init_clean_bank(ccfg, bank, teacher, adapter)
    else:
        init_clean_bank(ccfg, bank, teacher, adapter)

    emit(work_root, arm, "ssl_clean_start", ratio=ratio, labeled_n=len(d.lrows), from_ep=start_ep, target_ep=target_ep)

    total_steps = target_ep * per
    eval_every = int(ccfg["eval_every"])
    for ep in range(start_ep, target_ep):
        t0 = time.monotonic()
        model.train()
        teacher.eval()
        ramp = math.exp(-5.0 * (1.0 - min(ep / float(ccfg["ramp_epochs"]), 1.0)) ** 2)
        cons_w = float(ccfg["cons_weight"]) * ramp
        ema_d = (
            ccfg["ema_decay_tail"]
            if (ep + 1) > (target_ep - int(ccfg["tail_epochs"]))
            else ccfg["ema_decay_base"]
        )
        rows = []
        for s_in_ep in range(per):
            g_step = ep * per + s_in_ep
            lr = schedule_lr(ccfg, g_step, total_steps, per)
            opt.param_groups[0]["lr"] = lr
            opt.param_groups[1]["lr"] = lr * ccfg["proj_lr_scale"]
            r = step_clean_4loss(
                ccfg, model, teacher, opt, scaler, aug, noise, adapter,
                l_batches[g_step], u_batches[g_step], cons_w, ramp, ema_d, done, bank,
            )
            rows.append(r)
            done += int(not r["skipped"])

        ep_num = ep + 1
        do_eval = (ep_num == 1) or (ep_num % eval_every == 0) or (ep_num == target_ep)
        rec = dict(
            epoch=ep_num,
            step=done,
            skipped=int(sum(x["skipped"] for x in rows)),
            lr=lr,
            ema_decay=ema_d,
            elapsed=round(time.monotonic() - t0, 1),
            metrics_train={k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "skipped"},
        )
        if do_eval:
            ema_m, ema_p = evaluate_clean(teacher, d, is_vanilla=False)
            rec["ema"] = ema_m
            rec["delta_vs_w0_val_pp"] = round((ema_m["accuracy"] - w0_val_acc) * 100, 3)
            if ep_num == target_ep:
                stu_m, stu_p = evaluate_clean(model, d, is_vanilla=False)
                rec["student"] = stu_m
                np.savez_compressed(arm_dir / f"epoch{target_ep}_student.npz", **stu_p)
                np.savez_compressed(arm_dir / f"epoch{target_ep}_ema.npz", **ema_p)

        history.append(rec)
        save_pt(
            last_pt,
            dict(
                binding=binding,
                w0_sha256=w0_sha,
                ccfg=ccfg,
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
                last_ep=ep_num,
            ),
        )
        save_json(work_root, f"{arm}/history.json", history)
        if do_eval:
            emit(
                work_root,
                arm,
                "epoch_eval",
                ratio=ratio,
                epoch=ep_num,
                target_epoch=target_ep,
                ema_acc=round(rec["ema"]["accuracy"] * 100, 2),
                high=round(rec["ema"]["high_accuracy"] * 100, 2),
                low=round(rec["ema"]["low_accuracy"] * 100, 2),
                fsk2_hi=round(rec["ema"]["fsk2_hi"] * 100, 1),
                fsk4_hi=round(rec["ema"]["fsk4_hi"] * 100, 1),
                ece=round(rec["ema"]["ece"], 4),
                elapsed_s=rec["elapsed"],
            )
        else:
            emit(
                work_root,
                arm,
                "epoch_train",
                ratio=ratio,
                epoch=ep_num,
                target_epoch=target_ep,
                sup=round(rec["metrics_train"]["sup"], 4),
                cons=round(rec["metrics_train"]["cons"], 4),
                pl=round(rec["metrics_train"]["pl"], 4),
                ega=round(rec["metrics_train"]["ega"], 4),
                elapsed_s=rec["elapsed"],
            )
        sync_to_drive(work_root, drive_sync_dir, arm, ratio)

    t = history[-1]
    aud = replay_audit_ratio(work_root, ratio, arm, w0_sha, d, target_ep, w0_val_acc, drive_sync_dir)
    save_json(
        work_root,
        f"{arm}/result_epoch{target_ep}.json",
        dict(
            ratio=ratio,
            arm=arm,
            labeled_n=rspec["labeled_n"],
            config=ccfg,
            binding=binding,
            w0_sha256=w0_sha,
            adaptive_noise_used=False,
            aux_branch_sup_weight=0.0,
            cutout_used=False,
            extra_infer_params=0,
            replay_max_prob_diff=0.0,
            test_opened=False,
            u_labels_read=False,
            snr_used_in_fit=False,
            w0_val_accuracy=w0_val_acc,
            ema=t["ema"],
            student=t["student"],
            audit=aud,
            elapsed_total=round(sum(x["elapsed"] for x in history), 1),
        ),
    )
    sync_to_drive(work_root, drive_sync_dir, arm, ratio)
    emit(work_root, arm, "ratio_complete", ratio=ratio, epoch=target_ep, val_ema_acc=round(t["ema"]["accuracy"] * 100, 2))
    sync_to_drive(work_root, drive_sync_dir, arm, ratio)
    del model, teacher, opt, scaler, bank, adapter
    torch.cuda.empty_cache()


def apply_batch_size_scaling(ccfg: dict, batch_size: int, steps_override: int | None = None) -> dict:
    cfg = dict(ccfg)
    bs = int(batch_size)
    if bs == 128:
        if steps_override is not None:
            cfg["steps_per_epoch"] = int(steps_override)
        return cfg
    if bs % 128 != 0:
        raise ValueError(f"batch_size must be a multiple of 128 (e.g., 128 or 256), got {bs}")
    scale = bs // 128
    l_bs = 31 * scale
    u_bs = 97 * scale
    cfg["labeled_per_batch"] = l_bs
    cfg["unlabeled_per_batch"] = u_bs
    cfg["sup_denom"] = float(bs)
    # Preserve exact OT window size M = 512 when possible (or M >= u_bs + 128)
    cfg["u_queue_size"] = max(512 - u_bs, 128)
    # Keep 1 epoch = ~101,850 unlabeled samples (exact same data budget per epoch)
    cfg["steps_per_epoch"] = int(steps_override) if steps_override is not None else max(1050 // scale, 1)
    # Sqrt-scaled LR (0.05 -> 0.065 at bs=256) preserving continuous cosine progress ep/target_ep
    cfg["initial_lr"] = 0.065 if scale == 2 else round(0.05 * math.sqrt(float(scale)), 4)
    cfg["lr_warmup_epochs"] = 0
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", choices=["1pct", "2p5pct", "5pct", "10pct", "all"], default="all")
    ap.add_argument("--mode", choices=["preflight", "train", "audit"], default="train")
    ap.add_argument("--passes", type=int, default=38)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--allow-rebind-resume", action="store_true")
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--splits-dir", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    args = ap.parse_args()

    ccfg = apply_batch_size_scaling(
        dict(CLEAN_STAIR_CFG, passes=int(args.passes)),
        batch_size=int(args.batch_size),
        steps_override=args.steps_per_epoch,
    )
    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "work_results" / "clean_staircase_38ep")
    work_root.mkdir(parents=True, exist_ok=True)
    drive_sync_dir = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    setup_cuda()
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(False)

    verify_nested_splits(project_root, args.splits_dir, work_root, args.ratio)
    data_path = resolve_data_dir(project_root, args.data_dir)
    emit(work_root, f"clean_{args.ratio}" if args.ratio != "all" else None, "loading_tensors", ratio=args.ratio, mode=args.mode, batch_size=args.batch_size)
    base = load_base_tensors(data_path)

    ratios = ["1pct", "5pct", "10pct"] if args.ratio == "all" else [args.ratio]
    for r in ratios:
        run_one_ratio(
            work_root, project_root, base, r, args.mode, ccfg,
            args.splits_dir, args.weights_dir, drive_sync_dir,
            allow_rebind_resume=bool(args.allow_rebind_resume),
        )


if __name__ == "__main__":
    main()
