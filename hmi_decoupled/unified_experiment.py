"""Unified 40-Epoch Semi-Supervised Runner (Zero Adaptive Noise) for
HMI-OT + CG-EGA Progressive Ablation (1% M2 / M3) and Nested Multi-Ratio (1% / 5% / 10%).

All arms and label budgets use identical fixed random AWGN augmentation:
  - labeled student view: [0.05, 0.20]
  - teacher weak view:    [0.05, 0.15]
  - unlabeled strong view:[0.40, 0.55]
  - labeled probe view:   0.55

All runs share unified hyperparameters, within-class conditional probe-weighted L_sup,
fixed 1,145 steps/epoch (45,800 steps over 40 epochs), and strict bit-exact vanilla
ThreeHeadModel replay audit (extra_infer_params = 0, max_prob_diff = 0.0).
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
import random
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
from hmi_decoupled.unified_config import (
    BASE_SEED,
    DEFAULT_RUNS,
    FUSED_DIM,
    MANIFEST_SHA,
    NUM_CLASSES,
    SPLIT_SHAS,
    UNIFIED_ARM_SPECS,
    UNIFIED_CONFIG,
    UNIFIED_RATIO_SPECS,
    W0_SHAS,
)
from hmi_decoupled.unified_core import (
    UnifiedHMIOTBank,
    apply_bounded_residual,
    build_residual_mlp_projector,
    make_batches_fixed_steps,
    make_grad_scaler,
    norm_entropy,
    run_unit_tests,
    soft_core_ega_kl_loss,
    strip_to_vanilla_decoupled,
    within_class_conditional_probe_weights,
)

C = NUM_CLASSES


def save_json(root: Path, rel: str, value) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def sync_from_drive(work_root: Path, drive_sync_dir: Path | None, run_tag: str) -> None:
    if drive_sync_dir is None:
        return
    src_dir = drive_sync_dir / run_tag
    dst_dir = work_root / run_tag
    if (dst_dir / "last.pt").exists():
        return
    if not (src_dir / "last.pt").exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file() and not item.name.endswith(".tmp"):
            atomic_copy_file(item, dst_dir / item.name)
    print(f"[drive-sync] Restored checkpoint folder {run_tag} from {src_dir}", flush=True)


def sync_to_drive(work_root: Path, drive_sync_dir: Path | None, run_tag: str, ratio: str) -> None:
    if drive_sync_dir is None:
        return
    drive_sync_dir.mkdir(parents=True, exist_ok=True)
    src_dir = work_root / run_tag
    dst_dir = drive_sync_dir / run_tag
    if src_dir.exists():
        dst_dir.mkdir(parents=True, exist_ok=True)
        for item in src_dir.iterdir():
            if item.is_file() and not item.name.endswith(".tmp"):
                atomic_copy_file(item, dst_dir / item.name)
    for name in ("STATUS.json", f"STATUS_{run_tag}.json", f"split_audit_{ratio}.json"):
        src_f = work_root / name
        if src_f.exists():
            atomic_copy_file(src_f, drive_sync_dir / name)

    local_sum_p = work_root / "summary_val.json"
    if local_sum_p.exists():
        local_sum = json.loads(local_sum_p.read_text(encoding="utf-8"))
        drv_sum_p = drive_sync_dir / "summary_val.json"
        merged = json.loads(drv_sum_p.read_text(encoding="utf-8")) if drv_sum_p.exists() else {}
        merged.update(local_sum)
        save_json(drive_sync_dir, "summary_val.json", merged)


def emit(work_root: Path, run_tag: str | None, stage: str, **kw) -> None:
    d = dict(stage=stage, timestamp=time.time(), run_tag=run_tag, **kw)
    save_json(work_root, "STATUS.json", d)
    if run_tag:
        save_json(work_root, f"STATUS_{run_tag}.json", d)
        save_json(work_root, f"{run_tag}/STATUS.json", d)
    print(json.dumps(d, ensure_ascii=False), flush=True)


def resolve_split_file(project_root: Path, ratio: str, splits_dir: str | None = None) -> Path:
    candidates = []
    if splits_dir:
        candidates.append(Path(splits_dir).resolve() / f"split_{ratio}.npz")
    candidates.extend(
        [
            project_root / "splits" / f"split_{ratio}.npz",
            project_root / f"split_{ratio}.npz",
        ]
    )
    if ratio == "1pct":
        candidates.append(project_root / "radar17_direct_1pct_s2_s3_20261128" / "split_1pct.npz")
    elif ratio == "5pct":
        candidates.append(project_root / "radar17_direct_restart_20261123" / "split.npz")
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing split file for {ratio}. Checked: {[str(c) for c in candidates]}")


def resolve_w0_file(project_root: Path, ratio: str, weights_dir: str | None = None) -> Path:
    candidates = []
    if weights_dir:
        wdir = Path(weights_dir).resolve()
        candidates.append(wdir / f"initialization_w0_{ratio}.pt")
        if ratio == "1pct":
            candidates.append(wdir / "initialization_w0.pt")
    candidates.extend(
        [
            project_root / "weights" / f"initialization_w0_{ratio}.pt",
            project_root / f"initialization_w0_{ratio}.pt",
        ]
    )
    if ratio == "1pct":
        candidates.extend(
            [
                project_root / "weights" / "initialization_w0.pt",
                project_root / "w0_sup_warmup" / "initialization_w0.pt",
                project_root / "initialization_w0.pt",
            ]
        )
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing w0 checkpoint for {ratio}. Checked: {[str(c) for c in candidates]}")


def load_base_tensors(data_path: Path) -> dict:
    manifest_path = data_path / "manifest.json"
    assert sha(manifest_path) == MANIFEST_SHA, f"manifest SHA mismatch at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    cfg = manifest["config"]
    assert cfg["channel"]["paths"] == 1 and cfg["channel"]["delay_samples"] == 0

    hashes = {"manifest.json": MANIFEST_SHA}
    for split in ("train", "val"):
        for name in (f"Signal_{split}.mat", f"Metadata_{split}.npz"):
            fpath = data_path / name
            h = sha(fpath)
            assert h == manifest["files"][name]["sha256"], f"SHA mismatch for {fpath}"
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

    id_to_row = {int(v): i for i, v in enumerate(train_ids)}
    x_train = read_mat_signals(data_path, "train", len(train_ids)).cuda()
    x_val = read_mat_signals(data_path, "val", len(val_ids)).cuda()
    return dict(
        names=cfg["classes"],
        levels=cfg["snrs_db"],
        n=len(train_ids),
        nv=len(val_ids),
        hashes=hashes,
        id_to_row=id_to_row,
        train_labels=train_labels,
        val_ids=val_ids,
        truth=val_truth,
        snr=val_snr,
        x_train=x_train,
        x_val=x_val,
    )


def build_ratio_data(base: dict, project_root: Path, ratio: str, splits_dir: str | None = None):
    rspec = UNIFIED_RATIO_SPECS[ratio]
    split_path = resolve_split_file(project_root, ratio, splits_dir)
    sp_sha = sha(split_path)
    assert sp_sha == SPLIT_SHAS[ratio], f"Split SHA mismatch for {ratio}: {sp_sha}"

    with np.load(split_path, allow_pickle=False) as f:
        lids, uids = f["labeled_id"].copy(), f["unlabeled_id"].copy()
    id_to_row = base["id_to_row"]
    lrows = np.array([id_to_row[int(v)] for v in lids], dtype=np.int64)
    urows = np.array([id_to_row[int(v)] for v in uids], dtype=np.int64)
    yl = base["train_labels"][lrows].copy()

    assert len(lrows) == rspec["labeled_n"] and len(urows) == rspec["unlabeled_n"]
    assert np.unique(lrows).size == rspec["labeled_n"] and np.unique(urows).size == rspec["unlabeled_n"]
    assert not np.intersect1d(lrows, urows).size
    assert np.array_equal(np.bincount(yl, minlength=C), np.full(C, rspec["per_class"]))

    hashes = dict(base["hashes"])
    hashes[f"split_{ratio}.npz"] = sp_sha
    return SimpleNamespace(
        names=base["names"],
        levels=base["levels"],
        n=base["n"],
        nv=base["nv"],
        lrows=lrows,
        urows=urows,
        y=torch.as_tensor(yl, device="cuda"),
        val_ids=base["val_ids"],
        truth=base["truth"],
        snr=base["snr"],
        x=base["x_train"],
        val=base["x_val"],
        hashes=hashes,
    )


def forward_vanilla(net: nn.Module, iq: torch.Tensor) -> dict:
    """Pure native single-head ThreeHeadModel forward pass (0 extra inference parameters)."""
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
        logits = net.heads["fusion"](net.fusion_projector(h80))
        return dict(fusion=logits, h80=h80)


def forward_unified_student(
    net: nn.Module,
    iq: torch.Tensor,
    use_proj: bool = True,
    token_drop_p: float = 0.0,
    max_delta_ratio: float = 0.25,
    gen: torch.Generator | None = None,
) -> dict:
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
        iq_all = net.heads["iq"](a.mean(dim=1))
        tfi_all = net.heads["tfi"](b.mean(dim=1))
        if use_proj:
            if net.training and float(token_drop_p) > 0.0:
                keep = 1.0 - float(token_drop_p)
                rnd = torch.rand((fused.size(0), fused.size(1), 1), device=fused.device, generator=gen)
                mask = (rnd < keep).float() / keep
                h80_rel = (fused * mask).mean(dim=1)
            else:
                h80_rel = h80
            z_m, delta_z = apply_bounded_residual(h80_rel, net.metric_proj, max_delta_ratio=max_delta_ratio)
        else:
            delta_z = torch.zeros_like(h80)
            z_m = h80
        return dict(fusion=logits, h80=h80, z_m=z_m, delta_z=delta_z, iq_all=iq_all, tfi_all=tfi_all)


def forward_unified_teacher(
    net: nn.Module,
    iq: torch.Tensor,
    use_proj: bool = True,
    max_delta_ratio: float = 0.25,
) -> dict:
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
        logits = net.heads["fusion"](net.fusion_projector(h80))
        if use_proj:
            z_m, delta_z = apply_bounded_residual(h80, net.metric_proj, max_delta_ratio=max_delta_ratio)
        else:
            delta_z = torch.zeros_like(h80)
            z_m = h80
        return dict(fusion=logits, h80=h80, z_m=z_m, delta_z=delta_z)


@torch.no_grad()
def update_ema(model: nn.Module, teacher: nn.Module, step: int, ema_decay: float) -> float:
    alpha = min(float(ema_decay), 1.0 - 1.0 / float(step + 1))
    for online, moving in zip(model.parameters(), teacher.parameters()):
        moving.lerp_(online, 1.0 - alpha)
    return alpha


def _init_base_mean_teacher(weights: dict, cfg: dict):
    seed_all(BASE_SEED)
    model = ThreeHeadModel(BASE_SEED)
    model.heads["fusion"] = FusionLogits(model.heads["fusion"])
    model.cuda()
    teacher = deepcopy(model).requires_grad_(False)
    opt = torch.optim.SGD(
        model.parameters(),
        lr=cfg["initial_lr"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
        nesterov=True,
    )
    scaler = make_grad_scaler(init_scale=128.0)
    aug = torch.Generator(device="cuda").manual_seed(BASE_SEED + 62000)
    noise = torch.Generator(device="cuda").manual_seed(BASE_SEED + 1000)

    prefix = "heads.fusion."
    state = {key: value for key, value in weights.items() if not key.startswith(prefix)}
    for head in ("classifier", "consistency"):
        for name in ("weight", "bias"):
            state[f"{prefix}{head}.{name}"] = weights[prefix + name]
    model.load_state_dict(state)
    teacher.load_state_dict(state)
    return model, teacher, opt, scaler, aug, noise


def build_unified_ssl(arm: str, weights: dict, adapter, cfg: dict = UNIFIED_CONFIG):
    spec = UNIFIED_ARM_SPECS[arm]
    use_proj = bool(spec["use_proj"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    model, teacher, opt_base, scaler, aug, noise = _init_base_mean_teacher(weights, cfg)

    if use_proj:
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
            momentum=cfg["momentum"],
            weight_decay=cfg["weight_decay"],
            nesterov=True,
        )
    else:
        opt = opt_base

    bank = UnifiedHMIOTBank(
        n_l=len(adapter.lrows),
        dim=FUSED_DIM,
        num_classes=C,
        momentum=cfg["bank_momentum"],
        u_queue_size=cfg["u_queue_size"],
        device="cuda",
    )
    return model, teacher, opt, scaler, aug, noise, bank


def init_bank(arm: str, bank: UnifiedHMIOTBank, teacher: nn.Module, adapter, cfg: dict = UNIFIED_CONFIG) -> None:
    spec = UNIFIED_ARM_SPECS[arm]
    use_proj = bool(spec["use_proj"])
    fn = lambda net, x: forward_unified_teacher(
        net, x, use_proj=use_proj, max_delta_ratio=cfg["max_proj_delta_ratio"]
    )
    bank.init_from_labeled_probed(
        teacher,
        adapter,
        fn,
        augment_radar,
        feat_key=spec["feat_key"],
        base_seed=BASE_SEED,
        probe_std=cfg["probe_noise_std"],
    )


@torch.inference_mode()
def evaluate_with_canaries(net: nn.Module, d, is_vanilla: bool = False, cfg: dict = UNIFIED_CONFIG):
    was_training = net.training
    net.eval()
    probs = []
    for start in range(0, len(d.val), EVAL_BATCH):
        xb = d.val[start : start + EVAL_BATCH]
        if is_vanilla:
            logits = forward_vanilla(net, xb)["fusion"]
        else:
            logits = forward_unified_teacher(
                net, xb, use_proj=hasattr(net, "metric_proj"), max_delta_ratio=cfg["max_proj_delta_ratio"]
            )["fusion"][:, :C]
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
    if was_training:
        net.train()
    q = np.concatenate(probs, axis=0)
    pred = q.argmax(axis=1).astype(np.int64)
    m = rich_metrics(d, q)
    return m, dict(probability=q.astype(np.float32), predicted=pred)


def step_unified(
    arm: str,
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
    done: int,
    bank: UnifiedHMIOTBank,
    cfg: dict = UNIFIED_CONFIG,
    smoke: bool = False,
) -> dict:
    spec = UNIFIED_ARM_SPECS[arm]
    use_proj = bool(spec["use_proj"])
    use_consensus = bool(spec["use_consensus"])
    use_unlabeled_aux = bool(spec["use_unlabeled_aux"])
    use_ega = bool(spec["use_ega"])
    feat_key = spec["feat_key"]

    opt.zero_grad(set_to_none=True)
    x_l, y_l, lidx = adapter.labeled_batch(l_ids)
    x_u = adapter.unlabeled_batch(u_ids)
    n_l, n_u = len(y_l), len(x_u)

    # Strictly fixed non-adaptive radar waveform augmentation
    s_l = augment_radar(x_l, aug, cfg["labeled_noise_min"], cfg["labeled_noise_max"], cfg["labeled_max_shift"])
    t_view = augment_radar(
        torch.cat((x_l, x_u), dim=0), aug, cfg["weak_noise_min"], cfg["weak_noise_max"], cfg["weak_max_shift"]
    )
    strong_u = augment_radar(
        x_u, noise, cfg["strong_noise_min"], cfg["strong_noise_max"], cfg["strong_max_shift"]
    )

    bn_t_prev = [
        (m_t.running_mean.detach().clone(), m_t.running_var.detach().clone())
        for m_t in teacher.modules()
        if isinstance(m_t, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]

    with torch.no_grad():
        out_t = forward_unified_teacher(
            teacher, t_view, use_proj=use_proj, max_delta_ratio=cfg["max_proj_delta_ratio"]
        )
        p_t_all = out_t["fusion"][:, :C].float().softmax(dim=1)
        z_t_all = F.normalize(out_t[feat_key].float(), dim=1)
        p_u_raw = p_t_all[n_l:]
        anc_z = bank.z.detach().clone()

        x_l_probe = augment_radar(x_l, noise, cfg["probe_noise_std"], cfg["probe_noise_std"], max_shift=0)
        p_l_probe = (
            forward_unified_teacher(
                teacher, x_l_probe, use_proj=use_proj, max_delta_ratio=cfg["max_proj_delta_ratio"]
            )["fusion"][:, :C]
            .float()
            .softmax(dim=1)
        )
        u_l_probe = norm_entropy(p_l_probe, C)

        (
            Q_u,
            q_star,
            q_cls_u,
            p_u_aligned,
            pi,
            agree_u,
            w_u,
            c_cond,
            u_anc,
            ot_stats,
        ) = bank.solve_hmi_ot(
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

        w_sup = within_class_conditional_probe_weights(bank, u_anc, lidx, beta=cfg["sup_probe_beta"])

        if use_consensus:
            b_c = float(cfg["cons_ot_beta"])
            q_cons_u = (1.0 - b_c) * p_u_aligned + b_c * q_star
            q_cons_u = q_cons_u / q_cons_u.sum(dim=1, keepdim=True).clamp_min(1e-12)
            q_cons_all = torch.cat((p_t_all[:n_l], q_cons_u), dim=0)
            q_pl_target = q_cls_u
            w_pl_vec = w_u
        else:
            q_cons_all = p_t_all
            q_pl_target = q_star
            w_pl_vec = pi

        w_l_rel = torch.exp(-float(cfg["ot_alpha"]) * u_anc[lidx])

        bank.update_labeled(lidx, z_t_all[:n_l], u_l_probe)
        bank.enqueue_unlabeled(z_t_all[n_l:], p_u_raw)

    drop_p = float(cfg["token_drop_p"]) if use_ega else 0.0
    out_s = forward_unified_student(
        model,
        torch.cat((s_l, strong_u), dim=0),
        use_proj=use_proj,
        token_drop_p=drop_p,
        max_delta_ratio=cfg["max_proj_delta_ratio"],
        gen=noise,
    )
    logits, other = out_s["fusion"].split(C, dim=1)
    ls = float(cfg["label_smoothing"])
    sup_scale = float(cfg["ref_labeled_num"]) / (float(n_l) * float(cfg["ref_batch_denom"]))

    ce_sup_main = F.cross_entropy(logits[:n_l].float(), y_l, reduction="none", label_smoothing=ls)
    sup_main = sup_scale * (ce_sup_main * w_sup.detach()).sum()

    ce_sup_iq = F.cross_entropy(out_s["iq_all"][:n_l].float(), y_l, reduction="none", label_smoothing=ls)
    ce_sup_tfi = F.cross_entropy(out_s["tfi_all"][:n_l].float(), y_l, reduction="none", label_smoothing=ls)
    sup_aux = sup_scale * float(cfg["aux_branch_sup_weight"]) * ((ce_sup_iq + ce_sup_tfi) * w_sup.detach()).sum()

    cons = float(cons_w) * (other.float().softmax(dim=1) - q_cons_all.detach()).square().mean()

    ce_u = -(q_pl_target.detach() * F.log_softmax(logits[n_l:].float(), dim=1)).sum(dim=1)
    pl_main = float(cfg["pl_weight"]) * ramp * ((ce_u * w_pl_vec.detach()).sum() / float(cfg["ref_batch_denom"]))
    if use_unlabeled_aux:
        ce_iq_u = -(q_pl_target.detach() * F.log_softmax(out_s["iq_all"][n_l:].float(), dim=1)).sum(dim=1)
        ce_tfi_u = -(q_pl_target.detach() * F.log_softmax(out_s["tfi_all"][n_l:].float(), dim=1)).sum(dim=1)
        pl_aux = (
            float(cfg["aux_unlabeled_weight"])
            * ramp
            * (((ce_iq_u + ce_tfi_u) * w_pl_vec.detach()).sum() / float(cfg["ref_batch_denom"]))
        )
    else:
        pl_aux = logits.sum() * 0.0
    pl = pl_main + pl_aux

    if use_ega:
        raw_ega, raw_ega_l, raw_ega_u = soft_core_ega_kl_loss(
            out_s["z_m"],
            anc_z,
            y_l,
            bank.y,
            c_cond,
            Q_u,
            q_star,
            w_l_rel,
            w_u,
            core_blend=cfg["core_blend"],
            num_classes=C,
            temp=cfg["ega_temp"],
        )
        ega = float(cfg["ega_weight"]) * ramp * raw_ega
        ega_l_val = float(raw_ega_l.item())
        ega_u_val = float(raw_ega_u.item())
    else:
        ega = logits.sum() * 0.0
        ega_l_val = 0.0
        ega_u_val = 0.0

    loss = sup_main + sup_aux + cons + pl + ega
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
        update_ema(model, teacher, done + 1, cfg["ema"])
        bn_alpha = 1.0 - min(float(cfg["ema"]), 1.0 - 1.0 / float(done + 2))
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
        pl=float(pl_main.item()),
        aux_u=float(pl_aux.item()),
        ega=float(ega.item()),
        ega_l_raw=ega_l_val,
        ega_u_raw=ega_u_val,
        total=float(loss.item()),
        skipped=skipped,
        w_sup_mean=float(w_sup.mean().item()),
        pi_mean=float(pi.mean().item()),
        agree_mean=float(agree_u.mean().item()),
        w_u_mean=float(w_u.mean().item()),
        w_pl_mean=float(w_pl_vec.mean().item()),
        proj_delta_ratio=proj_delta_ratio,
        h_z_cos=h_z_cos,
        **ot_stats,
    )


def run_preflight(
    work_root: Path,
    run_tag: str,
    ratio: str,
    arm: str,
    weights: dict,
    w0_sha: str,
    adapter: GpuStrictBatchAdapter,
    d,
    l_batches: np.ndarray,
    u_batches: np.ndarray,
    drive_sync_dir: Path | None = None,
    cfg: dict = UNIFIED_CONFIG,
) -> dict:
    emit(work_root, run_tag, "preflight_start", ratio=ratio, arm=arm)
    use_proj = bool(UNIFIED_ARM_SPECS[arm]["use_proj"])
    torch.cuda.reset_peak_memory_stats()
    ut = run_unit_tests("cuda")
    model, teacher, opt, scaler, aug, noise, bank = build_unified_ssl(arm, weights, adapter, cfg)

    vanilla = ThreeHeadModel(BASE_SEED).cuda()
    vanilla.load_state_dict(strip_to_vanilla_decoupled(teacher.state_dict()), strict=True)
    teacher.eval()
    vanilla.eval()
    with torch.inference_mode():
        a = forward_unified_teacher(teacher, d.val[:64], use_proj=use_proj, max_delta_ratio=cfg["max_proj_delta_ratio"])[
            "fusion"
        ][:, :C]
        b = forward_vanilla(vanilla, d.val[:64])["fusion"]
        strip_diff = float((a - b).abs().max().item())
    assert strip_diff == 0.0, f"Strip diff nonzero: {strip_diff}"
    del vanilla

    init_m, _ = evaluate_with_canaries(teacher, d, is_vanilla=False, cfg=cfg)
    init_bank(arm, bank, teacher, adapter, cfg)

    model.train()
    teacher.train()
    w0_cls = model.heads["fusion"].classifier.weight.detach().clone()
    t0_proj = teacher.metric_proj[-1].weight.detach().clone() if use_proj else None
    rows = [
        step_unified(
            arm, model, teacher, opt, scaler, aug, noise, adapter,
            l_batches[i], u_batches[i], 50.0, 0.5, i, bank, cfg=cfg, smoke=(i == 0),
        )
        for i in range(3)
    ]
    assert not any(r["skipped"] for r in rows)
    assert all(p.grad is None for p in teacher.parameters())
    assert float((model.heads["fusion"].classifier.weight - w0_cls).abs().max().item()) > 0
    if use_proj:
        assert float((teacher.metric_proj[-1].weight - t0_proj).abs().max().item()) > 0

    tmp = work_root / run_tag / "preflight_roundtrip.pt"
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
    r1 = step_unified(arm, model, teacher, opt, scaler, aug, noise, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, bank, cfg=cfg)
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
    r2 = step_unified(arm, model, teacher, opt, scaler, aug, noise, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, bank, cfg=cfg)
    resume_diff = max(float((v - expected[k]).abs().max().item()) for k, v in model.state_dict().items())
    assert resume_diff < 1e-4 and abs(r1["total"] - r2["total"]) < 1e-4, f"Resume diff: {resume_diff}"
    tmp.unlink()

    train_proj_params = int(sum(p.numel() for p in model.metric_proj.parameters())) if use_proj else 0
    rep = dict(
        status="PASS",
        run_tag=run_tag,
        ratio=ratio,
        arm=arm,
        spec=UNIFIED_ARM_SPECS[arm],
        ratio_spec=UNIFIED_RATIO_SPECS[ratio],
        w0_sha256=w0_sha,
        runner_sha=sha(Path(__file__)),
        core_sha=sha(Path(__file__).with_name("unified_core.py")),
        config_sha=sha(Path(__file__).with_name("unified_config.py")),
        unit_test=ut,
        initial_val_accuracy=init_m["accuracy"],
        train_only_metric_proj_params=train_proj_params,
        adaptive_noise_used=False,
        extra_infer_params=0,
        infer_strip_diff=strip_diff,
        resume_max_diff=resume_diff,
        step0=rows[0],
        step2=rows[2],
        peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
    )
    save_json(work_root, f"{run_tag}/preflight.json", rep)
    emit(work_root, run_tag, "preflight_pass", ratio=ratio, arm=arm, init_val_acc=round(init_m["accuracy"] * 100, 2), peak_vram_mb=rep["peak_vram_mb"])
    sync_to_drive(work_root, drive_sync_dir, run_tag, ratio)
    return rep


@torch.inference_mode()
def replay_audit(work_root: Path, run_tag: str, ratio: str, arm: str, w0_sha: str, d, target_epoch: int, drive_sync_dir: Path | None = None) -> dict:
    arm_dir = work_root / run_tag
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
        run_tag=run_tag,
        ratio=ratio,
        arm=arm,
        epoch=target_epoch,
        w0_sha256=w0_sha,
        adaptive_noise_used=False,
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
        skipped_total=int(sum(r["skipped"] for r in ck["history"][:target_epoch])),
    )
    save_json(work_root, f"{run_tag}/audit.json", aud)
    sync_to_drive(work_root, drive_sync_dir, run_tag, ratio)
    return aud


def update_val_summary(work_root: Path, run_tag: str, ratio: str, arm: str, target_ep: int, res_row: dict) -> None:
    sum_p = work_root / "summary_val.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}
    ema_m = res_row["ema"]
    stu_m = res_row["student"]
    summary[run_tag] = dict(
        ratio=ratio,
        arm=arm,
        epoch=target_ep,
        val_ema_acc=round(ema_m["accuracy"] * 100, 2),
        val_student_acc=round(stu_m["accuracy"] * 100, 2),
        high=round(ema_m["high_accuracy"] * 100, 2),
        mid=round(ema_m["mid_accuracy"] * 100, 2),
        low=round(ema_m["low_accuracy"] * 100, 2),
        vlow=round(ema_m["very_low_accuracy"] * 100, 2),
        fsk2_hi=round(ema_m["fsk2_hi"] * 100, 1),
        fsk4_hi=round(ema_m["fsk4_hi"] * 100, 1),
        sfm_hi=round(ema_m["sfm_hi"] * 100, 1),
        ece=round(ema_m["ece"], 4),
        nll=round(ema_m["nll"], 4),
        adaptive_noise_used=False,
        extra_infer_params=0,
    )
    save_json(work_root, "summary_val.json", summary)


def run_train(
    work_root: Path,
    run_tag: str,
    ratio: str,
    arm: str,
    weights: dict,
    w0_sha: str,
    adapter: GpuStrictBatchAdapter,
    d,
    l_batches: np.ndarray,
    u_batches: np.ndarray,
    per: int,
    passes: int,
    target_ep: int,
    binding: str,
    drive_sync_dir: Path | None = None,
    cfg: dict = UNIFIED_CONFIG,
) -> dict:
    use_proj = bool(UNIFIED_ARM_SPECS[arm]["use_proj"])
    arm_dir = work_root / run_tag
    arm_dir.mkdir(parents=True, exist_ok=True)
    sync_from_drive(work_root, drive_sync_dir, run_tag)

    last_pt = arm_dir / "last.pt"
    model, teacher, opt, scaler, aug, noise, bank = build_unified_ssl(arm, weights, adapter, cfg)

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
            emit(work_root, run_tag, "arm_cached_at_target", ratio=ratio, arm=arm, epoch=len(history))
            t = history[target_ep - 1]
            ema_npz = arm_dir / f"epoch{target_ep}_ema.npz"
            stu_npz = arm_dir / f"epoch{target_ep}_student.npz"
            if not (ema_npz.exists() and stu_npz.exists()):
                _, stu_p = evaluate_with_canaries(model, d, is_vanilla=False, cfg=cfg)
                _, ema_p = evaluate_with_canaries(teacher, d, is_vanilla=False, cfg=cfg)
                np.savez_compressed(stu_npz, **stu_p)
                np.savez_compressed(ema_npz, **ema_p)
            update_val_summary(work_root, run_tag, ratio, arm, target_ep, t)
            sync_to_drive(work_root, drive_sync_dir, run_tag, ratio)
            return t
        emit(work_root, run_tag, "arm_resumed", ratio=ratio, arm=arm, from_epoch=len(history), target_epoch=target_ep)
    else:
        init_bank(arm, bank, teacher, adapter, cfg)
        history, done = [], 0

    total_steps = passes * per
    for epoch in range(len(history), target_ep):
        t0 = time.monotonic()
        model.train()
        teacher.train()
        ramp = math.exp(-5.0 * (1.0 - min(epoch / float(cfg["ramp_epochs"]), 1.0)) ** 2)
        cons_w = float(cfg["cons_weight"]) * ramp
        rows = []
        for step in range(epoch * per, (epoch + 1) * per):
            lr = float(cfg["initial_lr"]) * (
                float(cfg["min_lr_ratio"])
                + (1.0 - float(cfg["min_lr_ratio"])) * 0.5 * (1.0 + math.cos(math.pi * step / float(total_steps)))
            )
            opt.param_groups[0]["lr"] = lr
            if use_proj:
                opt.param_groups[1]["lr"] = lr * float(cfg["proj_lr_scale"])
            r = step_unified(
                arm, model, teacher, opt, scaler, aug, noise, adapter,
                l_batches[step], u_batches[step], cons_w, ramp, done, bank, cfg=cfg,
            )
            rows.append(r)
            done += int(not r["skipped"])
            if (step + 1) % 382 == 0:
                emit(
                    work_root,
                    run_tag,
                    "training",
                    ratio=ratio,
                    arm=arm,
                    epoch=epoch + 1,
                    target_epoch=target_ep,
                    step=step + 1,
                    elapsed_s=round(time.monotonic() - t0, 1),
                    w_pl=round(float(np.mean([x["w_pl_mean"] for x in rows[-382:]])), 4),
                    ega_l=round(float(np.mean([x["ega_l_raw"] for x in rows[-382:]])), 4),
                    ega_u=round(float(np.mean([x["ega_u_raw"] for x in rows[-382:]])), 4),
                    proj_dr=round(float(np.mean([x["proj_delta_ratio"] for x in rows[-382:]])), 4),
                    loss=round(float(np.mean([x["total"] for x in rows[-382:]])), 4),
                )

        stu_m, stu_p = evaluate_with_canaries(model, d, is_vanilla=False, cfg=cfg)
        ema_m, ema_p = evaluate_with_canaries(teacher, d, is_vanilla=False, cfg=cfg)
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
        save_json(work_root, f"{run_tag}/history.json", history)
        update_val_summary(work_root, run_tag, ratio, arm, epoch + 1, rec)
        emit(
            work_root,
            run_tag,
            "epoch_complete",
            ratio=ratio,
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
        sync_to_drive(work_root, drive_sync_dir, run_tag, ratio)

    t = history[target_ep - 1]
    save_json(
        work_root,
        f"{run_tag}/result_epoch{target_ep}.json",
        dict(
            run_tag=run_tag,
            ratio=ratio,
            arm=arm,
            spec=UNIFIED_ARM_SPECS[arm],
            ratio_spec=UNIFIED_RATIO_SPECS[ratio],
            binding=binding,
            w0_sha256=w0_sha,
            adaptive_noise_used=False,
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
    update_val_summary(work_root, run_tag, ratio, arm, target_ep, t)
    sync_to_drive(work_root, drive_sync_dir, run_tag, ratio)
    return t


def parse_runs(runs_str: str) -> list[tuple[str, str]]:
    tokens = list(DEFAULT_RUNS) if runs_str.strip().lower() == "all" else [t.strip() for t in runs_str.split(",") if t.strip()]
    parsed = []
    for tok in tokens:
        if ":" not in tok:
            raise ValueError(f"Expected <ratio>:<arm>, got {tok!r}")
        ratio, arm = [p.strip() for p in tok.split(":", 1)]
        if ratio not in UNIFIED_RATIO_SPECS:
            raise ValueError(f"Unsupported ratio {ratio!r}")
        if arm not in UNIFIED_ARM_SPECS:
            raise ValueError(f"Unsupported arm {arm!r}")
        parsed.append((ratio, arm))
    return parsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preflight", "train", "audit"], default="preflight")
    ap.add_argument("--runs", type=str, default="1pct:m2_hmi_only,1pct:m3_full")
    ap.add_argument("--passes", type=int, default=40)
    ap.add_argument("--stop-epoch", type=int, default=40)
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--splits-dir", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    args = ap.parse_args()

    runs = parse_runs(args.runs)
    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "work_results" / "unified_40ep")
    work_root.mkdir(parents=True, exist_ok=True)
    drive_sync_dir = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    setup_cuda()
    torch.use_deterministic_algorithms(False)

    data_path = resolve_data_dir(project_root, args.data_dir)
    emit(work_root, None, "loading_tensors", mode=args.mode, runs=[f"{r}:{a}" for r, a in runs])
    base = load_base_tensors(data_path)

    target_ep = min(int(args.stop_epoch), int(args.passes))
    for ratio, arm in runs:
        run_tag = f"{ratio}_{arm}"
        rspec = UNIFIED_RATIO_SPECS[ratio]
        w0_ckpt = resolve_w0_file(project_root, ratio, args.weights_dir)
        w0_sha = sha(w0_ckpt)
        assert w0_sha == W0_SHAS[ratio], f"W0 SHA mismatch for {ratio}: {w0_sha}"
        weights = torch.load(w0_ckpt, map_location="cpu", weights_only=False)["model"]

        d = build_ratio_data(base, project_root, ratio, args.splits_dir)
        adapter = GpuStrictBatchAdapter(d)
        l_batches, u_batches, per = make_batches_fixed_steps(
            d.lrows,
            d.urows,
            args.passes,
            UNIFIED_CONFIG["seed"],
            rspec["labeled_per_batch"],
            rspec["unlabeled_per_batch"],
            steps_per_epoch=UNIFIED_CONFIG["steps_per_epoch"],
        )
        assert per == UNIFIED_CONFIG["steps_per_epoch"]

        save_json(
            work_root,
            f"split_audit_{ratio}.json",
            dict(
                ratio=ratio,
                labeled_n=len(d.lrows),
                unlabeled_n=len(d.urows),
                per_class=rspec["per_class"],
                val_n=d.nv,
                split_sha256=SPLIT_SHAS[ratio],
                w0_sha256=w0_sha,
                adaptive_noise_used=False,
                u_labels_read=False,
                snr_used_in_fit=False,
                test_opened=False,
            ),
        )

        if args.mode == "preflight":
            run_preflight(work_root, run_tag, ratio, arm, weights, w0_sha, adapter, d, l_batches, u_batches, drive_sync_dir)
        elif args.mode == "audit":
            sync_from_drive(work_root, drive_sync_dir, run_tag)
            replay_audit(work_root, run_tag, ratio, arm, w0_sha, d, target_ep, drive_sync_dir)
        else:
            sync_from_drive(work_root, drive_sync_dir, run_tag)
            proto = dict(
                run_tag=run_tag,
                ratio=ratio,
                arm=arm,
                spec=UNIFIED_ARM_SPECS[arm],
                ratio_spec=rspec,
                config={**UNIFIED_CONFIG, "passes": args.passes},
                w0_sha256=w0_sha,
                split_sha=SPLIT_SHAS[ratio],
                data_sha=d.hashes,
                runner_sha=sha(Path(__file__)),
                core_sha=sha(Path(__file__).with_name("unified_core.py")),
                config_sha=sha(Path(__file__).with_name("unified_config.py")),
            )
            binding = hashlib.sha256(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()
            pf_path = work_root / run_tag / "preflight.json"
            pf = json.loads(pf_path.read_text(encoding="utf-8")) if pf_path.exists() else {}
            if (
                pf.get("runner_sha") != proto["runner_sha"]
                or pf.get("core_sha") != proto["core_sha"]
                or pf.get("config_sha") != proto["config_sha"]
            ):
                run_preflight(work_root, run_tag, ratio, arm, weights, w0_sha, adapter, d, l_batches, u_batches, drive_sync_dir)
            save_json(work_root, f"{run_tag}/protocol.json", dict(binding=binding, **proto))

            run_train(
                work_root, run_tag, ratio, arm, weights, w0_sha, adapter, d,
                l_batches, u_batches, per, args.passes, target_ep, binding, drive_sync_dir,
            )
            replay_audit(work_root, run_tag, ratio, arm, w0_sha, d, target_ep, drive_sync_dir)

        del adapter, d
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
