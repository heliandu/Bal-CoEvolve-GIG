"""Data loading, 1% split strict isolation, multi-SNR radar waveform augmentation, and RNG helpers."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat
import torch

from .config import NUM_CLASSES

MANIFEST_SHA = "f80909a37c882d0af8ee6f9382a5f915a069aa450646827910ddcc44dc5f6bab"
SPLIT_1PCT_SHA = "aed6174cb73af8e89e743fb0b9f273900c743246fdbcdb9cca94ae7b94a96f26"
EVAL_BATCH = 192


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_pt(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    torch.save(value, tmp)
    os.replace(tmp, path)


def rng_state() -> dict:
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all(),
    )


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def setup_cuda() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        driver = "unknown"
    return dict(
        python=sys.version,
        executable=sys.executable,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name(),
        driver=driver,
    )


def augment_radar(
    iq: torch.Tensor,
    gen: torch.Generator,
    std_min: float = 0.05,
    std_max: float = 0.15,
    max_shift: int = 0,
) -> torch.Tensor:
    """Phase rotation + optional circular sample shift + relative AWGN + per-pulse RMS normalization."""
    n, _, length = iq.shape
    out = iq
    if max_shift > 0:
        shifts = torch.randint(-max_shift, max_shift + 1, (n,), device=iq.device, generator=gen)
        idx = (torch.arange(length, device=iq.device).unsqueeze(0) - shifts.unsqueeze(1)) % length
        out = out.gather(2, idx.unsqueeze(1).expand(n, 2, length))
    phase = 2.0 * math.pi * torch.rand((n, 1), device=iq.device, generator=gen)
    i, q = out.unbind(dim=1)
    rot = torch.stack((i * phase.cos() - q * phase.sin(), i * phase.sin() + q * phase.cos()), dim=1)
    rms = out.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    rel_std = std_min + (std_max - std_min) * torch.rand((n, 1, 1), device=iq.device, generator=gen)
    eps = torch.randn(iq.shape, device=iq.device, generator=gen)
    view = rot + eps * rms * rel_std
    view = view / view.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    return view - view.mean(dim=2, keepdim=True)


def augment_radar_trust_snr(
    iq: torch.Tensor,
    gen: torch.Generator,
    w_trust: torch.Tensor,
    std_min: float = 0.40,
    std_max: float = 0.55,
    extra_span: float = 1.25,
    u_power: float = 1.35,
) -> torch.Tensor:
    """Trust-modulated wide-SNR AWGN view mapping high-trust unlabeled pulses across wide noise levels."""
    n = len(iq)
    phase = 2.0 * math.pi * torch.rand((n, 1), device=iq.device, generator=gen)
    i, q = iq.unbind(dim=1)
    rot = torch.stack((i * phase.cos() - q * phase.sin(), i * phase.sin() + q * phase.cos()), dim=1)
    rms = iq.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    u = torch.rand((n, 1, 1), device=iq.device, generator=gen).pow(float(u_power))
    ws2 = w_trust.detach().float().clamp(0.0, 1.0).square().view(n, 1, 1)
    span = (float(std_max) - float(std_min)) + float(extra_span) * ws2
    rel_std = float(std_min) + u * span
    eps = torch.randn(iq.shape, device=iq.device, generator=gen)
    view = rot + eps * rms * rel_std
    view = view / view.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    return view - view.mean(dim=2, keepdim=True)


def read_mat_signals(data_path: Path, split: str, n: int) -> torch.Tensor:
    signal = loadmat(data_path / f"Signal_{split}.mat")["Signal"]
    assert signal.shape == (n, 1024) and signal.dtype == np.complex64 and np.isfinite(signal).all()
    x = np.stack((signal.real, signal.imag), axis=1)
    del signal
    for batch in torch.from_numpy(x).split(2048):
        batch.div_(batch.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt())
        batch.sub_(batch.mean(dim=2, keepdim=True))
    return torch.from_numpy(x)


def resolve_data_dir(project_root: Path, data_override: str | None = None) -> Path:
    if data_override:
        return Path(data_override).resolve()
    for rel in ("datasets/radar17_direct_m16_p4_v1", "radar17_direct_m16_p4_v1"):
        cand = project_root / rel
        if cand.exists():
            return cand
    return project_root / "datasets/radar17_direct_m16_p4_v1"


def resolve_split_1pct(project_root: Path, split_override: str | None = None) -> Path:
    if split_override:
        return Path(split_override).resolve()
    for rel in ("split_1pct.npz", "radar17_direct_1pct_s2_s3_20261128/split_1pct.npz"):
        cand = project_root / rel
        if cand.exists():
            return cand
    return project_root / "radar17_direct_1pct_s2_s3_20261128/split_1pct.npz"


def resolve_w0_ckpt(project_root: Path, w0_override: str | None = None) -> Path:
    if w0_override:
        return Path(w0_override).resolve()
    for rel in (
        "w0_sup_warmup/initialization_w0.pt",
        "initialization_w0.pt",
        "radar17_direct_1pct_jsot_warmup20_ablation_40ep_v2/w0_sup_warmup/initialization_w0.pt",
    ):
        cand = project_root / rel
        if cand.exists():
            return cand
    return project_root / "w0_sup_warmup/initialization_w0.pt"


def read_data_1pct(project_root: Path, split_override: str | None = None, data_override: str | None = None):
    data_path = resolve_data_dir(project_root, data_override)
    split_1pct = resolve_split_1pct(project_root, split_override)

    manifest_path = data_path / "manifest.json"
    assert sha(manifest_path) == MANIFEST_SHA, f"manifest SHA mismatch at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    cfg = manifest["config"]
    assert cfg["channel"]["paths"] == 1 and cfg["channel"]["delay_samples"] == 0
    d = SimpleNamespace(names=cfg["classes"], levels=cfg["snrs_db"], n=112200, nv=37400, hashes={})
    for split in ("train", "val"):
        for name in ("Signal_" + split + ".mat", "Metadata_" + split + ".npz"):
            h = sha(data_path / name)
            assert h == manifest["files"][name]["sha256"], name
            d.hashes[name] = h

    assert sha(split_1pct) == SPLIT_1PCT_SHA, "1% split SHA mismatch!"
    with np.load(split_1pct, allow_pickle=False) as f:
        lids, uids = f["labeled_id"].copy(), f["unlabeled_id"].copy()
    with np.load(data_path / "Metadata_train.npz", allow_pickle=False) as f:
        d.train_ids = f["sample_id"].ravel().copy()
        train_keys = f["clean_hash"].ravel().copy()
        index = {int(v): i for i, v in enumerate(d.train_ids)}
        d.lrows = np.array([index[int(v)] for v in lids], dtype=np.int64)
        d.urows = np.array([index[int(v)] for v in uids], dtype=np.int64)
        yl = f["Label"].ravel()[d.lrows].astype(np.int64).copy()

    assert len(d.lrows) == 1122 and len(d.urows) == 111078
    assert np.unique(d.lrows).size == 1122 and np.unique(d.urows).size == 111078
    assert not np.intersect1d(d.lrows, d.urows).size
    assert np.array_equal(np.bincount(yl, minlength=NUM_CLASSES), np.full(NUM_CLASSES, 66))
    d.y = torch.as_tensor(yl, device="cuda")

    with np.load(data_path / "Metadata_val.npz", allow_pickle=False) as f:
        d.val_ids, yv, d.snr, val_keys = [
            f[k].ravel().copy() for k in ("sample_id", "Label", "Snr", "clean_hash")
        ]
    assert not np.intersect1d(d.train_ids, d.val_ids).size
    assert not np.intersect1d(train_keys, val_keys).size
    d.truth = yv.astype(np.int64)
    d.x = read_mat_signals(data_path, "train", d.n).cuda()
    d.val = read_mat_signals(data_path, "val", d.nv).cuda()
    d.hashes["split_1pct.npz"] = SPLIT_1PCT_SHA
    d.hashes["manifest.json"] = sha(manifest_path)
    return d


def make_batches(labeled, unlabeled, passes: int, seed: int, labeled_per_batch: int = 31, unlabeled_per_batch: int = 97):
    per_epoch = len(unlabeled) // unlabeled_per_batch
    steps = passes * per_epoch
    l_rng = np.random.default_rng(seed + 61001)
    u_rng = np.random.default_rng(seed + 61002)
    n_l_rep = math.ceil(steps * labeled_per_batch / len(labeled))
    labeled_rows = np.concatenate([l_rng.permutation(labeled) for _ in range(n_l_rep)])
    unlabeled_rows = np.concatenate(
        [u_rng.permutation(unlabeled)[: per_epoch * unlabeled_per_batch] for _ in range(passes)]
    )
    l_batches = labeled_rows[: steps * labeled_per_batch].reshape(steps, labeled_per_batch)
    u_batches = unlabeled_rows.reshape(steps, unlabeled_per_batch)
    assert np.intersect1d(l_batches, u_batches).size == 0
    return l_batches, u_batches, per_epoch


class GpuStrictBatchAdapter:
    """Enforces strict label separation and maps labeled rows to anchor bank indices [0..N_l-1]."""

    def __init__(self, d):
        self.x = d.x.cuda(non_blocking=True).contiguous()
        self.n = d.n
        self.lrows = d.lrows.copy()
        self.urows = d.urows.copy()
        self.y = np.full(d.n, -1, dtype=np.int64)
        self.y[self.lrows] = d.y.cpu().numpy()
        assert (self.y[self.urows] == -1).all()
        self.y_gpu = torch.as_tensor(self.y, dtype=torch.long, device="cuda")
        self.lrows_gpu = torch.as_tensor(self.lrows, dtype=torch.long, device="cuda")
        self.urows_gpu = torch.as_tensor(self.urows, dtype=torch.long, device="cuda")
        self.y_l = self.y_gpu[self.lrows_gpu]
        self.row_to_lidx = np.full(d.n, -1, dtype=np.int64)
        self.row_to_lidx[self.lrows] = np.arange(len(self.lrows), dtype=np.int64)

    def labeled_batch(self, ids):
        target = self.y[ids]
        assert (target >= 0).all(), "Attempted to read label of unlabeled row!"
        idx = torch.as_tensor(ids, dtype=torch.long, device="cuda")
        lidx = torch.as_tensor(self.row_to_lidx[ids], dtype=torch.long, device="cuda")
        return self.x[idx], self.y_gpu[idx], lidx

    def unlabeled_batch(self, ids):
        assert (self.y[ids] == -1).all(), "Unlabeled batch contains labeled row!"
        idx = torch.as_tensor(ids, dtype=torch.long, device="cuda")
        return self.x[idx]
