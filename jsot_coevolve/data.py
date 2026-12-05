"""Data loading, 1% labeled/unlabeled strict isolation, augmentation, and RNG utilities."""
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
B1_SHA = "ae0a25b7ed0991f43316ec88d08ee9f481c096b83e21f97cd17dbf9720ec7919"
EVAL_BATCH = 192


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_pt(path: Path, value) -> None:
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
        raise RuntimeError("CUDA required")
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


def normalized(x: torch.Tensor) -> torch.Tensor:
    rms = x.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    out = x / rms
    return out - out.mean(dim=2, keepdim=True)


def augment_iq(iq: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random phase rotation + weak relative AWGN + per-pulse RMS normalization."""
    n = len(iq)
    phase = 2 * math.pi * torch.rand((n, 1), device=iq.device, generator=generator)
    i, q = iq.unbind(dim=1)
    rotated = torch.stack(
        (i * phase.cos() - q * phase.sin(), i * phase.sin() + q * phase.cos()), dim=1
    )
    rms = iq.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    relative_std = 0.05 + 0.10 * torch.rand((n, 1, 1), device=iq.device, generator=generator)
    noise = torch.randn(iq.shape, device=iq.device, generator=generator)
    view = rotated + noise * rms * relative_std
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


def read_data_1pct(project_root: Path):
    data_path = project_root / "datasets/radar17_direct_m16_p4_v1"
    split_1pct = project_root / "radar17_direct_1pct_s2_s3_20261128/split_1pct.npz"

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
    assert np.array_equal(np.sort(np.concatenate((d.lrows, d.urows))), np.arange(d.n))
    assert np.array_equal(np.bincount(yl, minlength=NUM_CLASSES), np.full(NUM_CLASSES, 66))
    assert len(np.unique(d.train_ids)) == d.n and len(np.unique(train_keys)) == d.n
    d.y = torch.as_tensor(yl, device="cuda")

    with np.load(data_path / "Metadata_val.npz", allow_pickle=False) as f:
        d.val_ids, yv, d.snr, val_keys = [
            f[k].ravel().copy() for k in ("sample_id", "Label", "Snr", "clean_hash")
        ]
    assert len(np.unique(d.val_ids)) == d.nv and len(np.unique(val_keys)) == d.nv
    assert not np.intersect1d(d.train_ids, d.val_ids).size
    assert not np.intersect1d(train_keys, val_keys).size
    d.truth = yv.astype(np.int64)
    d.x = read_mat_signals(data_path, "train", d.n).cuda()
    d.val = read_mat_signals(data_path, "val", d.nv).cuda()
    d.hashes["split_1pct.npz"] = SPLIT_1PCT_SHA
    d.hashes["manifest.json"] = sha(manifest_path)
    return d


def make_batches(labeled, unlabeled, passes: int, seed: int, labeled_per_batch: int, unlabeled_per_batch: int):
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
