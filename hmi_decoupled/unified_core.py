"""Core mathematical primitives for the Unified No-Adaptive-Noise HMI-OT + CG-EGA framework.

All augmentation is fixed-interval random AWGN; adaptive trust-SNR noise is completely removed.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from .unified_config import BASE_SEED, FUSED_DIM, NUM_CLASSES


def norm_entropy(p: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    p_c = p.float().clamp_min(1e-12)
    return (-(p_c * torch.log(p_c)).sum(dim=1) / math.log(float(num_classes))).clamp(0.0, 1.0)


def jsd_agreement(p: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p_c = p.float().clamp_min(1e-12)
    q_c = q.float().clamp_min(1e-12)
    m_c = (0.5 * (p_c + q_c)).clamp_min(1e-12)
    log_m = torch.log(m_c)
    jsd = 0.5 * (
        (p_c * (torch.log(p_c) - log_m)).sum(dim=1)
        + (q_c * (torch.log(q_c) - log_m)).sum(dim=1)
    )
    d_js = (jsd.clamp(0.0, math.log(2.0)) / math.log(2.0)).sqrt()
    agree = (1.0 - d_js).clamp(0.0, 1.0).square()
    return agree, d_js


def build_residual_mlp_projector(
    in_dim: int = FUSED_DIM,
    hidden_dim: int = 128,
    out_dim: int = FUSED_DIM,
) -> nn.Sequential:
    """Lightweight train-only residual metric projector (small-init last layer, stripped at inference)."""
    proj = nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )
    nn.init.normal_(proj[-1].weight, std=0.02)
    nn.init.zeros_(proj[-1].bias)
    return proj


def apply_bounded_residual(
    h: torch.Tensor,
    projector: nn.Module,
    max_delta_ratio: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounded residual projection z = h + min(1, r_max * ||h|| / (||dz|| + eps)) * dz."""
    raw_delta = projector(h)
    h_norm = h.norm(dim=1, keepdim=True).clamp_min(1e-6)
    d_norm = raw_delta.norm(dim=1, keepdim=True) + 1e-6
    scale = torch.clamp(float(max_delta_ratio) * h_norm / d_norm, max=1.0)
    delta_z = raw_delta * scale
    return h + delta_z, delta_z


def compute_peer_cos_linear(
    az: torch.Tensor,
    bank_y: torch.Tensor,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Exact O(N_l * D) identity for within-class peer cosine centrality on unit-norm anchors."""
    az_n = F.normalize(az.float(), dim=1)
    cls_vec_sums = torch.zeros((num_classes, az_n.size(1)), device=az_n.device, dtype=torch.float32)
    cls_vec_sums.index_add_(0, bank_y, az_n)
    cls_counts = torch.bincount(bank_y, minlength=num_classes).float()
    deg = (cls_counts[bank_y] - 1.0).clamp_min(1.0)
    dot_sum = (az_n * cls_vec_sums[bank_y]).sum(dim=1)
    return (dot_sum - 1.0) / deg


def within_class_conditional_probe_weights(
    bank: "UnifiedHMIOTBank",
    u_anc: torch.Tensor,
    lidx: torch.Tensor,
    beta: float = 1.50,
) -> torch.Tensor:
    """Computes w_sup(a) = exp(-beta * u_a) / E_{b: y_b = y_a}[exp(-beta * u_b)].

    Every modulation class retains exact population mean weight 1.0 while attenuating
    high-entropy noisy labeled pulses inside each class.
    """
    raw_all = torch.exp(-float(beta) * u_anc.float().clamp(0.0, 1.0))
    if bank._cls_idx is not None:
        cls_means = raw_all[bank._cls_idx].mean(dim=1)
    else:
        cls_means = torch.stack([raw_all[bank.y == c].mean() for c in range(bank.num_classes)])
    w_all = raw_all / cls_means[bank.y].clamp_min(1e-6)
    return w_all[lidx].detach()


def soft_core_ega_kl_loss(
    z_s_all: torch.Tensor,
    anc_z: torch.Tensor,
    y_l: torch.Tensor,
    bank_y: torch.Tensor,
    c_cond: torch.Tensor,
    Q_u: torch.Tensor,
    q_star_u: torch.Tensor,
    w_l: torch.Tensor,
    w_u: torch.Tensor,
    core_blend: float = 0.80,
    num_classes: int = NUM_CLASSES,
    temp: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric 0.5/0.5 peer-core soft relational alignment EGA-KL in single decoupled space."""
    n_l = len(y_l)
    z_s = F.normalize(z_s_all.float(), dim=1)
    az = F.normalize(anc_z.float(), dim=1)
    log_A = F.log_softmax((z_s @ az.T) / float(temp), dim=1)

    with torch.no_grad():
        peer_cos = compute_peer_cos_linear(az, bank_y, num_classes=num_classes)
        raw_core = c_cond.float().clamp_min(1e-12) * torch.exp(peer_cos / float(temp))
        cls_sums = torch.zeros((num_classes,), device=az.device, dtype=torch.float32)
        cls_sums.index_add_(0, bank_y, raw_core)
        c_proto = (raw_core / cls_sums[bank_y].clamp_min(1e-12)).clamp_min(1e-12)

        P_l = (y_l[:, None] == bank_y[None, :]).float() * c_proto[None, :]
        P_l = P_l / P_l.sum(dim=1, keepdim=True).clamp_min(1e-12)

        P_u_core = q_star_u.float().clamp_min(1e-12)[:, bank_y] * c_proto[None, :]
        P_u_core = P_u_core / P_u_core.sum(dim=1, keepdim=True).clamp_min(1e-12)

        Q_sharp = Q_u.float().clamp_min(1e-12).pow(1.25)
        Q_sharp = Q_sharp / Q_sharp.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cb = float(core_blend)
        P_u = (1.0 - cb) * Q_sharp + cb * P_u_core
        P_u = P_u / P_u.sum(dim=1, keepdim=True).clamp_min(1e-12)

        P_target = torch.cat((P_l, P_u), dim=0)
        log_P = torch.log(P_target.clamp_min(1e-12))
        wl = w_l.float().clamp(0.0, 1.0)
        wu = w_u.float().clamp(0.0, 1.0)

    kl_all = (P_target * (log_P - log_A)).sum(dim=1)
    loss_l = (kl_all[:n_l] * wl).sum() / wl.sum().clamp_min(1e-6)
    loss_u = (kl_all[n_l:] * wu).sum() / wu.sum().clamp_min(1e-6)
    loss = 0.5 * loss_l + 0.5 * loss_u
    return loss, loss_l.detach(), loss_u.detach()


class UnifiedHMIOTBank:
    """Single-space labeled anchor table B = {(z_a, y_a, u_a)} + FIFO unlabeled history window."""

    def __init__(
        self,
        n_l: int,
        dim: int = FUSED_DIM,
        num_classes: int = NUM_CLASSES,
        momentum: float = 0.40,
        u_queue_size: int = 415,
        device: str = "cuda",
    ):
        self.n_l = int(n_l)
        self.dim = int(dim)
        self.num_classes = int(num_classes)
        self.momentum = float(momentum)
        self.u_queue_size = int(u_queue_size)
        self.device = device

        self.z = torch.zeros((self.n_l, self.dim), device=device, dtype=torch.float32)
        self.u = torch.full((self.n_l,), 0.5, device=device, dtype=torch.float32)
        self.y = torch.zeros((self.n_l,), device=device, dtype=torch.long)
        self.y_oh = torch.zeros((self.n_l, self.num_classes), device=device, dtype=torch.float32)
        self._cls_idx: torch.Tensor | None = None

        self.z_queue = torch.zeros((self.u_queue_size, self.dim), device=device, dtype=torch.float32)
        self.p_queue = torch.full(
            (self.u_queue_size, self.num_classes),
            1.0 / float(self.num_classes),
            device=device,
            dtype=torch.float32,
        )
        self.u_ptr = 0
        self.u_filled = 0

    @torch.no_grad()
    def _rebuild_class_index(self) -> None:
        per_c = self.n_l // self.num_classes
        if per_c * self.num_classes == self.n_l:
            buckets = [torch.nonzero(self.y == c, as_tuple=False).squeeze(1) for c in range(self.num_classes)]
            if all(len(b) == per_c for b in buckets):
                self._cls_idx = torch.stack(buckets, dim=0)
                return
        self._cls_idx = None

    @torch.no_grad()
    def _class_logsumexp(self, vec: torch.Tensor) -> torch.Tensor:
        if self._cls_idx is not None:
            return torch.logsumexp(vec[self._cls_idx], dim=1)
        return torch.stack([torch.logsumexp(vec[self.y == c], dim=0) for c in range(self.num_classes)])

    @torch.inference_mode()
    def init_from_labeled_probed(
        self,
        teacher: nn.Module,
        adapter,
        forward_fn,
        augment_fn,
        feat_key: str = "z_m",
        base_seed: int = BASE_SEED,
        probe_std: float = 0.55,
    ) -> None:
        was_training = teacher.training
        teacher.eval()
        probe_gen = torch.Generator(device=self.device).manual_seed(int(base_seed) + 77777)
        zs, u_probes = [], []
        xl_all = adapter.x[adapter.lrows_gpu]
        for start in range(0, len(xl_all), 256):
            xb = xl_all[start : start + 256]
            out_c = forward_fn(teacher, xb)
            zs.append(F.normalize(out_c[feat_key].float(), dim=1))

            xb_p1 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            xb_p2 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            p_p1 = forward_fn(teacher, xb_p1)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            p_p2 = forward_fn(teacher, xb_p2)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            u_probes.append(0.5 * (norm_entropy(p_p1, self.num_classes) + norm_entropy(p_p2, self.num_classes)))

        self.z.copy_(torch.cat(zs, dim=0))
        self.u.copy_(torch.cat(u_probes, dim=0).clamp(0.0, 1.0))
        self.y.copy_(adapter.y_l)
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self._rebuild_class_index()
        self.z_queue.zero_()
        self.p_queue.fill_(1.0 / float(self.num_classes))
        self.u_ptr = 0
        self.u_filled = 0
        if was_training:
            teacher.train()

    @torch.no_grad()
    def update_labeled(self, lidx: torch.Tensor, z_new: torch.Tensor, u_probe_new: torch.Tensor) -> None:
        m = self.momentum
        zn = F.normalize(z_new.detach().float(), dim=1)
        self.z[lidx] = F.normalize(m * self.z[lidx] + (1.0 - m) * zn, dim=1)
        self.u[lidx] = (m * self.u[lidx] + (1.0 - m) * u_probe_new.detach().float()).clamp(0.0, 1.0)

    @torch.no_grad()
    def enqueue_unlabeled(self, z_u_new: torch.Tensor, p_u_new: torch.Tensor) -> None:
        zn = F.normalize(z_u_new.detach().float(), dim=1)
        pn = p_u_new.detach().float()
        n = len(zn)
        cap = self.u_queue_size
        if n >= cap:
            self.z_queue.copy_(zn[-cap:])
            self.p_queue.copy_(pn[-cap:])
            self.u_ptr = 0
            self.u_filled = cap
            return
        end = self.u_ptr + n
        if end <= cap:
            self.z_queue[self.u_ptr : end].copy_(zn)
            self.p_queue[self.u_ptr : end].copy_(pn)
        else:
            first = cap - self.u_ptr
            self.z_queue[self.u_ptr :].copy_(zn[:first])
            self.z_queue[: n - first].copy_(zn[first:])
            self.p_queue[self.u_ptr :].copy_(pn[:first])
            self.p_queue[: n - first].copy_(pn[first:])
        self.u_ptr = end % cap
        self.u_filled = min(cap, self.u_filled + n)

    @torch.no_grad()
    def anchor_capacity_log_marginal(self, alpha: float = 2.50):
        u_anc = self.u.float().clamp(0.0, 1.0)
        raw = torch.exp(-float(alpha) * u_anc)
        if self._cls_idx is not None:
            sums = raw[self._cls_idx].sum(dim=1)
        else:
            sums = torch.stack([raw[self.y == c].sum() for c in range(self.num_classes)])
        c_cond = (raw / sums[self.y].clamp_min(1e-12)).clamp_min(1e-12)
        c_a = c_cond / float(self.num_classes)
        return torch.log(c_a.clamp_min(1e-12)), torch.log(c_cond), c_cond, u_anc

    @torch.no_grad()
    def solve_hmi_ot(
        self,
        z_u_batch: torch.Tensor,
        p_u_batch: torch.Tensor,
        T_g: float = 0.08,
        tau_sem: float = 0.05,
        alpha: float = 2.50,
        rho_ot: float = 0.88,
        max_iters: int = 20,
        proj_tol: float = 1e-3,
        use_window: bool = True,
        override_rho_cls: float | None = None,
    ):
        b_u = len(z_u_batch)
        zn = F.normalize(z_u_batch.detach().float(), dim=1)
        pn = p_u_batch.detach().float().clamp_min(1e-12)
        if use_window and self.u_filled > 0:
            z_q = torch.cat((zn, self.z_queue[: self.u_filled]), dim=0)
            p_q = torch.cat((pn, self.p_queue[: self.u_filled]), dim=0)
        else:
            z_q = zn
            p_q = pn
        m = len(z_q)
        p_bar = p_q.mean(dim=0, keepdim=True).clamp_min(1e-3)

        log_c, log_c_cond, c_cond, u_anc = self.anchor_capacity_log_marginal(alpha=alpha)
        sim = z_q @ self.z.T
        if float(tau_sem) > 0.0:
            p_deb = p_q / p_bar.sqrt()
            p_deb = p_deb / p_deb.sum(dim=1, keepdim=True).clamp_min(1e-12)
            log_sem = torch.log(p_deb[:, self.y] + (1.0 / float(self.num_classes)))
            log_k = (sim + float(tau_sem) * log_sem) / float(T_g)
        else:
            log_k = sim / float(T_g)

        rho_anc = float(rho_ot)
        if override_rho_cls is None:
            mc_factor = math.sqrt(float(m) / float(self.num_classes))
            eff_mc = mc_factor * (1.0 - rho_anc)
            rho_cls = 1.0 - (1.0 - rho_anc) / (1.0 + eff_mc)
            scale_ratio = eff_mc / (1.0 + eff_mc)
        else:
            rho_cls = float(override_rho_cls)
            scale_ratio = (rho_cls - rho_anc) / max(1.0 - rho_anc, 1e-12)

        log_v = torch.zeros((self.n_l,), device=self.z.device, dtype=torch.float32)
        log_m = math.log(float(m))
        proj_res = float("inf")
        steps_used = 0
        for it in range(1, int(max_iters) + 1):
            steps_used = it
            log_u = -log_m - torch.logsumexp(log_k + (log_v + log_c).unsqueeze(0), dim=1)
            log_col = torch.logsumexp(log_k + log_u.unsqueeze(1), dim=0)
            intra = log_c_cond + (1.0 - rho_anc) * log_col
            log_s_c = self._class_logsumexp(intra)
            log_v_new = -rho_anc * log_col - scale_ratio * log_s_c[self.y]
            delta = log_v_new - log_v
            proj_res = float((delta - delta.mean()).abs().max().item())
            log_v = log_v_new
            if proj_res < float(proj_tol):
                break

        Q_win = F.softmax(log_k + (log_v + log_c).unsqueeze(0), dim=1)
        q_star_w = Q_win @ self.y_oh
        q_star_w = q_star_w / q_star_w.sum(dim=1, keepdim=True).clamp_min(1e-12)

        Q_u = Q_win[:b_u]
        q_star = q_star_w[:b_u]
        pi = q_star.max(dim=1).values

        q_bar = q_star_w.mean(dim=0, keepdim=True).clamp_min(1e-3)
        p_w_aligned = p_q * torch.sqrt(q_bar / p_bar)
        p_w_aligned = p_w_aligned / p_w_aligned.sum(dim=1, keepdim=True).clamp_min(1e-12)
        p_u_aligned = p_w_aligned[:b_u]

        agree_w, _ = jsd_agreement(p_w_aligned, q_star_w)
        agree_u = agree_w[:b_u]

        a_col = (0.5 * agree_u.float().clamp(0.0, 1.0)).unsqueeze(1)
        q_cls_u = (1.0 - a_col) * q_star + a_col * p_u_aligned
        q_cls_u = q_cls_u / q_cls_u.sum(dim=1, keepdim=True).clamp_min(1e-12)

        w_u = (pi * agree_u).clamp(0.0, 1.0)

        col_mass = Q_win.mean(dim=0)
        cls_mass = torch.zeros((self.num_classes,), device=col_mass.device, dtype=torch.float32)
        cls_mass.index_add_(0, self.y, col_mass)

        log_u_ret = -log_m - torch.logsumexp(log_k + (log_v + log_c).unsqueeze(0), dim=1)
        log_col_ret = torch.logsumexp(log_k + log_u_ret.unsqueeze(1), dim=0)
        intra_ret = log_c_cond + (1.0 - rho_anc) * log_col_ret
        log_s_ret = self._class_logsumexp(intra_ret)
        log_v_fp = -rho_anc * log_col_ret - scale_ratio * log_s_ret[self.y]
        fp_delta = log_v_fp - log_v
        stationarity_res = float((fp_delta - fp_delta.mean()).abs().max().item())

        stats = dict(
            ot_steps=int(steps_used),
            rho_cls=round(float(rho_cls), 5),
            proj_res=float(proj_res),
            stationarity_res=float(stationarity_res),
            cls_mass_min=float(cls_mass.min().item()),
            cls_mass_max=float(cls_mass.max().item()),
            class_mass_l1=float((cls_mass - 1.0 / self.num_classes).abs().sum().item()),
            u_anc_std=float(u_anc.std(unbiased=False).item()),
        )
        return Q_u, q_star, q_cls_u, p_u_aligned, pi, agree_u, w_u, c_cond, u_anc, stats

    def state_dict(self) -> dict:
        return dict(
            z=self.z.cpu(),
            u=self.u.cpu(),
            y=self.y.cpu(),
            z_queue=self.z_queue.cpu(),
            p_queue=self.p_queue.cpu(),
            u_ptr=self.u_ptr,
            u_filled=self.u_filled,
        )

    def load_state_dict(self, sd: dict) -> None:
        self.z.copy_(sd["z"].to(self.device))
        self.u.copy_(sd["u"].to(self.device))
        self.y.copy_(sd["y"].to(self.device))
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self._rebuild_class_index()
        self.z_queue.copy_(sd["z_queue"].to(self.device))
        self.p_queue.copy_(sd["p_queue"].to(self.device))
        self.u_ptr = int(sd["u_ptr"])
        self.u_filled = int(sd["u_filled"])


def make_batches_fixed_steps(
    labeled: np.ndarray,
    unlabeled: np.ndarray,
    passes: int,
    seed: int,
    labeled_per_batch: int,
    unlabeled_per_batch: int,
    steps_per_epoch: int = 1145,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Builds fixed-step batch schedules across 1% / 5% / 10% (45,800 steps over 40 epochs)."""
    steps = int(passes) * int(steps_per_epoch)
    l_rng = np.random.default_rng(int(seed) + 61001)
    u_rng = np.random.default_rng(int(seed) + 61002)
    n_l_rep = math.ceil(steps * int(labeled_per_batch) / len(labeled))
    n_u_rep = math.ceil(steps * int(unlabeled_per_batch) / len(unlabeled))
    labeled_rows = np.concatenate([l_rng.permutation(labeled) for _ in range(n_l_rep)])
    unlabeled_rows = np.concatenate([u_rng.permutation(unlabeled) for _ in range(n_u_rep)])
    l_batches = labeled_rows[: steps * int(labeled_per_batch)].reshape(steps, int(labeled_per_batch))
    u_batches = unlabeled_rows[: steps * int(unlabeled_per_batch)].reshape(steps, int(unlabeled_per_batch))
    assert np.intersect1d(l_batches, u_batches).size == 0
    return l_batches, u_batches, int(steps_per_epoch)


def strip_to_vanilla_decoupled(state_dict: dict) -> dict:
    """Strips train-only metric_proj and FusionLogits.consistency for strict=True vanilla reload."""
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


def make_grad_scaler(init_scale: float = 128.0):
    """Cross-version GradScaler factory compatible with PyTorch 2.2+ and 2.4+."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", init_scale=float(init_scale))
    return torch.cuda.amp.GradScaler(init_scale=float(init_scale))


def run_unit_tests(device: str = "cpu") -> dict:
    from .models import FusionLogits, ThreeHeadModel

    devices = [] if device == "cpu" else [torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(20261209)
        az_test = F.normalize(torch.randn((340, FUSED_DIM), device=device), dim=1)
        by_test = torch.arange(340, device=device) % NUM_CLASSES
        same_cls = (by_test[:, None] == by_test[None, :]).float()
        deg = (same_cls.sum(dim=1) - 1.0).clamp_min(1.0)
        peer_exact = (((az_test @ az_test.T) * same_cls).sum(dim=1) - 1.0) / deg
        peer_fast = compute_peer_cos_linear(az_test, by_test, num_classes=NUM_CLASSES)
        peer_diff = float((peer_exact - peer_fast).abs().max().item())
        assert peer_diff < 1e-5, f"Linear peer_cos mismatch: {peer_diff}"

        bank = UnifiedHMIOTBank(
            n_l=34, dim=16, num_classes=NUM_CLASSES, momentum=0.4, u_queue_size=16, device=device
        )
        z_base = F.normalize(torch.randn((NUM_CLASSES, 16), device=device), dim=1)
        bank.z[:NUM_CLASSES].copy_(z_base)
        bank.z[NUM_CLASSES:].copy_(z_base)
        bank.y.copy_(torch.arange(34, device=device) % NUM_CLASSES)
        bank.y_oh.copy_(F.one_hot(bank.y, NUM_CLASSES).float())
        bank.u[:NUM_CLASSES].fill_(0.04)
        bank.u[NUM_CLASSES:].fill_(0.95)
        bank._rebuild_class_index()

        log_c, _, c_cond, u_anc = bank.anchor_capacity_log_marginal(alpha=2.5)
        c_a = log_c.exp()
        cls_c = torch.stack([c_a[bank.y == c].sum() for c in range(NUM_CLASSES)])
        assert torch.allclose(cls_c, torch.full((NUM_CLASSES,), 1.0 / NUM_CLASSES, device=device), atol=1e-6)
        clean_ratio = float(c_a[:NUM_CLASSES].mean().item() / c_a[NUM_CLASSES:].mean().item())
        assert clean_ratio > 8.0

        w_sup_all = within_class_conditional_probe_weights(
            bank, u_anc, torch.arange(34, device=device), beta=1.50
        )
        cls_w_means = torch.stack([w_sup_all[bank.y == c].mean() for c in range(NUM_CLASSES)])
        assert torch.allclose(cls_w_means, torch.ones((NUM_CLASSES,), device=device), atol=1e-5)

        zq = F.normalize(torch.randn((40, 16), device=device), dim=1)
        pq = F.softmax(torch.randn((40, NUM_CLASSES), device=device), dim=1)
        *_, st_fp = bank.solve_hmi_ot(
            zq, pq, T_g=0.08, tau_sem=0.05, rho_ot=0.88, max_iters=50, proj_tol=1e-7,
            use_window=False, override_rho_cls=0.88,
        )
        assert st_fp["stationarity_res"] < 1e-5

        p_skew = torch.full((510, NUM_CLASSES), -4.0, device=device)
        p_skew[:, 0] = 2.5
        p_skew = F.softmax(p_skew, dim=1)
        z_skew = torch.cat([z_base.repeat(24, 1), z_base[0:1].repeat(102, 1)], dim=0)
        *_, st_flat = bank.solve_hmi_ot(
            z_skew, p_skew, T_g=0.08, tau_sem=0.05, rho_ot=0.88, max_iters=60, proj_tol=1e-5,
            use_window=False, override_rho_cls=0.88,
        )
        *_, st_hmi = bank.solve_hmi_ot(
            z_skew, p_skew, T_g=0.08, tau_sem=0.05, rho_ot=0.88, max_iters=60, proj_tol=1e-5,
            use_window=False,
        )
        assert st_hmi["class_mass_l1"] < st_flat["class_mass_l1"] * 0.90

        proj = build_residual_mlp_projector(16, 32, 16).to(device)
        h_l = torch.randn((5, 16), device=device, requires_grad=True)
        h_u = torch.randn((20, 16), device=device, requires_grad=True)
        h_in = torch.cat((h_l, h_u), dim=0)
        z_out, delta_z = apply_bounded_residual(h_in, proj, max_delta_ratio=0.25)
        ratios = delta_z.norm(dim=1) / h_in.norm(dim=1).clamp_min(1e-6)
        assert float(ratios.max().item()) <= 0.25 + 1e-4

        yl = torch.arange(5, device=device) % NUM_CLASSES
        Qu, q_u, _, _, _, _, w_u, cc, ua, _ = bank.solve_hmi_ot(zq[:20], pq[:20], tau_sem=0.05, use_window=False)
        wl = torch.exp(-2.5 * ua[:5])
        loss_e, loss_l, loss_u = soft_core_ega_kl_loss(
            z_out, bank.z, yl, bank.y, cc, Qu, q_u, wl, w_u,
            core_blend=0.80, num_classes=NUM_CLASSES, temp=0.12,
        )
        loss_e.backward()
        assert torch.isfinite(h_l.grad).all() and h_l.grad.count_nonzero() > 0
        assert torch.isfinite(h_u.grad).all() and h_u.grad.count_nonzero() > 0
        g_l_norm = float(h_l.grad.norm().item())
        g_u_norm = float(h_u.grad.norm().item())
        assert g_l_norm > 0.25 * g_u_norm, f"Labeled gradient starved: {g_l_norm} vs {g_u_norm}"
        assert all(torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0 for p in proj.parameters() if p.ndim >= 2)

        # Verify batch schedule fixed steps across ratios
        l_ids = np.arange(0, 6600, dtype=np.int64)
        u_ids = np.arange(6600, 112200, dtype=np.int64)
        lb, ub, per = make_batches_fixed_steps(l_ids, u_ids, 2, 20261123, 64, 97, 1145)
        assert per == 1145 and lb.shape == (2290, 64) and ub.shape == (2290, 97)

        # Verify train-only module stripping matches vanilla ThreeHeadModel bit-for-bit
        m_train = ThreeHeadModel(BASE_SEED).to(device)
        m_train.heads["fusion"] = FusionLogits(m_train.heads["fusion"]).to(device)
        m_train.metric_proj = build_residual_mlp_projector(FUSED_DIM, 128, FUSED_DIM).to(device)
        m_van = ThreeHeadModel(BASE_SEED).to(device)
        m_van.load_state_dict(strip_to_vanilla_decoupled(m_train.state_dict()), strict=True)
        m_train.eval()
        m_van.eval()
        with torch.no_grad():
            f32_sample = torch.randn((4, 32), device=device)
            diff_cls = float(
                (m_train.heads["fusion"](f32_sample)[:, :NUM_CLASSES] - m_van.heads["fusion"](f32_sample)).abs().max().item()
            )
            assert diff_cls == 0.0

    return dict(
        status="PASS",
        device=device,
        clean_to_noisy_ratio=round(clean_ratio, 3),
        skew_l1_flat_vs_hmi=[round(st_flat["class_mass_l1"], 4), round(st_hmi["class_mass_l1"], 4)],
        soft_core_ega_l_vs_u=[round(float(loss_l.item()), 4), round(float(loss_u.item()), 4)],
        grad_norm_l_vs_u=[round(g_l_norm, 4), round(g_u_norm, 4)],
        strip_cls_diff=diff_cls,
    )


if __name__ == "__main__":
    import json

    print(json.dumps(run_unit_tests("cuda" if torch.cuda.is_available() else "cpu"), indent=2))
