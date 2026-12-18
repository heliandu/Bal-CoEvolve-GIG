"""Step-1 Zero-Structure-Change Module Implementation (Scheme A 4-Loss Parallel Decoupled HMI-OT + EGA-KL).

100% mathematically identical to chap4.tex Eqs. (4-3)-(4-27) and hmi_ot_step1.py:
  - Parallel classification branch + train-only residual metric projector z = Normalize(h + g_proj(h))
  - Dual-scale column-relaxed optimal transport (SingleSpaceHMIOTBank)
  - Symmetric 0.5 / 0.5 labeled / unlabeled peer-core reliability-gated relational distillation (EGA-KL)
  - Zero extra inference parameters (metric_proj & consistency head stripped bit-exactly at inference).
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def norm_entropy(p: torch.Tensor, num_classes: int = 17) -> torch.Tensor:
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


def build_residual_mlp_projector(in_dim: int = 80, hidden_dim: int = 128, out_dim: int = 80) -> nn.Sequential:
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


def compute_peer_cos_linear(az: torch.Tensor, bank_y: torch.Tensor, num_classes: int = 17) -> torch.Tensor:
    """Exact O(N_l * D) algebraic identity for within-class peer cosine centrality on unit-norm anchors."""
    az_n = F.normalize(az.float(), dim=1)
    cls_vec_sums = torch.zeros((num_classes, az_n.size(1)), device=az_n.device, dtype=torch.float32)
    cls_vec_sums.index_add_(0, bank_y, az_n)
    cls_counts = torch.bincount(bank_y, minlength=num_classes).float()
    deg = (cls_counts[bank_y] - 1.0).clamp_min(1.0)
    dot_sum = (az_n * cls_vec_sums[bank_y]).sum(dim=1)
    return (dot_sum - 1.0) / deg


def balanced_single_space_ega_kl_loss(
    z_s_all: torch.Tensor,
    anc_z: torch.Tensor,
    y_l: torch.Tensor,
    bank_y: torch.Tensor,
    c_cond: torch.Tensor,
    Q_u: torch.Tensor,
    q_star_u: torch.Tensor,
    gamma_u_in: torch.Tensor,
    w_l: torch.Tensor,
    w_u_ega: torch.Tensor,
    num_classes: int = 17,
    temp: float = 0.12,
    labeled_share: float = 0.5,
    unlabeled_share: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric 0.5/0.5 Labeled/Unlabeled Peer-Core Margin-Gated EGA-KL in single decoupled space z."""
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

        gamma_u = gamma_u_in.float().clamp(0.0, 1.0).unsqueeze(1)
        Q_sharp = Q_u.float().clamp_min(1e-12).pow(1.0 + gamma_u)
        Q_sharp = Q_sharp / Q_sharp.sum(dim=1, keepdim=True).clamp_min(1e-12)
        yhat_u = q_star_u.argmax(dim=1)
        H_dom = (yhat_u[:, None] == bank_y[None, :]).float() * c_proto[None, :]
        P_u = (1.0 - gamma_u) * Q_sharp + gamma_u * H_dom
        P_u = P_u / P_u.sum(dim=1, keepdim=True).clamp_min(1e-12)

        P_target = torch.cat((P_l, P_u), dim=0)
        log_P = torch.log(P_target.clamp_min(1e-12))
        wl = w_l.float().clamp(0.0, 1.0)
        wu = w_u_ega.float().clamp(0.0, 1.0)

    kl_all = (P_target * (log_P - log_A)).sum(dim=1)
    kl_l = kl_all[:n_l]
    kl_u = kl_all[n_l:]
    loss_l = (kl_l * wl).sum() / wl.sum().clamp_min(1e-6)
    loss_u = (kl_u * wu).sum() / wu.sum().clamp_min(1e-6)
    ls = float(labeled_share)
    us = float(unlabeled_share)
    if ls > 0.0 and us > 0.0:
        loss = ls * loss_l + us * loss_u
    elif ls > 0.0:
        loss = ls * loss_l
    elif us > 0.0:
        loss = us * loss_u
    else:
        loss = z_s_all.sum() * 0.0
    return loss, loss_l.detach(), loss_u.detach(), gamma_u.squeeze(1).mean(), P_target


def adaptive_soft_core_ega_kl_loss(
    z_s_all: torch.Tensor,
    anc_z_rel: torch.Tensor,
    anc_z_ot: torch.Tensor,
    y_l: torch.Tensor,
    bank_y: torch.Tensor,
    c_cond: torch.Tensor,
    Q_u: torch.Tensor,
    q_star_u: torch.Tensor,
    gamma_u_in: torch.Tensor,
    w_l: torch.Tensor,
    w_u_ega: torch.Tensor,
    num_classes: int = 17,
    temp: float = 0.12,
    labeled_share: float = 0.5,
    unlabeled_share: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual-Adaptive Soft-Core Relational Distillation (EGA-KL).

    - Student projected features z_s_all and EMA-paired teacher anchors anc_z_rel
      share the same bounded residual metric space z_m.
    - Prototype core weights c_proto are derived in the uncorrupted OT space anc_z_ot (h80)
      using probe-reliability conditional capacities c_cond and within-class peer cosine.
    - Soft class core P_u_core(a) propto q_star_u(y_a) * c_proto(a) replaces hard argmax.
    - Per-sample adaptive gate gamma_u = agree_u * (q*(1) - q*(2)) smoothly interpolates
      P_u = (1 - gamma_u) * Q_u + gamma_u * P_u_core without power sharpening.
    - Dual-adaptive sample weights w_l and w_u_ega (= pi * agree_u) with 0.5/0.5 balance.
    """
    n_l = len(y_l)
    z_s = F.normalize(z_s_all.float(), dim=1)
    az_rel = F.normalize(anc_z_rel.float(), dim=1)
    log_A = F.log_softmax((z_s @ az_rel.T) / float(temp), dim=1)

    with torch.no_grad():
        az_ot = F.normalize(anc_z_ot.float(), dim=1)
        peer_cos = compute_peer_cos_linear(az_ot, bank_y, num_classes=num_classes)
        raw_core = c_cond.float().clamp_min(1e-12) * torch.exp(peer_cos / float(temp))
        cls_sums = torch.zeros((num_classes,), device=az_ot.device, dtype=torch.float32)
        cls_sums.index_add_(0, bank_y, raw_core)
        c_proto = (raw_core / cls_sums[bank_y].clamp_min(1e-12)).clamp_min(1e-12)

        P_l = (y_l[:, None] == bank_y[None, :]).float() * c_proto[None, :]
        P_l = P_l / P_l.sum(dim=1, keepdim=True).clamp_min(1e-12)

        P_u_core = q_star_u.float().clamp_min(1e-12)[:, bank_y] * c_proto[None, :]
        P_u_core = P_u_core / P_u_core.sum(dim=1, keepdim=True).clamp_min(1e-12)

        gamma_u = gamma_u_in.float().clamp(0.0, 1.0).unsqueeze(1)
        P_u = (1.0 - gamma_u) * Q_u.float().clamp_min(1e-12) + gamma_u * P_u_core
        P_u = P_u / P_u.sum(dim=1, keepdim=True).clamp_min(1e-12)

        P_target = torch.cat((P_l, P_u), dim=0)
        log_P = torch.log(P_target.clamp_min(1e-12))
        wl = w_l.float().clamp(0.0, 1.0)
        wu = w_u_ega.float().clamp(0.0, 1.0)

    kl_all = (P_target * (log_P - log_A)).sum(dim=1)
    kl_l = kl_all[:n_l]
    kl_u = kl_all[n_l:]
    loss_l = (kl_l * wl).sum() / wl.sum().clamp_min(1e-6)
    loss_u = (kl_u * wu).sum() / wu.sum().clamp_min(1e-6)
    ls = float(labeled_share)
    us = float(unlabeled_share)
    if ls > 0.0 and us > 0.0:
        loss = ls * loss_l + us * loss_u
    elif ls > 0.0:
        loss = ls * loss_l
    elif us > 0.0:
        loss = us * loss_u
    else:
        loss = z_s_all.sum() * 0.0
    return loss, loss_l.detach(), loss_u.detach(), gamma_u.squeeze(1).mean(), P_target


class SingleSpaceHMIOTBank:
    """Single-space anchor bank storing N_l 80-D anchors z and fixed-noise probed entropy u(a)."""

    def __init__(
        self,
        n_l: int = 1122,
        dim: int = 80,
        num_classes: int = 17,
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
        self.z_rel = torch.zeros((self.n_l, self.dim), device=device, dtype=torch.float32)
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
    def _rebuild_class_index(self):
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
        teacher,
        adapter,
        forward_fn,
        augment_fn,
        feat_key: str = "z_m",
        rel_feat_key: str | None = None,
        base_seed: int = 20261121,
        probe_std: float = 0.55,
    ):
        teacher.eval()
        probe_gen = torch.Generator(device=self.device).manual_seed(int(base_seed) + 77777)
        zs, zs_rel, u_probes = [], [], []
        use_separate_rel = rel_feat_key is not None and rel_feat_key != feat_key
        xl_all = adapter.x[adapter.lrows_gpu]
        for start in range(0, len(xl_all), 256):
            xb = xl_all[start : start + 256]
            out_c = forward_fn(teacher, xb)
            zs.append(F.normalize(out_c[feat_key].float(), dim=1))
            if use_separate_rel:
                zs_rel.append(F.normalize(out_c[rel_feat_key].float(), dim=1))

            xb_p1 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            xb_p2 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            p_p1 = forward_fn(teacher, xb_p1)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            p_p2 = forward_fn(teacher, xb_p2)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            u_probes.append(0.5 * (norm_entropy(p_p1, self.num_classes) + norm_entropy(p_p2, self.num_classes)))

        self.z.copy_(torch.cat(zs, dim=0))
        if use_separate_rel:
            self.z_rel.copy_(torch.cat(zs_rel, dim=0))
        else:
            self.z_rel.copy_(self.z)
        self.u.copy_(torch.cat(u_probes, dim=0).clamp(0.0, 1.0))
        self.y.copy_(adapter.y_l)
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self._rebuild_class_index()
        self.z_queue.zero_()
        self.p_queue.fill_(1.0 / float(self.num_classes))
        self.u_ptr = 0
        self.u_filled = 0

    @torch.no_grad()
    def update_labeled(self, lidx: torch.Tensor, z_new: torch.Tensor, u_probe_new: torch.Tensor):
        m = self.momentum
        zn = F.normalize(z_new.detach().float(), dim=1)
        self.z[lidx] = F.normalize(m * self.z[lidx] + (1.0 - m) * zn, dim=1)
        self.u[lidx] = (m * self.u[lidx] + (1.0 - m) * u_probe_new.detach().float()).clamp(0.0, 1.0)

    @torch.no_grad()
    def update_labeled_rel(self, lidx: torch.Tensor, z_rel_new: torch.Tensor):
        m = self.momentum
        zn = F.normalize(z_rel_new.detach().float(), dim=1)
        self.z_rel[lidx] = F.normalize(m * self.z_rel[lidx] + (1.0 - m) * zn, dim=1)

    @torch.no_grad()
    def enqueue_unlabeled(self, z_u_new: torch.Tensor, p_u_new: torch.Tensor):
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
            sums = torch.zeros((self.num_classes,), device=raw.device, dtype=torch.float32)
            sums.index_add_(0, self.y, raw)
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

        w_cls = (q_cls_u.max(dim=1).values * agree_u.sqrt()).clamp(0.0, 1.0)
        w_ega = (pi * agree_u).clamp(0.0, 1.0)

        top2_w = q_star_w.topk(2, dim=1).values
        margin_lin_w = (top2_w[:, 0] - top2_w[:, 1]).clamp(0.0, 1.0)
        modal_w = (p_w_aligned.argmax(dim=1) == q_star_w.argmax(dim=1)).float()
        gamma_u = (modal_w[:b_u] * agree_u * margin_lin_w[:b_u]).clamp(0.0, 1.0)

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
            log_v_std=float(log_v.std(unbiased=False).item()),
            cls_mass_min=float(cls_mass.min().item()),
            cls_mass_max=float(cls_mass.max().item()),
            class_mass_l1=float((cls_mass - 1.0 / self.num_classes).abs().sum().item()),
            u_anc_std=float(u_anc.std(unbiased=False).item()),
            q_cls_max_mean=float(q_cls_u.max(dim=1).values.mean().item()),
        )
        return Q_u, q_star, q_cls_u, p_u_aligned, pi, agree_u, w_cls, w_ega, gamma_u, c_cond, u_anc, stats

    def state_dict(self):
        return dict(
            z=self.z.cpu(),
            z_rel=self.z_rel.cpu(),
            u=self.u.cpu(),
            y=self.y.cpu(),
            z_queue=self.z_queue.cpu(),
            p_queue=self.p_queue.cpu(),
            u_ptr=self.u_ptr,
            u_filled=self.u_filled,
        )

    def load_state_dict(self, sd):
        self.z.copy_(sd["z"].to(self.device))
        if "z_rel" in sd:
            self.z_rel.copy_(sd["z_rel"].to(self.device))
        else:
            self.z_rel.copy_(self.z)
        self.u.copy_(sd["u"].to(self.device))
        self.y.copy_(sd["y"].to(self.device))
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self._rebuild_class_index()
        zq = sd["z_queue"].to(self.device)
        pq = sd["p_queue"].to(self.device)
        cap = self.u_queue_size
        filled = min(int(sd["u_filled"]), len(zq), cap)
        self.z_queue.zero_()
        self.p_queue.fill_(1.0 / float(self.num_classes))
        if filled > 0:
            self.z_queue[:filled].copy_(zq[:filled])
            self.p_queue[:filled].copy_(pq[:filled])
        self.u_filled = filled
        self.u_ptr = (int(sd["u_ptr"]) % cap) if filled < cap else 0


def run_unit_tests(device: str = "cpu") -> dict:
    with torch.random.fork_rng(devices=[] if device == "cpu" else [torch.cuda.current_device()]):
        torch.manual_seed(20261215)
        az_test = F.normalize(torch.randn((340, 80), device=device), dim=1)
        by_test = torch.arange(340, device=device) % 17
        same_cls = (by_test[:, None] == by_test[None, :]).float()
        deg = (same_cls.sum(dim=1) - 1.0).clamp_min(1.0)
        peer_exact = (((az_test @ az_test.T) * same_cls).sum(dim=1) - 1.0) / deg
        peer_fast = compute_peer_cos_linear(az_test, by_test, num_classes=17)
        peer_diff = float((peer_exact - peer_fast).abs().max().item())
        assert peer_diff < 1e-5, f"Linear peer_cos mismatch: {peer_diff}"

        bank = SingleSpaceHMIOTBank(n_l=34, dim=16, num_classes=17, momentum=0.4, u_queue_size=16, device=device)
        z_base = F.normalize(torch.randn((17, 16), device=device), dim=1)
        bank.z[:17].copy_(z_base)
        bank.z[17:].copy_(z_base)
        bank.y.copy_(torch.arange(34, device=device) % 17)
        bank.y_oh.copy_(F.one_hot(bank.y, 17).float())
        bank.u[:17].fill_(0.04)
        bank.u[17:].fill_(0.95)
        bank._rebuild_class_index()

        log_c, _, c_cond, u_anc = bank.anchor_capacity_log_marginal(alpha=1.75)
        c_a = log_c.exp()
        cls_c = torch.stack([c_a[bank.y == c].sum() for c in range(17)])
        assert torch.allclose(cls_c, torch.full((17,), 1.0 / 17.0, device=device), atol=1e-6)
        clean_ratio = float(c_a[:17].mean().item() / c_a[17:].mean().item())
        assert clean_ratio > 4.0

        zq = F.normalize(torch.randn((40, 16), device=device), dim=1)
        pq = F.softmax(torch.randn((40, 17), device=device), dim=1)
        *_, st_fp = bank.solve_hmi_ot(
            zq, pq, T_g=0.05, tau_sem=0.07, alpha=1.75, rho_ot=0.88,
            max_iters=50, proj_tol=1e-7, use_window=False, override_rho_cls=0.88,
        )
        assert st_fp["stationarity_res"] < 1e-5

        proj = build_residual_mlp_projector(16, 32, 16).to(device)
        h_l = torch.randn((5, 16), device=device, requires_grad=True)
        h_u = torch.randn((20, 16), device=device, requires_grad=True)
        h_in = torch.cat((h_l, h_u), dim=0)
        z_out = h_in + proj(h_in)
        yl = torch.arange(5, device=device) % 17
        Qu, q_u, _, _, _, _, _, w_ega, gam_u, cc, ua, _ = bank.solve_hmi_ot(
            zq[:20], pq[:20], T_g=0.05, tau_sem=0.07, alpha=1.75, use_window=False,
        )
        wl = torch.exp(-1.75 * ua[:5])
        loss_e, loss_l, loss_u, _, _ = balanced_single_space_ega_kl_loss(
            z_out, bank.z, yl, bank.y, cc, Qu, q_u, gam_u, wl, w_ega, num_classes=17, temp=0.12,
        )
        loss_e.backward()
        assert torch.isfinite(h_l.grad).all() and h_l.grad.count_nonzero() > 0
        assert torch.isfinite(h_u.grad).all() and h_u.grad.count_nonzero() > 0
        assert all(torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0 for p in proj.parameters() if p.ndim >= 2)

        # Unit test dual-adaptive soft-core EGA-KL + separate z_rel bank state round-trip
        bank.z_rel.copy_(F.normalize(bank.z + 0.05 * torch.randn_like(bank.z), dim=1))
        sd_rt = bank.state_dict()
        bank_rt = SingleSpaceHMIOTBank(n_l=34, dim=16, num_classes=17, momentum=0.4, u_queue_size=16, device=device)
        bank_rt.load_state_dict(sd_rt)
        assert torch.equal(bank_rt.z, bank.z) and torch.equal(bank_rt.z_rel, bank.z_rel)

        proj_s = build_residual_mlp_projector(16, 32, 16).to(device)
        h_l2 = torch.randn((5, 16), device=device, requires_grad=True)
        h_u2 = torch.randn((20, 16), device=device, requires_grad=True)
        h_in2 = torch.cat((h_l2, h_u2), dim=0)
        dz2 = proj_s(h_in2)
        scale2 = torch.clamp(0.25 * h_in2.norm(dim=1, keepdim=True).clamp_min(1e-6) / (dz2.norm(dim=1, keepdim=True) + 1e-6), max=1.0)
        z_out2 = h_in2 + dz2 * scale2
        q_amb = torch.full((20, 17), 0.10 / 15.0, device=device)
        q_amb[:, 0] = 0.55
        q_amb[:, 1] = 0.35
        gam_one = torch.ones((20,), device=device)
        loss_as, loss_as_l, loss_as_u, _, P_tgt_as = adaptive_soft_core_ega_kl_loss(
            z_out2, bank.z_rel, bank.z, yl, bank.y, cc, Qu, q_amb, gam_one, wl, w_ega, num_classes=17, temp=0.12,
        )
        cls1_mass = float(P_tgt_as[5:, bank.y == 1].sum(dim=1).mean().item())
        assert abs(cls1_mass - 0.35) < 1e-4, f"Soft core must preserve runner-up mass 0.35, got {cls1_mass}"
        gam_zero = torch.zeros((20,), device=device)
        _, _, _, _, P_tgt_zero = adaptive_soft_core_ega_kl_loss(
            z_out2.detach(), bank.z_rel, bank.z, yl, bank.y, cc, Qu, q_amb, gam_zero, wl, w_ega, num_classes=17, temp=0.12,
        )
        assert float((P_tgt_zero[5:] - Qu).abs().max().item()) < 1e-5, "gamma=0 must recover pure Q_u"
        loss_as.backward()
        assert torch.isfinite(h_l2.grad).all() and h_l2.grad.count_nonzero() > 0
        assert torch.isfinite(h_u2.grad).all() and h_u2.grad.count_nonzero() > 0
        assert all(torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0 for p in proj_s.parameters() if p.ndim >= 2)

    return dict(
        status="PASS",
        linear_peer_cos_max_diff=peer_diff,
        clean_to_noisy_ratio=round(clean_ratio, 3),
        balanced_ega_l_vs_u=[round(float(loss_l.item()), 4), round(float(loss_u.item()), 4)],
        adaptive_soft_ega_l_vs_u=[round(float(loss_as_l.item()), 4), round(float(loss_as_u.item()), 4)],
        soft_core_runnerup_mass=round(cls1_mass, 4),
    )
