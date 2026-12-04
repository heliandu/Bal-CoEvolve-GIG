"""Semi-Relaxed Uncertainty-Cost Unidirectional Optimal Transport Anchor Bank (V_l -> V_u).

Replaces BOTH Top-K Softmax graph AND external Distribution Alignment (DA) with zero extra parameters.
"""
import math

import torch
from torch.nn import functional as F

from .config import FUSED_DIM, NUM_CLASSES


def norm_entropy(p: torch.Tensor) -> torch.Tensor:
    """Normalized predictive entropy u(x) = H(p) / log(C) in [0, 1]."""
    p_c = p.float().clamp_min(1e-12)
    return (-(p_c * torch.log(p_c)).sum(dim=1) / math.log(NUM_CLASSES)).clamp(0.0, 1.0)


class UncertaintyCostOTAnchorBank:
    """Stores all 1,122 true-labeled anchors (z_a, y_a, u_a) + a FIFO window of recent
    unlabeled EMA features (M_q=415) for statistically stable semi-relaxed Sinkhorn OT.
    """

    def __init__(self, n_l: int = 1122, dim: int = FUSED_DIM, momentum: float = 0.50,
                 u_queue_size: int = 415, device: str = "cuda"):
        self.n_l = int(n_l)
        self.dim = int(dim)
        self.momentum = float(momentum)
        self.u_queue_size = int(u_queue_size)
        self.device = device

        self.z = torch.zeros((self.n_l, self.dim), device=device, dtype=torch.float32)
        self.u = torch.full((self.n_l,), 0.5, device=device, dtype=torch.float32)
        self.y = torch.zeros((self.n_l,), device=device, dtype=torch.long)
        self.y_oh = torch.zeros((self.n_l, NUM_CLASSES), device=device, dtype=torch.float32)

        self.u_queue = torch.zeros((self.u_queue_size, self.dim), device=device, dtype=torch.float32)
        self.u_ptr = 0
        self.u_filled = 0

    @torch.inference_mode()
    def init_from_labeled(self, teacher, adapter, forward_fn):
        was_training = teacher.training
        teacher.eval()
        zs, us = [], []
        xl_all = adapter.x[adapter.lrows_gpu]
        for start in range(0, len(xl_all), 256):
            out = forward_fn(teacher, xl_all[start : start + 256])
            zs.append(F.normalize(out["h80"].float(), dim=1))
            us.append(norm_entropy(out["fusion"].softmax(dim=1)))
        self.z.copy_(torch.cat(zs, dim=0))
        self.u.copy_(torch.cat(us, dim=0))
        self.y.copy_(adapter.y_l)
        self.y_oh.copy_(F.one_hot(self.y, NUM_CLASSES).float())
        self.u_queue.zero_()
        self.u_ptr = 0
        self.u_filled = 0
        if was_training:
            teacher.train()

    @torch.no_grad()
    def update_labeled(self, lidx, z_new, u_new):
        m = self.momentum
        zn = F.normalize(z_new.detach().float(), dim=1)
        self.z[lidx] = F.normalize(m * self.z[lidx] + (1.0 - m) * zn, dim=1)
        self.u[lidx] = (m * self.u[lidx] + (1.0 - m) * u_new.detach().float()).clamp(0.0, 1.0)

    @torch.no_grad()
    def enqueue_unlabeled(self, z_u_new):
        zn = F.normalize(z_u_new.detach().float(), dim=1)
        n = len(zn)
        cap = self.u_queue_size
        if n >= cap:
            self.u_queue.copy_(zn[-cap:])
            self.u_ptr = 0
            self.u_filled = cap
            return
        end = self.u_ptr + n
        if end <= cap:
            self.u_queue[self.u_ptr : end].copy_(zn)
        else:
            first = cap - self.u_ptr
            self.u_queue[self.u_ptr :].copy_(zn[:first])
            self.u_queue[: n - first].copy_(zn[first:])
        self.u_ptr = end % cap
        self.u_filled = min(cap, self.u_filled + n)

    @torch.no_grad()
    def anchor_capacity_log_marginal(self, alpha: float = 2.50):
        """Within-class uncertainty-weighted class-balanced anchor prior marginal c_a:
        sum_{a in class c} c_a == 1 / C exactly; clean anchors get higher capacity than noisy anchors.
        """
        raw_cap = torch.exp(-float(alpha) * self.u.float())
        cls_sum = torch.zeros((NUM_CLASSES,), device=self.z.device, dtype=torch.float32)
        cls_sum.scatter_add_(0, self.y, raw_cap)
        c_a = (raw_cap / cls_sum[self.y].clamp_min(1e-12)) / float(NUM_CLASSES)
        return torch.log(c_a.clamp_min(1e-12)), c_a

    @torch.no_grad()
    def solve_ucot(
        self,
        z_u_batch: torch.Tensor,
        T_g: float = 0.10,
        alpha: float = 2.50,
        rho_ot: float = 0.75,
        n_iters: int = 6,
        topk: int = 32,
        use_window: bool = True,
    ):
        """Semi-Relaxed Uncertainty-Cost Unidirectional Optimal Transport (V_l -> V_u).

        Solves:
          min_{P >= 0, P 1 = r} <P, 1 - S> + T_g KL(P || r c^T) + lambda_col KL(P^T 1 || c)
        where rho_ot = lambda_col / (lambda_col + T_g) in [0, 1].
        """
        b_u = len(z_u_batch)
        if use_window and self.u_filled > 0:
            z_q = torch.cat((z_u_batch, self.u_queue[: self.u_filled]), dim=0)
        else:
            z_q = z_u_batch
        m = len(z_q)

        log_c, _ = self.anchor_capacity_log_marginal(alpha=alpha)
        log_k = (z_q @ self.z.T) / float(T_g)
        log_v = torch.zeros((self.n_l,), device=self.z.device, dtype=torch.float32)
        log_m = math.log(float(m))

        for _ in range(int(n_iters)):
            log_u = -log_m - torch.logsumexp(log_k + (log_v + log_c).unsqueeze(0), dim=1)
            log_col = torch.logsumexp(log_k + log_u.unsqueeze(1), dim=0)
            log_v = -float(rho_ot) * log_col

        log_a_batch = log_k[:b_u] + (log_v + log_c).unsqueeze(0)
        k_eff = min(int(topk), self.n_l)
        top_v, top_idx = log_a_batch.topk(k_eff, dim=1)
        top_w = F.softmax(top_v, dim=1)
        q_g = (top_w.unsqueeze(-1) * self.y_oh[top_idx]).sum(dim=1)
        pi = q_g.max(dim=1).values

        log_p_col = log_v + log_c + log_col
        col_mass = torch.exp(log_p_col)
        cls_mass = torch.zeros((NUM_CLASSES,), device=self.z.device, dtype=torch.float32)
        cls_mass.scatter_add_(0, self.y, col_mass)
        ot_stats = dict(
            log_v_std=float(log_v.std().item()),
            cls_mass_min=float(cls_mass.min().item()),
            cls_mass_max=float(cls_mass.max().item()),
        )
        return top_w, top_idx, q_g, pi, ot_stats

    def state_dict(self):
        return dict(
            z=self.z.cpu(),
            u=self.u.cpu(),
            y=self.y.cpu(),
            u_queue=self.u_queue.cpu(),
            u_ptr=self.u_ptr,
            u_filled=self.u_filled,
        )

    def load_state_dict(self, sd):
        self.z.copy_(sd["z"].to(self.device))
        self.u.copy_(sd["u"].to(self.device))
        self.y.copy_(sd["y"].to(self.device))
        self.y_oh.copy_(F.one_hot(self.y, NUM_CLASSES).float())
        self.u_queue.copy_(sd["u_queue"].to(self.device))
        self.u_ptr = int(sd["u_ptr"])
        self.u_filled = int(sd["u_filled"])


def unit_test_ucot(device: str = "cuda") -> dict:
    """Verifies exact class-balanced marginal, non-cancellation of anchor uncertainty,
    hubness suppression, and state-dict roundtrip.
    """
    torch.manual_seed(20261203)
    bank = UncertaintyCostOTAnchorBank(n_l=34, dim=16, momentum=0.5, u_queue_size=16, device=device)
    z_base = F.normalize(torch.randn((17, 16), device=device), dim=1)
    bank.z[:17].copy_(z_base)
    bank.z[17:].copy_(z_base)
    bank.y.copy_(torch.arange(34, device=device) % NUM_CLASSES)
    bank.y_oh.copy_(F.one_hot(bank.y, NUM_CLASSES).float())
    bank.u[:17].fill_(0.05)
    bank.u[17:].fill_(0.95)

    log_c, c_a = bank.anchor_capacity_log_marginal(alpha=2.5)
    cls_c = torch.zeros((NUM_CLASSES,), device=device)
    cls_c.scatter_add_(0, bank.y, c_a)
    assert torch.allclose(cls_c, torch.full((NUM_CLASSES,), 1.0 / NUM_CLASSES, device=device), atol=1e-6)

    zq = F.normalize(torch.randn((68, 16), device=device), dim=1)
    log_k = (zq @ bank.z.T) / 0.15
    log_v = torch.zeros((34,), device=device)
    for _ in range(20):
        log_u = -math.log(68.0) - torch.logsumexp(log_k + (log_v + log_c).unsqueeze(0), dim=1)
        log_col = torch.logsumexp(log_k + log_u.unsqueeze(1), dim=0)
        log_v = -1.0 * log_col
    col_mass = torch.exp(log_v + log_c + log_col)
    assert torch.allclose(col_mass, c_a, atol=1e-3)
    clean_ratio = float(col_mass[:17].mean().item() / col_mass[17:].mean().item())
    assert clean_ratio > 8.0

    zq_hub = F.normalize(bank.z[0].unsqueeze(0) + 0.05 * torch.randn((68, 16), device=device), dim=1)
    top_w, _, q_g, _, stats = bank.solve_ucot(
        zq_hub, T_g=0.10, alpha=2.5, rho_ot=0.75, n_iters=6, topk=8, use_window=False
    )
    assert torch.allclose(top_w.sum(dim=1), torch.ones(68, device=device), atol=1e-5)
    assert torch.allclose(q_g.sum(dim=1), torch.ones(68, device=device), atol=1e-5)
    assert stats["log_v_std"] > 0.1

    bank.enqueue_unlabeled(zq[:10])
    sd = bank.state_dict()
    bank2 = UncertaintyCostOTAnchorBank(n_l=34, dim=16, momentum=0.5, u_queue_size=16, device=device)
    bank2.load_state_dict(sd)
    assert torch.equal(bank.z, bank2.z) and torch.equal(bank.u_queue, bank2.u_queue) and bank.u_filled == bank2.u_filled
    return dict(status="PASS", clean_to_noisy_mass_ratio=round(clean_ratio, 2), hub_log_v_std=round(stats["log_v_std"], 3))
