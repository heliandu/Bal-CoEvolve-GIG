"""Consensus Cross-View Spherical Contrastive Learning on f32 (Module 2 on top of frozen Clean Dual-Scale OT).

Single principled metric-manifold mechanism with zero extra inference parameters and zero classifier
head distortion:
- Operates directly on L2-normalized projected features f32 = model.fusion_projector(h80) (strictly
  first-project-then-loss, zero extra parameters, zero gradient into classifier/consistency/aux heads).
- Combines ground-truth labeled pulses (weighted by Module 1's clean-anchor reliability r_l) with
  dual-consensus unlabeled pulses where teacher prediction and Module 1 OT prediction agree
  (weighted by pi_u * max(q_star)).
- Minimizes reliability-weighted Cross-View Supervised Contrastive loss on the unit hypersphere S^31
  across student strong views and teacher weak views, pulling noisy and clean same-class features
  together while directly enforcing angular separation between confusable modulation classes.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def consensus_cross_view_supcon_loss(
    f_s: torch.Tensor,
    f_t: torch.Tensor,
    y_l: torch.Tensor,
    p_u: torch.Tensor,
    q_star: torch.Tensor,
    r_l: torch.Tensor,
    pi_u: torch.Tensor,
    *,
    temp: float = 0.15,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute reliability-weighted Consensus Cross-View SupCon loss on f32."""
    n_l = int(len(y_l))
    n_u = int(len(q_star))
    if len(f_s) != n_l + n_u or len(f_t) != n_l + n_u:
        raise ValueError(f"Batch mismatch: f_s={f_s.shape}, f_t={f_t.shape}, n_l={n_l}, n_u={n_u}")

    with torch.no_grad():
        y_p = p_u.detach().argmax(dim=1)
        q_max, y_q = q_star.detach().max(dim=1)
        con_mask = y_p == y_q
        w_l = r_l.detach().float().clamp(0.0, 1.0)
        w_u_all = (pi_u.detach().float() * q_max.float()).clamp(0.0, 1.0)

    if bool(con_mask.any().item()):
        u_idx = torch.nonzero(con_mask, as_tuple=False).squeeze(1) + n_l
        idx = torch.cat((torch.arange(n_l, device=f_s.device), u_idx), dim=0)
        y = torch.cat((y_l, y_q[con_mask]), dim=0)
        w = torch.cat((w_l, w_u_all[con_mask]), dim=0)
    else:
        idx = torch.arange(n_l, device=f_s.device)
        y = y_l
        w = w_l

    keep = w > 1e-4
    if int(keep.sum().item()) < 2:
        zero = f_s.sum() * 0.0
        return zero, dict(
            sc_con_frac=con_mask.float().mean(),
            sc_active=keep.float().sum(),
            sc_pos_cos=zero.detach(),
            sc_neg_cos=zero.detach(),
        )

    idx = idx[keep]
    y = y[keep]
    w = w[keep]

    zq = F.normalize(f_s[idx].float(), dim=1)
    zk = F.normalize(f_t[idx].detach().float(), dim=1)
    n = int(len(zq))

    all_k = torch.cat((zq, zk), dim=0)
    all_y = torch.cat((y, y), dim=0)
    all_w = torch.cat((w, w), dim=0)

    sim = zq @ all_k.T
    logits = sim / float(temp)
    self_mask = torch.zeros((n, 2 * n), dtype=torch.bool, device=zq.device)
    self_mask[torch.arange(n, device=zq.device), torch.arange(n, device=zq.device)] = True
    logits = logits.masked_fill(self_mask, -1e4)

    pos_mask = (y[:, None] == all_y[None, :]) & (~self_mask)
    pos_w = pos_mask.float() * all_w[None, :]
    row_w_sum = pos_w.sum(dim=1)
    valid = row_w_sum > 1e-6

    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    mean_log_pos = (log_prob[valid] * pos_w[valid]).sum(dim=1) / row_w_sum[valid]
    qv = w[valid]
    loss = -(mean_log_pos * qv).sum() / qv.sum().clamp_min(1e-6)

    with torch.no_grad():
        neg_mask = (~pos_mask) & (~self_mask)
        pos_cos = sim.detach()[pos_mask].mean() if pos_mask.any() else torch.tensor(0.0, device=zq.device)
        neg_cos = sim.detach()[neg_mask].mean() if neg_mask.any() else torch.tensor(0.0, device=zq.device)
        stats = dict(
            sc_con_frac=con_mask.float().mean(),
            sc_active=torch.tensor(float(n), device=zq.device),
            sc_pos_cos=pos_cos,
            sc_neg_cos=neg_cos,
        )
    return loss, stats


def check_manifold_supcon(device: torch.device | str = "cpu") -> str:
    """Self-test verifying finite non-zero gradients into f_s and zero leakage elsewhere."""
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(20261130)
    n_l, n_u, c = 12, 20, 17
    b = n_l + n_u
    f_s = torch.randn((b, 32), device=dev, generator=g, requires_grad=True)
    f_t = torch.randn((b, 32), device=dev, generator=g, requires_grad=True)
    y_l = torch.arange(n_l, device=dev) % c
    logits_u = torch.randn((n_u, c), device=dev, generator=g)
    p_u = F.softmax(logits_u, dim=1).requires_grad_(True)
    q_star = F.softmax(logits_u + 0.1 * torch.randn((n_u, c), device=dev, generator=g), dim=1).requires_grad_(True)
    r_l = torch.full((n_l,), 0.85, device=dev, requires_grad=True)
    pi_u = torch.full((n_u,), 0.75, device=dev, requires_grad=True)

    loss, stats = consensus_cross_view_supcon_loss(f_s, f_t, y_l, p_u, q_star, r_l, pi_u, temp=0.15)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert all(torch.isfinite(v) for v in stats.values())

    g_fs = torch.autograd.grad(loss, f_s, retain_graph=True)[0]
    assert torch.isfinite(g_fs).all() and g_fs[:n_l].count_nonzero() > 0 and g_fs[n_l:].count_nonzero() > 0

    for name, t in [("f_t", f_t), ("p_u", p_u), ("q_star", q_star), ("r_l", r_l), ("pi_u", pi_u)]:
        grad = torch.autograd.grad(loss, t, retain_graph=True, allow_unused=True)[0]
        assert grad is None, f"Unexpected gradient leakage into {name}"
    return "PASS"
