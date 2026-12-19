"""Dual-Domain Feature-Manifold Noise-Drift Extrapolation (Module 2 on top of frozen Clean Dual-Scale OT).

Single principled mechanism with zero extra inference parameters and zero BatchNorm pollution:
- Reuses the already-computed weak-view teacher tokens (a_t, b_t), strong-probe teacher tokens
  (a_probe_l, b_probe_l) for labeled samples, and strong-view student tokens (a_s, b_s) for
  unlabeled samples to measure each pulse's own empirical dual-domain (IQ + TFI) noise-drift vector.
- Extrapolates student dual-domain tokens (a_s, b_s) further along each pulse's empirical noise-drift
  ray with magnitude scaled by reliability (probe reliability r_l for labeled, OT mass pi_u for
  unlabeled) so high-SNR confident pulses traverse deep low-SNR manifold regions while already-noisy
  pulses receive gentle perturbation.
- Passes extrapolated tokens through the shared LayerNorm-only Fusion -> fusion_projector -> classifier
  head (strictly first-project-then-loss, zero extra parameters) and supervises with reliability-weighted
  cross-entropy against clean targets (smoothed y_l for labeled, OT q_star for unlabeled).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def dual_domain_manifold_extrap_loss(
    a_s: torch.Tensor,
    b_s: torch.Tensor,
    a_t: torch.Tensor,
    b_t: torch.Tensor,
    a_probe_l: torch.Tensor,
    b_probe_l: torch.Tensor,
    model: nn.Module,
    y_l: torch.Tensor,
    q_star: torch.Tensor,
    r_l: torch.Tensor,
    pi_u: torch.Tensor,
    *,
    eta_max: float = 2.0,
    num_classes: int = 17,
    label_smoothing: float = 0.05,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Dual-Domain Feature-Manifold Noise-Drift Extrapolation loss."""
    n_l = int(len(y_l))
    n_u = int(len(q_star))
    n_all = n_l + n_u
    if len(a_s) != n_all or len(b_s) != n_all:
        raise ValueError(f"Batch mismatch: a_s={a_s.shape}, b_s={b_s.shape}, n_l={n_l}, n_u={n_u}")
    if a_s.shape != a_t.shape or b_s.shape != b_t.shape:
        raise ValueError("Student/teacher dual-domain token shapes must match")
    if a_probe_l.shape != a_s[:n_l].shape or b_probe_l.shape != b_s[:n_l].shape:
        raise ValueError("Labeled probe dual-domain token shapes must match labeled slice")

    da_l = (a_probe_l.float() - a_t[:n_l].float()).detach()
    db_l = (b_probe_l.float() - b_t[:n_l].float()).detach()
    da_u = (a_s[n_l:].float() - a_t[n_l:].float()).detach()
    db_u = (b_s[n_l:].float() - b_t[n_l:].float()).detach()
    da = torch.cat((da_l, da_u), dim=0)
    db = torch.cat((db_l, db_u), dim=0)

    r_all = torch.cat((r_l.detach().float(), pi_u.detach().float()), dim=0).clamp(0.0, 1.0)
    u = torch.rand((n_all,), device=a_s.device, dtype=torch.float32, generator=gen)
    eta = float(eta_max) * u * r_all
    eta_view = eta[:, None, None]

    a_ext = a_s.float() + eta_view * da
    b_ext = b_s.float() + eta_view * db

    fused_ext, _, _ = model.fusion(model.embedding(a_ext, b_ext))
    h80_ext = fused_ext.mean(dim=1)
    f32_ext = model.fusion_projector(h80_ext)
    logits_ext = model.heads["fusion"].classifier(f32_ext)

    y_l_oh = F.one_hot(y_l, int(num_classes)).float()
    ls = float(label_smoothing)
    y_l_soft = (1.0 - ls) * y_l_oh + ls / float(num_classes)
    q_all = torch.cat((y_l_soft, q_star.detach().float()), dim=0)
    w_all = torch.cat(
        (torch.ones((n_l,), device=a_s.device, dtype=torch.float32), pi_u.detach().float()),
        dim=0,
    )

    ce_ext = -(q_all * F.log_softmax(logits_ext.float(), dim=1)).sum(dim=1)
    loss = (ce_ext * w_all).sum() / float(n_all)

    with torch.no_grad():
        a_norm = a_s.detach().float().flatten(1).norm(dim=1).clamp_min(1e-6)
        b_norm = b_s.detach().float().flatten(1).norm(dim=1).clamp_min(1e-6)
        drift_ratio_a = (da.flatten(1).norm(dim=1) / a_norm).mean()
        drift_ratio_b = (db.flatten(1).norm(dim=1) / b_norm).mean()
        cos_a_u = F.cosine_similarity(
            a_s[n_l:].detach().float().flatten(1), a_t[n_l:].detach().float().flatten(1), dim=1
        ).mean()
        cos_b_u = F.cosine_similarity(
            b_s[n_l:].detach().float().flatten(1), b_t[n_l:].detach().float().flatten(1), dim=1
        ).mean()
        ce_l_mean = ce_ext[:n_l].detach().mean()
        ce_u_mean = (ce_ext[n_l:].detach() * pi_u.detach().float()).sum() / pi_u.detach().float().sum().clamp_min(1e-6)
        stats = dict(
            mde_eta_mean=eta.mean(),
            mde_drift_ratio_a=drift_ratio_a,
            mde_drift_ratio_b=drift_ratio_b,
            mde_cos_a_u=cos_a_u,
            mde_cos_b_u=cos_b_u,
            mde_ce_l=ce_l_mean,
            mde_ce_u=ce_u_mean,
        )
    return loss, stats


def check_manifold_extrap(device: torch.device | str = "cpu") -> str:
    """Self-test verifying gradients, stop-grad isolation, and zero BN/extra-head leakage."""
    from hmi_decoupled.models import ThreeHeadModel
    from hmi_decoupled.models.backbone import FusionLogits

    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(20261128)
    model = ThreeHeadModel(seed=20261121).to(dev)
    model.heads["fusion"] = FusionLogits(model.heads["fusion"]).to(dev)
    model.train()

    n_l, n_u, c = 6, 10, 17
    b = n_l + n_u
    a_s = torch.randn((b, 64, 80), device=dev, generator=g, requires_grad=True)
    b_s = torch.randn((b, 128, 80), device=dev, generator=g, requires_grad=True)
    a_t = torch.randn((b, 64, 80), device=dev, generator=g, requires_grad=True)
    b_t = torch.randn((b, 128, 80), device=dev, generator=g, requires_grad=True)
    a_probe_l = torch.randn((n_l, 64, 80), device=dev, generator=g, requires_grad=True)
    b_probe_l = torch.randn((n_l, 128, 80), device=dev, generator=g, requires_grad=True)
    y_l = torch.arange(n_l, device=dev) % c
    q_star = F.softmax(torch.randn((n_u, c), device=dev, generator=g), dim=1).requires_grad_(True)
    r_l = torch.full((n_l,), 0.8, device=dev, requires_grad=True)
    pi_u = torch.full((n_u,), 0.7, device=dev, requires_grad=True)

    bn_before = [
        m.running_mean.detach().clone()
        for m in model.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]
    loss, stats = dual_domain_manifold_extrap_loss(
        a_s,
        b_s,
        a_t,
        b_t,
        a_probe_l,
        b_probe_l,
        model,
        y_l,
        q_star,
        r_l,
        pi_u,
        eta_max=2.0,
        num_classes=c,
        label_smoothing=0.05,
        gen=g,
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert all(torch.isfinite(v) for v in stats.values())

    # Zero BN mutation
    bn_after = [
        m.running_mean.detach().clone()
        for m in model.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]
    assert all(torch.equal(x, y) for x, y in zip(bn_before, bn_after)), "MDE must not touch any BatchNorm!"

    # Required non-zero finite gradients
    for name, t in [
        ("a_s", a_s),
        ("b_s", b_s),
        ("embedding", model.embedding.proj[0].weight),
        ("fusion", model.fusion.fnn[0].weight),
        ("fusion_projector", model.fusion_projector[1].weight),
        ("classifier", model.heads["fusion"].classifier.weight),
    ]:
        grad = torch.autograd.grad(loss, t, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.count_nonzero() > 0, f"Missing grad on {name}"

    # Strictly zero gradient on teacher/probe/OT targets and non-classifier heads
    for name, t in [
        ("a_t", a_t),
        ("b_t", b_t),
        ("a_probe_l", a_probe_l),
        ("b_probe_l", b_probe_l),
        ("q_star", q_star),
        ("r_l", r_l),
        ("pi_u", pi_u),
        ("consistency", model.heads["fusion"].consistency.weight),
        ("iq_head", model.heads["iq"].weight),
        ("tfi_head", model.heads["tfi"].weight),
    ]:
        grad = torch.autograd.grad(loss, t, retain_graph=True, allow_unused=True)[0]
        assert grad is None, f"Unexpected gradient leakage into {name}"
    return "PASS"
