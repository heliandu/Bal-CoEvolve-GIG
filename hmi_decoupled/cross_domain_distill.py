"""Cross-Domain Sub-Manifold Distillation (Module 2 on top of frozen Clean Dual-Scale OT).

Single principled mechanism with zero extra inference parameters, zero auxiliary heads, and zero
out-of-manifold synthetic distortion:
- Splits the student's embedded dual-domain token sequence into its two natural physical domain
  sub-manifolds: time-domain IQ tokens E_a ([B, 64, 80]) and time-frequency TFI tokens E_b
  ([B, 128, 80]) using model.embedding(a_s, b_s).
- Passes each domain sub-manifold independently through the shared sequence-length-agnostic
  model.fusion -> mean(1) -> model.fusion_projector -> model.heads["fusion"].classifier path
  (zero BatchNorm, strictly first-project-then-loss, zero gradient into heads["iq"]/heads["tfi"]).
- Distills the full dual-domain clean supervision (smoothed ground-truth y_l for labeled samples,
  Module 1 OT-balanced soft distribution q_star weighted by OT reliability pi_u for unlabeled
  samples) symmetrically into both domain sub-manifolds, curing semi-supervised modality laziness.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _sample_tokens(x: torch.Tensor, keep_ratio: float, gen: torch.Generator | None) -> torch.Tensor:
    """Per-sample random token subsetting preserving true positional/domain embeddings."""
    n, length, dim = x.shape
    k = max(1, min(length, int(round(length * float(keep_ratio)))))
    scores = torch.rand((n, length), device=x.device, dtype=torch.float32, generator=gen)
    idx = scores.topk(k, dim=1, largest=False).indices
    return x.gather(1, idx.unsqueeze(-1).expand(n, k, dim))


def cross_domain_submanifold_distill_loss(
    a_s: torch.Tensor,
    b_s: torch.Tensor,
    model: nn.Module,
    y_l: torch.Tensor,
    q_star: torch.Tensor,
    pi_u: torch.Tensor,
    *,
    num_classes: int = 17,
    label_smoothing: float = 0.05,
    unlabeled_only: bool = False,
    other_keep: float = 0.0,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute symmetric Cross-Domain Sub-Manifold Distillation loss through shared fusion head."""
    n_l = int(len(y_l))
    n_u = int(len(q_star))
    n_all = n_l + n_u
    if len(a_s) != n_all or len(b_s) != n_all:
        raise ValueError(f"Batch mismatch: a_s={a_s.shape}, b_s={b_s.shape}, n_l={n_l}, n_u={n_u}")

    if unlabeled_only:
        a_in = a_s[n_l:]
        b_in = b_s[n_l:]
        q_tgt = q_star.detach().float()
        w_tgt = pi_u.detach().float()
    else:
        a_in = a_s
        b_in = b_s
        y_l_oh = F.one_hot(y_l, int(num_classes)).float()
        ls = float(label_smoothing)
        y_l_soft = (1.0 - ls) * y_l_oh + ls / float(num_classes)
        q_tgt = torch.cat((y_l_soft, q_star.detach().float()), dim=0)
        w_tgt = torch.cat(
            (torch.ones((n_l,), device=a_s.device, dtype=torch.float32), pi_u.detach().float()),
            dim=0,
        )

    n_a = int(a_in.size(1))
    n_b = int(b_in.size(1))
    emb = model.embedding(a_in.float(), b_in.float())
    ea, eb = emb.split((n_a, n_b), dim=1)

    if float(other_keep) > 0.0:
        view_a = torch.cat((ea, _sample_tokens(eb, float(other_keep), gen)), dim=1)
        view_b = torch.cat((_sample_tokens(ea, float(other_keep), gen), eb), dim=1)
    else:
        view_a = ea
        view_b = eb

    fused_a, _, _ = model.fusion(view_a)
    fused_b, _, _ = model.fusion(view_b)
    f32_a = model.fusion_projector(fused_a.mean(dim=1))
    f32_b = model.fusion_projector(fused_b.mean(dim=1))
    cls_head = model.heads["fusion"].classifier
    logits_a = cls_head(f32_a)
    logits_b = cls_head(f32_b)

    ce_a = -(q_tgt * F.log_softmax(logits_a.float(), dim=1)).sum(dim=1)
    ce_b = -(q_tgt * F.log_softmax(logits_b.float(), dim=1)).sum(dim=1)
    loss = 0.5 * ((ce_a + ce_b) * w_tgt).sum() / float(n_all)

    with torch.no_grad():
        pi_sum = pi_u.detach().float().sum().clamp_min(1e-6)
        if unlabeled_only:
            stats = dict(
                cd_ce_a_u=(ce_a.detach() * pi_u.detach().float()).sum() / pi_sum,
                cd_ce_b_u=(ce_b.detach() * pi_u.detach().float()).sum() / pi_sum,
                cd_cos_ab=F.cosine_similarity(f32_a.detach(), f32_b.detach(), dim=1).mean(),
            )
        else:
            stats = dict(
                cd_ce_a_l=ce_a[:n_l].detach().mean(),
                cd_ce_b_l=ce_b[:n_l].detach().mean(),
                cd_ce_a_u=(ce_a[n_l:].detach() * pi_u.detach().float()).sum() / pi_sum,
                cd_ce_b_u=(ce_b[n_l:].detach() * pi_u.detach().float()).sum() / pi_sum,
                cd_cos_ab=F.cosine_similarity(f32_a.detach(), f32_b.detach(), dim=1).mean(),
                cd_acc_a_l=(logits_a[:n_l].detach().argmax(dim=1) == y_l).float().mean(),
                cd_acc_b_l=(logits_b[:n_l].detach().argmax(dim=1) == y_l).float().mean(),
            )
    return loss, stats


def check_cross_domain_distill(device: torch.device | str = "cpu") -> str:
    """Self-test verifying gradients, stop-grad isolation, and zero BN/aux-head leakage."""
    from hmi_decoupled.models import ThreeHeadModel
    from hmi_decoupled.models.backbone import FusionLogits

    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(20261129)
    model = ThreeHeadModel(seed=20261121).to(dev)
    model.heads["fusion"] = FusionLogits(model.heads["fusion"]).to(dev)
    model.train()

    n_l, n_u, c = 6, 10, 17
    b = n_l + n_u
    a_s = torch.randn((b, 64, 80), device=dev, generator=g, requires_grad=True)
    b_s = torch.randn((b, 128, 80), device=dev, generator=g, requires_grad=True)
    y_l = torch.arange(n_l, device=dev) % c
    q_star = F.softmax(torch.randn((n_u, c), device=dev, generator=g), dim=1).requires_grad_(True)
    pi_u = torch.full((n_u,), 0.75, device=dev, requires_grad=True)

    bn_before = [
        m.running_mean.detach().clone()
        for m in model.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]
    loss, stats = cross_domain_submanifold_distill_loss(
        a_s,
        b_s,
        model,
        y_l,
        q_star,
        pi_u,
        num_classes=c,
        label_smoothing=0.05,
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert all(torch.isfinite(v) for v in stats.values())

    bn_after = [
        m.running_mean.detach().clone()
        for m in model.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]
    assert all(torch.equal(x, y) for x, y in zip(bn_before, bn_after)), "CD must not touch any BatchNorm!"

    for name, t in [
        ("a_s", a_s),
        ("b_s", b_s),
        ("emb_proj0", model.embedding.proj[0].weight),
        ("emb_proj1", model.embedding.proj[1].weight),
        ("fusion", model.fusion.fnn[0].weight),
        ("fusion_projector", model.fusion_projector[1].weight),
        ("classifier", model.heads["fusion"].classifier.weight),
    ]:
        grad = torch.autograd.grad(loss, t, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.count_nonzero() > 0, f"Missing grad on {name}"

    for name, t in [
        ("q_star", q_star),
        ("pi_u", pi_u),
        ("consistency", model.heads["fusion"].consistency.weight),
        ("iq_head", model.heads["iq"].weight),
        ("tfi_head", model.heads["tfi"].weight),
    ]:
        grad = torch.autograd.grad(loss, t, retain_graph=True, allow_unused=True)[0]
        assert grad is None, f"Unexpected gradient leakage into {name}"

    # Verify unlabeled_only + other_keep=0.25 mode isolates labeled samples completely
    loss_u, stats_u = cross_domain_submanifold_distill_loss(
        a_s,
        b_s,
        model,
        y_l,
        q_star,
        pi_u,
        num_classes=c,
        label_smoothing=0.05,
        unlabeled_only=True,
        other_keep=0.25,
        gen=g,
    )
    assert torch.isfinite(loss_u) and float(loss_u.item()) > 0.0
    assert all(torch.isfinite(v) for v in stats_u.values())
    ga_u = torch.autograd.grad(loss_u, a_s, retain_graph=True)[0]
    gb_u = torch.autograd.grad(loss_u, b_s, retain_graph=True)[0]
    assert ga_u[:n_l].count_nonzero() == 0 and gb_u[:n_l].count_nonzero() == 0, "Labeled slice leaked grad!"
    assert ga_u[n_l:].count_nonzero() > 0 and gb_u[n_l:].count_nonzero() > 0, "Unlabeled slice missing grad!"
    return "PASS"
