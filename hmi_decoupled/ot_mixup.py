"""OT-Guided Confusable-Boundary Manifold MixUp for Semi-Supervised Radar Modulation Recognition.

Pairs each batch pulse in the fused dual-domain feature space h80 with a clean,
high-reliability partner from an OT-revealed competing confusable class, then passes
the interpolated feature through fusion_projector -> classifier to minimize weighted
KL divergence against the linearly interpolated soft targets.
Zero extra parameters at both training and inference.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@torch.no_grad()
def select_ot_boundary_pairs(
    y_l: Tensor,
    q_star: Tensor,
    p_t_l: Tensor,
    r_l_partner: Tensor,
    pi_u: Tensor,
    *,
    num_classes: int = 17,
    guided: bool = True,
    explore: float = 0.10,
    partner_power: float = 2.0,
    class_balanced_partner: bool = False,
    lam_min: float = 0.0,
    gen: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Select cross-class partners guided by OT/teacher off-top1 competition & partner reliability.

    When class_balanced_partner=True, partner cleanliness weights r_j^beta are normalized
    within each dominant class so class selection strictly follows OT competition affinity
    without biasing toward high-confidence classes (hierarchical class-first sampling).
    When lam_min > 0 (e.g. 0.75), samples lambda ~ Uniform(lam_min, 1.0) for asymmetric
    local-boundary interpolation preventing manifold intrusion; otherwise Beta(2, 2).
    """
    if not 0.0 <= explore <= 1.0:
        raise ValueError(f"explore must be in [0, 1], got {explore}")
    if partner_power < 0.0:
        raise ValueError(f"partner_power must be non-negative, got {partner_power}")
    if not 0.0 <= lam_min < 1.0:
        raise ValueError(f"lam_min must be in [0, 1), got {lam_min}")

    n_l = len(y_l)
    n_u = len(q_star)
    b = n_l + n_u
    device = q_star.device

    c1_u = q_star.argmax(dim=1)
    c1 = torch.cat((y_l.long(), c1_u.long()), dim=0)
    r_partner = torch.cat(
        (r_l_partner.float().clamp(0.0, 1.0), pi_u.float().clamp(0.0, 1.0)),
        dim=0,
    )

    # Off-top1 competition distribution over classes c != c1[i]
    prob_all = torch.cat((p_t_l.float(), q_star.float()), dim=0).clamp_min(0.0)
    comp_cls = prob_all.clone()
    comp_cls.scatter_(1, c1.unsqueeze(1), 0.0)
    comp_sum = comp_cls.sum(dim=1, keepdim=True)
    uniform_other = (1.0 - F.one_hot(c1, num_classes).float()) / float(max(num_classes - 1, 1))
    comp_norm = torch.where(comp_sum > 1e-8, comp_cls / comp_sum.clamp_min(1e-8), uniform_other)
    c2 = comp_norm.argmax(dim=1)

    diff_cls = (c1[:, None] != c1[None, :]).float()
    not_self = 1.0 - torch.eye(b, device=device, dtype=torch.float32)

    if guided:
        cls_aff = (1.0 - float(explore)) * comp_norm + float(explore) * uniform_other
        pair_aff = cls_aff.gather(1, c1[None, :].expand(b, b))
        rel_w = r_partner.clamp_min(1e-4).pow(float(partner_power))
        if class_balanced_partner:
            cls_rel_sums = torch.zeros((num_classes,), device=device, dtype=torch.float32)
            cls_rel_sums.index_add_(0, c1, rel_w)
            rel_w = rel_w / cls_rel_sums[c1].clamp_min(1e-12)
        weights = diff_cls * not_self * pair_aff * rel_w[None, :]
    else:
        weights = diff_cls * not_self

    # Safe fallback if a tiny synthetic batch contains only one class
    row_sums = weights.sum(dim=1, keepdim=True)
    fallback = not_self
    weights = torch.where(row_sums > 1e-12, weights, fallback)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)

    partner_idx = torch.multinomial(weights, num_samples=1, generator=gen).squeeze(1)

    if float(lam_min) > 0.0:
        u1 = torch.rand((b, 1), device=device, dtype=torch.float32, generator=gen)
        lam = float(lam_min) + (1.0 - float(lam_min)) * u1
    else:
        # Exact Beta(2, 2) via median of 3 i.i.d. Uniform(0, 1) draws on the same CUDA generator
        u3 = torch.rand((b, 3), device=device, dtype=torch.float32, generator=gen)
        lam = u3.median(dim=1).values.unsqueeze(1)

    stats = dict(
        mix_cross_cls=(c1[partner_idx] != c1).float().mean(),
        mix_top2_hit=(c1[partner_idx] == c2).float().mean(),
        mix_partner_rel=r_partner[partner_idx].mean(),
        mix_lam_mean=lam.mean(),
    )
    return partner_idx, lam, c1, stats


def ot_manifold_mixup_loss(
    h80_s: Tensor,
    fusion_projector: nn.Module,
    classifier: nn.Module,
    y_l: Tensor,
    q_star: Tensor,
    p_t_l: Tensor,
    r_l_partner: Tensor,
    pi_u: Tensor,
    *,
    num_classes: int = 17,
    label_smoothing: float = 0.02,
    guided: bool = True,
    explore: float = 0.10,
    partner_power: float = 2.0,
    class_balanced_partner: bool = False,
    lam_min: float = 0.0,
    gen: torch.Generator | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute weighted KL divergence on OT-guided boundary-mixed fused features."""
    n_l = len(y_l)
    n_u = len(q_star)
    if len(h80_s) != n_l + n_u:
        raise ValueError(f"Batch mismatch: h80_s={len(h80_s)} vs n_l+n_u={n_l + n_u}")

    with torch.no_grad():
        partner_idx, lam, _c1, stats = select_ot_boundary_pairs(
            y_l,
            q_star,
            p_t_l,
            r_l_partner,
            pi_u,
            num_classes=num_classes,
            guided=guided,
            explore=explore,
            partner_power=partner_power,
            class_balanced_partner=class_balanced_partner,
            lam_min=lam_min,
            gen=gen,
        )
        ls = float(label_smoothing)
        y_l_soft = F.one_hot(y_l.long(), num_classes).float() * (1.0 - ls) + ls / float(num_classes)
        y_all = torch.cat((y_l_soft, q_star.detach().float()), dim=0)
        y_mix = lam * y_all + (1.0 - lam) * y_all[partner_idx]
        y_mix = y_mix / y_mix.sum(dim=1, keepdim=True).clamp_min(1e-12)

        # Target reliability: ground-truth labels = 1.0, OT soft labels = pi_u
        w_tgt = torch.cat(
            (torch.ones((n_l,), device=h80_s.device, dtype=torch.float32), pi_u.detach().float().clamp(0.0, 1.0)),
            dim=0,
        )
        w_mix = (lam.squeeze(1) * w_tgt + (1.0 - lam.squeeze(1)) * w_tgt[partner_idx]).clamp(0.0, 1.0)
        log_y_mix = torch.log(y_mix.clamp_min(1e-12))

    # Manifold interpolation in h80 -> explicit projection through fusion_projector -> classifier
    h_mix = lam * h80_s.float() + (1.0 - lam) * h80_s.float()[partner_idx]
    f32_mix = fusion_projector(h_mix)
    logits_mix = classifier(f32_mix)
    log_p_mix = F.log_softmax(logits_mix.float(), dim=1)

    kl_mix = (y_mix * (log_y_mix - log_p_mix)).sum(dim=1)
    loss = (kl_mix * w_mix).sum() / w_mix.sum().clamp_min(1e-6)

    with torch.no_grad():
        stats["mix_weight_mean"] = w_mix.mean()
        stats["mix_kl_raw"] = kl_mix.mean()
    return loss, stats


def check_ot_mixup(device: str = "cpu") -> dict:
    """Unit tests verifying OT competition guidance, partner cleanliness, KL identity, and gradient paths."""
    gen = torch.Generator(device=device).manual_seed(20261218)
    c = 5
    # 10 labeled (2 per class: first clean r=0.95, second noisy r=0.15) + 10 unlabeled
    y_l = torch.arange(c, device=device).repeat_interleave(2)
    r_l = torch.tensor([0.95, 0.15] * c, device=device)
    p_t_l = F.one_hot(y_l, c).float() * 0.70 + F.one_hot((y_l + 1) % c, c).float() * 0.25 + 0.05 / c
    p_t_l = p_t_l / p_t_l.sum(dim=1, keepdim=True)

    # Unlabeled strongly compete between class k and (k+1)%c
    u_top1 = torch.arange(c, device=device).repeat(2)
    q_star = F.one_hot(u_top1, c).float() * 0.60 + F.one_hot((u_top1 + 1) % c, c).float() * 0.35 + 0.05 / c
    q_star = q_star / q_star.sum(dim=1, keepdim=True)
    pi_u = q_star.max(dim=1).values

    # Check guided pairing concentrates on runner-up class and clean partners
    guided_hits, rand_hits, guided_rel, rand_rel = [], [], [], []
    for _ in range(30):
        idx_g, lam_g, c1_g, st_g = select_ot_boundary_pairs(
            y_l, q_star, p_t_l, r_l, pi_u, num_classes=c, guided=True, explore=0.10, partner_power=2.0, gen=gen
        )
        assert float(st_g["mix_cross_cls"].item()) == 1.0
        assert (idx_g != torch.arange(len(c1_g), device=device)).all()
        assert float(lam_g.min().item()) >= 0.0 and float(lam_g.max().item()) <= 1.0
        guided_hits.append(float(st_g["mix_top2_hit"].item()))
        guided_rel.append(float(st_g["mix_partner_rel"].item()))

        idx_r, _, _, st_r = select_ot_boundary_pairs(
            y_l, q_star, p_t_l, r_l, pi_u, num_classes=c, guided=False, gen=gen
        )
        assert float(st_r["mix_cross_cls"].item()) == 1.0
        rand_hits.append(float(st_r["mix_top2_hit"].item()))
        rand_rel.append(float(st_r["mix_partner_rel"].item()))

    g_hit_m = sum(guided_hits) / len(guided_hits)
    r_hit_m = sum(rand_hits) / len(rand_hits)
    g_rel_m = sum(guided_rel) / len(guided_rel)
    r_rel_m = sum(rand_rel) / len(rand_rel)
    assert g_hit_m > 0.70 and g_hit_m > r_hit_m + 0.35, f"Guided top2 hit too low: {g_hit_m} vs {r_hit_m}"
    assert g_rel_m > r_rel_m + 0.08, f"Guided partner cleanliness gain too low: {g_rel_m} vs {r_rel_m}"

    # Check gradient flow through h80 -> fusion_projector -> classifier, zero grad into detached targets
    proj = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8)).to(device)
    cls = nn.Linear(8, c).to(device)
    h80 = torch.randn((20, 16), device=device, generator=gen, requires_grad=True)
    q_req = q_star.clone().requires_grad_(True)
    p_req = p_t_l.clone().requires_grad_(True)
    pi_req = pi_u.clone().requires_grad_(True)
    r_req = r_l.clone().requires_grad_(True)

    loss, stats = ot_manifold_mixup_loss(
        h80, proj, cls, y_l, q_req, p_req, r_req, pi_req,
        num_classes=c, label_smoothing=0.02, guided=True, explore=0.10, partner_power=2.0,
        class_balanced_partner=True, lam_min=0.75, gen=gen,
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert float(stats["mix_lam_mean"].item()) >= 0.75
    loss.backward()
    assert torch.isfinite(h80.grad).all() and h80.grad.count_nonzero() > 0
    assert all(torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0 for p in proj.parameters() if p.ndim >= 2)
    assert torch.isfinite(cls.weight.grad).all() and cls.weight.grad.count_nonzero() > 0
    assert all(t.grad is None for t in (q_req, p_req, pi_req, r_req))

    # Verify hierarchical class-balanced partner selection removes weak-vs-strong class bias
    # Class 0 queries have equal competition (0.50 / 0.50) between weak class 1 (2 samples, r=0.20)
    # and strong class 2 (6 samples, r=0.95). Under class_balanced_partner=True, class 1 should get ~50%.
    y_bal = torch.tensor([0, 0, 1, 1, 2, 2, 2, 2, 2, 2], device=device)
    r_bal = torch.tensor([0.80, 0.80, 0.20, 0.05, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95], device=device)
    p_bal = torch.zeros((10, 3), device=device)
    p_bal[:2] = torch.tensor([0.50, 0.25, 0.25], device=device)
    p_bal[2:4] = torch.tensor([0.25, 0.50, 0.25], device=device)
    p_bal[4:] = torch.tensor([0.25, 0.25, 0.50], device=device)
    q_empty = torch.zeros((0, 3), device=device)
    pi_empty = torch.zeros((0,), device=device)
    c1_hits = 0
    total_q = 0
    for _ in range(200):
        idx_b, lam_b, c1_b, _ = select_ot_boundary_pairs(
            y_bal, q_empty, p_bal, r_bal, pi_empty,
            num_classes=3, guided=True, explore=0.0, partner_power=2.0,
            class_balanced_partner=True, lam_min=0.75, gen=gen,
        )
        assert float(lam_b.min().item()) >= 0.75 and float(lam_b.max().item()) <= 1.0
        c1_hits += int((c1_b[idx_b[:2]] == 1).sum().item())
        total_q += 2
    weak_cls_share = c1_hits / float(total_q)
    assert 0.40 <= weak_cls_share <= 0.60, f"Class-balanced partner biased against weak class: {weak_cls_share}"

    return dict(
        status="PASS",
        guided_top2_hit=round(g_hit_m, 3),
        random_top2_hit=round(r_hit_m, 3),
        guided_partner_rel=round(g_rel_m, 3),
        random_partner_rel=round(r_rel_m, 3),
        weak_cls_partner_share=round(weak_cls_share, 3),
        kl_raw=round(float(stats["mix_kl_raw"].item()), 4),
    )
