"""Unlabeled contrast on the projected EMA view and the labeled anchor bank."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


@torch.no_grad()
def select_pairs(
    q: Tensor, transport: Tensor, teacher_prob: Tensor, labels: Tensor,
    *, tail_mass: float, margin: float, top_k: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Select whole negative classes and, when reliable, individual positive anchors."""
    if not 0 < tail_mass < 1 or not 0 < margin <= 1 or not 0 < top_k <= labels.numel():
        raise ValueError("Invalid contrastive sampling parameters")
    ordered, ids = q.float().sort(dim=1, stable=True)
    tail = ordered.cumsum(1) <= tail_mass
    tail[:, -1] = False
    negative_classes = torch.zeros_like(tail).scatter_(1, ids, tail)
    negatives = negative_classes[:, labels]

    winner = ids[:, -1]
    reliable = (teacher_prob.argmax(1) == winner) & (ordered[:, -1] - ordered[:, -2] >= margin)
    same_class = labels[None, :] == winner[:, None]
    mass, positives = transport.float().masked_fill(~same_class, -1).topk(top_k, dim=1)
    use_extra = reliable & (mass[:, -1] > 0) & negatives.any(1)
    return negatives, positives, use_extra, negative_classes


def ot_contrast_loss(
    student_z: Tensor, teacher_z: Tensor, bank_z: Tensor, labels: Tensor,
    q: Tensor, transport: Tensor, teacher_prob: Tensor, *, multi: bool,
    tail_mass: float, margin: float, top_k: int, temp: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Mean per query. Each positive competes with the same negatives, never other positives."""
    if temp <= 0:
        raise ValueError("Contrast temperature must be positive")
    neg, idx, eligible, neg_classes = select_pairs(
        q, transport, teacher_prob, labels, tail_mass=tail_mass, margin=margin, top_k=top_k,
    )
    z = F.normalize(student_z.float(), dim=1)
    weak = F.normalize(teacher_z.detach().float(), dim=1)
    keys = F.normalize(bank_z.detach().float(), dim=1)
    pos = (z * weak).sum(1, keepdim=True)
    sim = z @ keys.T
    positives = torch.cat((pos, sim.gather(1, idx)), 1) / temp
    # A finite floor also keeps the backward pass defined for an empty negative set.
    masked = (sim / temp).masked_fill(~neg, torch.finfo(sim.dtype).min)
    log_neg = torch.logsumexp(masked, dim=1, keepdim=True)
    per_pos = F.softplus(log_neg - positives)
    active = neg.any(1)
    extra = eligible if multi else torch.zeros_like(eligible)
    per_query = torch.where(extra, per_pos.mean(1), per_pos[:, 0])
    loss = torch.where(active, per_query, 0.0).mean()
    with torch.no_grad():
        stats = dict(
            contrast_active=active.float().mean(),
            contrast_eligible=eligible.float().mean(),
            contrast_multi=extra.float().mean(),
            neg_classes=neg_classes.float().sum(1).mean(),
            neg_mass=(neg_classes * q).sum(1).mean(),
            instance_nce=per_pos[:, 0].mean(),
            class_nce=(per_pos[:, 1:].mean(1) * eligible).sum() / eligible.sum().clamp_min(1),
        )
    return loss, stats


def check_ot_contrast(device: str) -> dict:
    """Exercise high margin, disagreement, low margin, missing negatives and gradient isolation."""
    q = torch.tensor([[.90, .07, .03], [.90, .07, .03], [.51, .46, .03],
                      [.34, .33, .33]], device=device)
    teacher_prob = q.clone()
    teacher_prob[1] = teacher_prob[1].flip(0)
    labels = torch.arange(3, device=device).repeat_interleave(4)
    masses = torch.tensor([.03, .16, .56, .25], device=device)
    transport = (q[:, :, None] * masses).flatten(1)
    cfg = dict(tail_mass=.05, margin=.5, top_k=3)
    neg, idx, eligible, classes = select_pairs(q, transport, teacher_prob, labels, **cfg)
    assert eligible.tolist() == [True, False, False, False]
    assert idx[0].tolist() == [2, 3, 1] and not neg.gather(1, idx).any()
    assert neg.sum(1).tolist() == [4, 4, 4, 0] and (classes * q).sum(1).max() <= .05
    gen = torch.Generator(device=device).manual_seed(123)
    z, t, bank = [torch.randn(n, 8, generator=gen, device=device, requires_grad=True)
                  for n in (4, 4, 12)]
    inputs = (z, t, bank, labels, q.requires_grad_(), transport.requires_grad_(), teacher_prob)
    for multi in (False, True):
        loss, _ = ot_contrast_loss(*inputs, multi=multi, temp=.12, **cfg)
        with torch.no_grad():
            scores = []
            for i in range(3):
                positive = t[i:i+1]
                if multi and i == 0:
                    positive = torch.cat((positive, bank[[2, 3, 1]]))
                for key in positive:
                    candidates = torch.cat((key[None, :], bank[8:]))
                    logits = F.cosine_similarity(z[i:i+1], candidates) / .12
                    scores.append(-logits.log_softmax(0)[0] / len(positive))
            torch.testing.assert_close(loss, torch.stack(scores).sum() / len(q))
        loss.backward()
        assert torch.isfinite(z.grad).all() and z.grad[3].count_nonzero() == 0
        assert (z.grad[:3].norm(dim=1) > 0).all()
        assert all(x.grad is None for x in (t, bank, q, transport))
        z.grad = None
    return dict(status="PASS", empty_tail="skipped", teacher_grad=False, reference_nce="PASS")
