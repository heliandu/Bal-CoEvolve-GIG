"""OT-Guided Soft Multi-Positive Cross-View Contrastive Learning on f32 (Zero Extra Params).

Single principled contrastive learning mechanism on top of frozen CleanDualScaleOTBank:
- Unifies the 1,122 labeled f32 anchors (exact ground-truth one-hot) and a dense 2,048-pulse
  FIFO queue of teacher weak-view unlabeled (f32, q_star) pairs (plus current weak-view batch,
  including exact strong-to-weak self-view positive pairs) into ONE spherical contrastive key bank.
- Defines soft semantic positive affinity directly from Module 1's class-balanced OT posterior:
      A_ij = <q*_i, q*_j>^2,   P_ij = A_ij / sum_k A_ik
  preserving soft dark knowledge between confusable modulation classes while suppressing 16-class
  tail noise across 3,000+ negative keys.
- Strictly unlabeled-only on projected f32 = model.fusion_projector(h80) (first-project-then-loss,
  zero gradient into labeled slice or classifier/consistency/aux heads, zero extra parameters,
  zero token masking, zero extra forward pass).
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from hmi_decoupled.f32_relational import CleanOTWithF32Anchors


class CleanOTWithSoftContrastQueue(CleanOTWithF32Anchors):
    """Subclasses CleanOTWithF32Anchors ONLY to cache teacher weak-view unlabeled (f32, q_star) pairs.

    Does not alter any CleanDualScaleOTBank anchor, uncertainty, OT queue, or solve_clean_ot math.
    """

    def __init__(self, *args, sc_queue_size: int = 2048, f32_dim: int = 32, **kwargs):
        super().__init__(*args, f32_dim=f32_dim, **kwargs)
        self.sc_queue_size = int(sc_queue_size)
        self.sc_f_queue = torch.zeros((self.sc_queue_size, self.f32_dim), device=self.device, dtype=torch.float32)
        self.sc_q_queue = torch.full(
            (self.sc_queue_size, self.num_classes),
            1.0 / float(self.num_classes),
            device=self.device,
            dtype=torch.float32,
        )
        self.sc_ptr = 0
        self.sc_filled = 0

    @torch.inference_mode()
    def init_from_labeled_probed(self, *args, **kwargs) -> None:
        super().init_from_labeled_probed(*args, **kwargs)
        self.sc_f_queue.zero_()
        self.sc_q_queue.fill_(1.0 / float(self.num_classes))
        self.sc_ptr = 0
        self.sc_filled = 0

    @torch.no_grad()
    def enqueue_sc_unlabeled(self, f_u_t: torch.Tensor, q_star: torch.Tensor) -> None:
        fn = F.normalize(f_u_t.detach().float(), dim=1)
        qn = q_star.detach().float()
        n = int(len(fn))
        cap = self.sc_queue_size
        if n == 0 or cap <= 0:
            return
        if n >= cap:
            self.sc_f_queue.copy_(fn[-cap:])
            self.sc_q_queue.copy_(qn[-cap:])
            self.sc_ptr = 0
            self.sc_filled = cap
            return
        end = self.sc_ptr + n
        if end <= cap:
            self.sc_f_queue[self.sc_ptr : end].copy_(fn)
            self.sc_q_queue[self.sc_ptr : end].copy_(qn)
        else:
            first = cap - self.sc_ptr
            self.sc_f_queue[self.sc_ptr :].copy_(fn[:first])
            self.sc_f_queue[: n - first].copy_(fn[first:])
            self.sc_q_queue[self.sc_ptr :].copy_(qn[:first])
            self.sc_q_queue[: n - first].copy_(qn[first:])
        self.sc_ptr = end % cap
        self.sc_filled = min(cap, self.sc_filled + n)

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["sc_f_queue"] = self.sc_f_queue.detach().cpu()
        sd["sc_q_queue"] = self.sc_q_queue.detach().cpu()
        sd["sc_ptr"] = int(self.sc_ptr)
        sd["sc_filled"] = int(self.sc_filled)
        return sd

    def load_state_dict(self, sd: dict) -> None:
        super().load_state_dict(sd)
        fq = sd["sc_f_queue"].to(self.device)
        qq = sd["sc_q_queue"].to(self.device)
        cap = self.sc_queue_size
        filled = min(int(sd["sc_filled"]), len(fq), len(qq), cap)
        self.sc_f_queue.zero_()
        self.sc_q_queue.fill_(1.0 / float(self.num_classes))
        if filled > 0:
            self.sc_f_queue[:filled].copy_(fq[:filled])
            self.sc_q_queue[:filled].copy_(qq[:filled])
        self.sc_filled = filled
        self.sc_ptr = int(sd["sc_ptr"]) % cap if cap > 0 else 0


def soft_ot_contrastive_loss(
    f_s: torch.Tensor,
    n_l: int,
    f_u_t: torch.Tensor,
    q_star: torch.Tensor,
    pi_u: torch.Tensor,
    bank: CleanOTWithSoftContrastQueue,
    *,
    temp_s: float = 0.12,
    aff_power: float = 2.0,
    queue_size: int | None = None,  # accepted for arm-spec parity; controlled on bank init
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute reliability-weighted OT-Guided Soft Multi-Positive Contrastive loss on unlabeled f32."""
    del queue_size
    n_u = int(len(q_star))
    if len(f_s) != int(n_l) + n_u or len(f_u_t) != n_u:
        raise ValueError(f"Batch mismatch: f_s={f_s.shape}, n_l={n_l}, f_u_t={f_u_t.shape}, q_star={q_star.shape}")

    f_u_s = F.normalize(f_s[n_l:].float(), dim=1)
    with torch.no_grad():
        qs = q_star.detach().float().clamp_min(0.0)
        f_anc = F.normalize(bank.f_anc.detach().float(), dim=1)
        q_anc = bank.y_oh.detach().float()
        f_cur = F.normalize(f_u_t.detach().float(), dim=1)

        if bank.sc_filled > 0:
            k_f = torch.cat((f_anc, f_cur, bank.sc_f_queue[: bank.sc_filled].detach()), dim=0)
            k_q = torch.cat((q_anc, qs, bank.sc_q_queue[: bank.sc_filled].detach()), dim=0)
        else:
            k_f = torch.cat((f_anc, f_cur), dim=0)
            k_q = torch.cat((q_anc, qs), dim=0)

        aff = (qs @ k_q.T).clamp_min(0.0).pow(float(aff_power))
        p_ot = aff / aff.sum(dim=1, keepdim=True).clamp_min(1e-12)
        log_p_ot = torch.log(p_ot.clamp_min(1e-12))
        w = pi_u.detach().float().clamp(0.0, 1.0)

    sim_s = f_u_s @ k_f.T
    log_s = F.log_softmax(sim_s / float(temp_s), dim=1)
    kl = (p_ot * (log_p_ot - log_s)).sum(dim=1)
    loss = (kl * w).sum() / float(n_u)

    with torch.no_grad():
        same_top1 = (qs.argmax(dim=1, keepdim=True) == k_q.argmax(dim=1).unsqueeze(0))
        pos_mass = (p_ot * same_top1.float()).sum(dim=1).mean()
        pos_cos = (sim_s.detach() * p_ot).sum(dim=1).mean()
        neg_cos = (sim_s.detach() * (~same_top1).float()).sum(dim=1) / (~same_top1).float().sum(dim=1).clamp_min(1.0)
        stats = dict(
            sot_kl_raw=kl.detach().mean(),
            sot_pos_mass=pos_mass,
            sot_pos_cos=pos_cos,
            sot_neg_cos=neg_cos.mean(),
            sot_ent=-(p_ot * log_p_ot).sum(dim=1).mean(),
        )
    return loss, stats


def check_soft_ot_contrast(device: torch.device | str = "cpu") -> str:
    """Self-test verifying strict unlabeled-only grad into f_s[n_l:], zero leakage, and queue round-trip."""
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(20261219)
    n_l, n_u, n_anc, c = 10, 16, 34, 17
    bank = CleanOTWithSoftContrastQueue(
        n_l=n_anc, dim=80, num_classes=c, u_queue_size=32, sc_queue_size=24, device=str(dev)
    )
    bank.f_anc.copy_(F.normalize(torch.randn((n_anc, 32), device=dev, generator=g), dim=1))
    bank.y.copy_(torch.arange(n_anc, device=dev) % c)
    bank.y_oh.copy_(F.one_hot(bank.y, c).float())
    for _ in range(2):
        bank.enqueue_sc_unlabeled(
            torch.randn((n_u, 32), device=dev, generator=g),
            F.softmax(torch.randn((n_u, c), device=dev, generator=g) * 3.0, dim=1),
        )
    assert bank.sc_filled == 24 and bank.sc_ptr == 8

    f_s = torch.randn((n_l + n_u, 32), device=dev, generator=g, requires_grad=True)
    f_u_t = torch.randn((n_u, 32), device=dev, generator=g, requires_grad=True)
    q_star = F.softmax(torch.randn((n_u, c), device=dev, generator=g) * 3.0, dim=1).requires_grad_(True)
    pi_u = torch.full((n_u,), 0.8, device=dev, requires_grad=True)

    loss, stats = soft_ot_contrastive_loss(f_s, n_l, f_u_t, q_star, pi_u, bank, temp_s=0.12, aff_power=2.0)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert all(torch.isfinite(v) for v in stats.values())

    g_fs = torch.autograd.grad(loss, f_s, retain_graph=True)[0]
    assert g_fs[:n_l].count_nonzero() == 0, "Soft-OT-SupCon must not leak grad into labeled samples!"
    assert torch.isfinite(g_fs[n_l:]).all() and g_fs[n_l:].count_nonzero() > 0, "Unlabeled grad missing!"
    for name, t in (("f_u_t", f_u_t), ("q_star", q_star), ("pi_u", pi_u)):
        grad = torch.autograd.grad(loss, t, retain_graph=True, allow_unused=True)[0]
        assert grad is None, f"Soft-OT-SupCon leaked grad into {name}!"

    sd = bank.state_dict()
    bank2 = CleanOTWithSoftContrastQueue(
        n_l=n_anc, dim=80, num_classes=c, u_queue_size=32, sc_queue_size=24, device=str(dev)
    )
    bank2.load_state_dict(sd)
    assert torch.equal(bank2.f_anc, bank.f_anc)
    assert torch.equal(bank2.sc_f_queue, bank.sc_f_queue) and torch.equal(bank2.sc_q_queue, bank.sc_q_queue)
    assert bank2.sc_ptr == bank.sc_ptr and bank2.sc_filled == bank.sc_filled
    return "PASS"
