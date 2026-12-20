"""Cross-Space Relational Contrastive Distillation (h80 -> f32) over Dense Unlabeled Weak-View Queue.

Single principled distillation + contrastive mechanism on top of frozen CleanDualScaleOTBank:
- Zero micro-innovations, zero heuristic gates/thresholds, zero token masking, zero extra forward pass,
  and zero extra parameters at both training and inference.
- Strictly unlabeled-only (zero gradient into labeled slice f_s[:n_l]), strictly first-project-then-loss
  directly on registered projection output f32 = model.fusion_projector(h80) (zero gradient into
  classifier, consistency, iq, or tfi heads).
- Transfers the richer backbone h80 dense neighborhood geometry (including the exact strong-to-weak
  self-view pair across all SNRs and 2,048+ recent unlabeled weak-view keys) directly into f32 via
  a single sharpened relational KL loss (ReSSL / SEED cross-space distillation):
      P_t = softmax( (h_u_t @ K_h^T) / temp_t )
      S_s = softmax( (f_u_s @ K_f^T) / temp_s )
      L_csrd = mean_i KL( P_t[i] || S_s[i] )
"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from hmi_decoupled.clean_ot import CleanDualScaleOTBank
from hmi_decoupled.f32_relational import CleanOTWithF32Anchors


class CleanOTWithCrossSpaceQueue(CleanOTWithF32Anchors):
    """Subclasses CleanOTWithF32Anchors ONLY to cache a FIFO queue of paired teacher weak-view (h80, f32).

    Preserves f_anc (1,122 labeled f32 anchors) AND adds dense unlabeled (h80, f32) FIFO queue,
    without modifying any CleanDualScaleOTBank state, anchor update, OT queue, or solve_clean_ot math.
    """

    def __init__(self, *args, cs_queue_size: int = 2048, f32_dim: int = 32, **kwargs):
        super().__init__(*args, f32_dim=f32_dim, **kwargs)
        self.cs_queue_size = int(cs_queue_size)
        self.cs_h_queue = torch.zeros((self.cs_queue_size, self.dim), device=self.device, dtype=torch.float32)
        self.cs_f_queue = torch.zeros((self.cs_queue_size, self.f32_dim), device=self.device, dtype=torch.float32)
        self.cs_q_queue = torch.full(
            (self.cs_queue_size, self.num_classes),
            1.0 / float(self.num_classes),
            device=self.device,
            dtype=torch.float32,
        )
        self.cs_ptr = 0
        self.cs_filled = 0

    @torch.inference_mode()
    def init_from_labeled_probed(self, *args, **kwargs) -> None:
        super().init_from_labeled_probed(*args, **kwargs)
        self.cs_h_queue.zero_()
        self.cs_f_queue.zero_()
        self.cs_q_queue.fill_(1.0 / float(self.num_classes))
        self.cs_ptr = 0
        self.cs_filled = 0

    @torch.no_grad()
    def enqueue_cs_unlabeled(
        self,
        h_u_t: torch.Tensor,
        f_u_t: torch.Tensor,
        q_u_t: torch.Tensor | None = None,
    ) -> None:
        hn = F.normalize(h_u_t.detach().float(), dim=1)
        fn = F.normalize(f_u_t.detach().float(), dim=1)
        qn = (
            q_u_t.detach().float()
            if q_u_t is not None
            else torch.full((len(hn), self.num_classes), 1.0 / float(self.num_classes), device=hn.device, dtype=torch.float32)
        )
        n = int(len(hn))
        cap = self.cs_queue_size
        if n == 0 or cap <= 0:
            return
        if n >= cap:
            self.cs_h_queue.copy_(hn[-cap:])
            self.cs_f_queue.copy_(fn[-cap:])
            self.cs_q_queue.copy_(qn[-cap:])
            self.cs_ptr = 0
            self.cs_filled = cap
            return
        end = self.cs_ptr + n
        if end <= cap:
            self.cs_h_queue[self.cs_ptr : end].copy_(hn)
            self.cs_f_queue[self.cs_ptr : end].copy_(fn)
            self.cs_q_queue[self.cs_ptr : end].copy_(qn)
        else:
            first = cap - self.cs_ptr
            self.cs_h_queue[self.cs_ptr :].copy_(hn[:first])
            self.cs_h_queue[: n - first].copy_(hn[first:])
            self.cs_f_queue[self.cs_ptr :].copy_(fn[:first])
            self.cs_f_queue[: n - first].copy_(fn[first:])
            self.cs_q_queue[self.cs_ptr :].copy_(qn[:first])
            self.cs_q_queue[: n - first].copy_(qn[first:])
        self.cs_ptr = end % cap
        self.cs_filled = min(cap, self.cs_filled + n)

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["cs_h_queue"] = self.cs_h_queue.detach().cpu()
        sd["cs_f_queue"] = self.cs_f_queue.detach().cpu()
        sd["cs_q_queue"] = self.cs_q_queue.detach().cpu()
        sd["cs_ptr"] = int(self.cs_ptr)
        sd["cs_filled"] = int(self.cs_filled)
        return sd

    def load_state_dict(self, sd: dict) -> None:
        super().load_state_dict(sd)
        hq = sd["cs_h_queue"].to(self.device)
        fq = sd["cs_f_queue"].to(self.device)
        cap = self.cs_queue_size
        filled = min(int(sd["cs_filled"]), len(hq), len(fq), cap)
        self.cs_h_queue.zero_()
        self.cs_f_queue.zero_()
        self.cs_q_queue.fill_(1.0 / float(self.num_classes))
        if filled > 0:
            self.cs_h_queue[:filled].copy_(hq[:filled])
            self.cs_f_queue[:filled].copy_(fq[:filled])
            if "cs_q_queue" in sd:
                qq = sd["cs_q_queue"].to(self.device)
                self.cs_q_queue[:filled].copy_(qq[:filled])
        self.cs_filled = filled
        self.cs_ptr = int(sd["cs_ptr"]) % cap if cap > 0 else 0


def cross_space_relational_distill_loss(
    f_s: torch.Tensor,
    n_l: int,
    h_u_t: torch.Tensor,
    f_u_t: torch.Tensor,
    bank: CleanOTWithCrossSpaceQueue,
    *,
    anc_h80: torch.Tensor | None = None,
    anc_f32: torch.Tensor | None = None,
    Q_u: torch.Tensor | None = None,
    q_star: torch.Tensor | None = None,
    pi_u: torch.Tensor | None = None,
    temp_t: float = 0.07,
    temp_s: float = 0.12,
    use_pi_weight: bool = False,
    pi_power: float = 1.0,
    include_anchors: bool = False,
    avg_anchor_queue: bool = False,
    ot_guided: bool = False,
    aff_power: float = 1.0,
    joint_ot_peer: bool = False,
    peer_gamma: float = 0.50,
    queue_size: int | None = None,  # accepted for arm-spec parity; controlled on bank init
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Cross-Space Relational Contrastive Distillation loss on unlabeled f32.

    When ot_guided=True, forms a SINGLE unified relational distribution over
    [1,122 labeled anchors + current weak batch + FIFO weak queue] modulated by
    Module 1's OT semantic affinity <q*_i, q_k>:
        P_{i,k} = softmax_k( (h_i^T h_k)/temp_t + aff_power * log(<q*_i, q_k> + eps) )
        S_{i,k} = softmax_k( (f_{u,i}^T f_k)/temp_s )
        L_ega   = mean_i w_i * KL(P_i || S_i)
    """
    del queue_size
    n_u = int(len(h_u_t))
    if len(f_s) != int(n_l) + n_u or len(f_u_t) != n_u:
        raise ValueError(f"Batch mismatch: f_s={f_s.shape}, n_l={n_l}, h_u_t={h_u_t.shape}, f_u_t={f_u_t.shape}")

    f_u_s = F.normalize(f_s[n_l:].float(), dim=1)
    if joint_ot_peer:
        if Q_u is None:
            raise ValueError("joint_ot_peer=True requires Q_u")
        with torch.no_grad():
            h_u = F.normalize(h_u_t.detach().float(), dim=1)
            f_u_k = F.normalize(f_u_t.detach().float(), dim=1)
            raw_anc_f = bank.f_anc if anc_f32 is None else anc_f32
            anc_f = F.normalize(raw_anc_f.detach().float(), dim=1)
            n_anc = int(len(anc_f))
            if bank.cs_filled > 0:
                k_h = torch.cat((h_u, bank.cs_h_queue[: bank.cs_filled].detach()), dim=0)
                k_f_peer = torch.cat((f_u_k, bank.cs_f_queue[: bank.cs_filled].detach()), dim=0)
            else:
                k_h = h_u
                k_f_peer = f_u_k

            sim_t = h_u @ k_h.T
            log_p_peer = F.log_softmax(sim_t / float(temp_t), dim=1)
            p_peer = log_p_peer.exp()
            q_anc = Q_u.detach().float()
            g_peer = float(peer_gamma)
            g_anc = 1.0 - g_peer
            p_joint = torch.cat((g_anc * q_anc, g_peer * p_peer), dim=1)
            log_p_joint = torch.cat(
                (
                    math.log(max(g_anc, 1e-12)) + torch.log(q_anc.clamp_min(1e-12)),
                    math.log(max(g_peer, 1e-12)) + log_p_peer,
                ),
                dim=1,
            )
            k_f_all = torch.cat((anc_f, k_f_peer), dim=0)
            if use_pi_weight:
                if pi_u is None:
                    raise ValueError("use_pi_weight=True requires pi_u")
                w = pi_u.detach().float().clamp(0.0, 1.0).pow(float(pi_power))
            else:
                w = torch.ones((n_u,), device=f_s.device, dtype=torch.float32)

        sim_s = f_u_s @ k_f_all.T
        logits_s = sim_s / float(temp_s)
        log_s_joint = F.log_softmax(logits_s, dim=1)
        kl = (p_joint * (log_p_joint - log_s_joint)).sum(dim=1)
        loss = (kl * w).sum() / float(n_u)

        with torch.no_grad():
            self_idx = torch.arange(n_u, device=f_s.device) + n_anc
            s_anc_mass = log_s_joint.detach()[:, :n_anc].exp().sum(dim=1).mean()
            log_s_anc = F.log_softmax(logits_s.detach()[:, :n_anc], dim=1)
            log_s_peer = F.log_softmax(logits_s.detach()[:, n_anc:], dim=1)
            kl_anc_diag = (q_anc * (torch.log(q_anc.clamp_min(1e-12)) - log_s_anc)).sum(dim=1).mean()
            kl_peer_diag = (p_peer * (log_p_peer - log_s_peer)).sum(dim=1).mean()
            stats = dict(
                csrd_kl_raw=kl.detach().mean(),
                csrd_kl_anc=kl_anc_diag,
                csrd_kl_peer=kl_peer_diag,
                csrd_anc_mass=s_anc_mass,
                csrd_self_mass=p_joint[torch.arange(n_u, device=f_s.device), self_idx].mean(),
                csrd_self_cos=(f_u_s.detach() * f_u_k).sum(dim=1).mean(),
            )
        return loss, stats

    if ot_guided:
        if q_star is None:
            raise ValueError("ot_guided=True requires q_star")
        with torch.no_grad():
            h_u = F.normalize(h_u_t.detach().float(), dim=1)
            f_u_k = F.normalize(f_u_t.detach().float(), dim=1)
            qs = q_star.detach().float().clamp_min(0.0)
            raw_anc_h = bank.z if anc_h80 is None else anc_h80
            raw_anc_f = bank.f_anc if anc_f32 is None else anc_f32
            anc_h = F.normalize(raw_anc_h.detach().float(), dim=1)
            anc_f = F.normalize(raw_anc_f.detach().float(), dim=1)
            anc_q = bank.y_oh.detach().float()
            n_anc = int(len(anc_h))
            if bank.cs_filled > 0:
                k_h = torch.cat((anc_h, h_u, bank.cs_h_queue[: bank.cs_filled].detach()), dim=0)
                k_f = torch.cat((anc_f, f_u_k, bank.cs_f_queue[: bank.cs_filled].detach()), dim=0)
                k_q = torch.cat((anc_q, qs, bank.cs_q_queue[: bank.cs_filled].detach()), dim=0)
            else:
                k_h = torch.cat((anc_h, h_u), dim=0)
                k_f = torch.cat((anc_f, f_u_k), dim=0)
                k_q = torch.cat((anc_q, qs), dim=0)

            sim_t = h_u @ k_h.T
            if float(aff_power) != 0.0:
                aff = (qs @ k_q.T).clamp_min(1e-6)
                logits_t = sim_t / float(temp_t) + float(aff_power) * torch.log(aff)
            else:
                logits_t = sim_t / float(temp_t)
            log_p_t = F.log_softmax(logits_t, dim=1)
            p_t = log_p_t.exp()
            if use_pi_weight:
                if pi_u is None:
                    raise ValueError("use_pi_weight=True requires pi_u")
                w = pi_u.detach().float().clamp(0.0, 1.0).pow(float(pi_power))
            else:
                w = torch.ones((n_u,), device=f_s.device, dtype=torch.float32)

        sim_s = f_u_s @ k_f.T
        log_s_s = F.log_softmax(sim_s / float(temp_s), dim=1)
        kl = (p_t * (log_p_t - log_s_s)).sum(dim=1)
        loss = (kl * w).sum() / float(n_u)

        with torch.no_grad():
            self_idx = torch.arange(n_u, device=f_s.device) + n_anc
            stats = dict(
                csrd_kl_raw=kl.detach().mean(),
                csrd_anc_mass=p_t[:, :n_anc].sum(dim=1).mean(),
                csrd_self_mass=p_t[torch.arange(n_u, device=f_s.device), self_idx].mean(),
                csrd_self_cos=(f_u_s.detach() * f_u_k).sum(dim=1).mean(),
                csrd_ent=-(p_t * log_p_t).sum(dim=1).mean(),
                csrd_top1_agree=(sim_s.detach().argmax(dim=1) == logits_t.argmax(dim=1)).float().mean(),
            )
        return loss, stats

    with torch.no_grad():
        h_u = F.normalize(h_u_t.detach().float(), dim=1)
        f_u_k = F.normalize(f_u_t.detach().float(), dim=1)
        if bank.cs_filled > 0:
            k_h = torch.cat((h_u, bank.cs_h_queue[: bank.cs_filled].detach()), dim=0)
            k_f = torch.cat((f_u_k, bank.cs_f_queue[: bank.cs_filled].detach()), dim=0)
        else:
            k_h = h_u
            k_f = f_u_k

        sim_t = h_u @ k_h.T
        log_p_t = F.log_softmax(sim_t / float(temp_t), dim=1)
        p_t = log_p_t.exp()
        if use_pi_weight:
            if pi_u is None:
                raise ValueError("use_pi_weight=True requires pi_u")
            w = pi_u.detach().float().clamp(0.0, 1.0).pow(float(pi_power))
        else:
            w = torch.ones((n_u,), device=f_s.device, dtype=torch.float32)

    sim_s = f_u_s @ k_f.T
    log_s_s = F.log_softmax(sim_s / float(temp_s), dim=1)
    kl_queue = (p_t * (log_p_t - log_s_s)).sum(dim=1)
    loss_queue = (kl_queue * w).sum() / float(n_u)

    if include_anchors:
        if Q_u is None:
            raise ValueError("include_anchors=True requires Q_u")
        raw_anc = bank.f_anc if anc_f32 is None else anc_f32
        anc_f = F.normalize(raw_anc.detach().float(), dim=1)
        log_s_anc = F.log_softmax((f_u_s @ anc_f.T) / float(temp_s), dim=1)
        q_tgt = Q_u.detach().float()
        log_q_tgt = torch.log(q_tgt.clamp_min(1e-8))
        kl_anc = (q_tgt * (log_q_tgt - log_s_anc)).sum(dim=1)
        loss_anc = (kl_anc * w).sum() / float(n_u)
        loss = 0.5 * (loss_queue + loss_anc) if avg_anchor_queue else (loss_queue + loss_anc)
    else:
        kl_anc = torch.zeros_like(kl_queue)
        loss = loss_queue

    with torch.no_grad():
        self_idx = torch.arange(n_u, device=f_s.device)
        stats = dict(
            csrd_kl_raw=kl_queue.detach().mean(),
            csrd_kl_anc=kl_anc.detach().mean(),
            csrd_self_mass=p_t[self_idx, self_idx].mean(),
            csrd_self_cos=(f_u_s.detach() * f_u_k).sum(dim=1).mean(),
            csrd_ent=-(p_t * log_p_t).sum(dim=1).mean(),
            csrd_top1_agree=(sim_s.detach().argmax(dim=1) == sim_t.argmax(dim=1)).float().mean(),
        )
    return loss, stats


def check_cross_space_rd(device: torch.device | str = "cpu") -> str:
    """Self-test verifying strict unlabeled-only grad into f_s[n_l:], zero leakage, and queue round-trip."""
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(20261219)
    n_l, n_u = 10, 16
    bank = CleanOTWithCrossSpaceQueue(n_l=34, dim=80, num_classes=17, u_queue_size=32, cs_queue_size=24, device=str(dev))
    # Fill & wrap FIFO queue (with q_u_t)
    for _ in range(2):
        bank.enqueue_cs_unlabeled(
            torch.randn((n_u, 80), device=dev, generator=g),
            torch.randn((n_u, 32), device=dev, generator=g),
            F.softmax(torch.randn((n_u, 17), device=dev, generator=g) * 3.0, dim=1),
        )
    assert bank.cs_filled == 24 and bank.cs_ptr == 8

    f_s = torch.randn((n_l + n_u, 32), device=dev, generator=g, requires_grad=True)
    h_u_t = torch.randn((n_u, 80), device=dev, generator=g, requires_grad=True)
    f_u_t = torch.randn((n_u, 32), device=dev, generator=g, requires_grad=True)

    loss, stats = cross_space_relational_distill_loss(f_s, n_l, h_u_t, f_u_t, bank, temp_t=0.07, temp_s=0.12)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert all(torch.isfinite(v) for v in stats.values())
    assert 0.0 < float(stats["csrd_self_mass"].item()) < 1.0

    g_fs = torch.autograd.grad(loss, f_s, retain_graph=True)[0]
    assert g_fs[:n_l].count_nonzero() == 0, "CS-RD must not leak grad into labeled samples!"
    assert torch.isfinite(g_fs[n_l:]).all() and g_fs[n_l:].count_nonzero() > 0, "CS-RD unlabeled grad missing!"
    for name, t in (("h_u_t", h_u_t), ("f_u_t", f_u_t)):
        grad = torch.autograd.grad(loss, t, retain_graph=True, allow_unused=True)[0]
        assert grad is None, f"CS-RD leaked grad into {name}!"

    # Also test unified anchor + queue pi-weighted mode
    bank.f_anc.copy_(F.normalize(torch.randn((34, 32), device=dev, generator=g), dim=1))
    Q_u = F.softmax(torch.randn((n_u, 34), device=dev, generator=g), dim=1).requires_grad_(True)
    pi_u = torch.full((n_u,), 0.8, device=dev, requires_grad=True)
    loss_u, stats_u = cross_space_relational_distill_loss(
        f_s, n_l, h_u_t, f_u_t, bank, Q_u=Q_u, pi_u=pi_u, temp_t=0.08, temp_s=0.12,
        use_pi_weight=True, include_anchors=True,
    )
    assert torch.isfinite(loss_u) and float(loss_u.item()) > float(loss.item()) * 0.5
    assert float(stats_u["csrd_kl_anc"].item()) > 0.0
    loss_u2, stats_u2 = cross_space_relational_distill_loss(
        f_s, n_l, h_u_t, f_u_t, bank, Q_u=Q_u, pi_u=pi_u, temp_t=0.07, temp_s=0.12,
        use_pi_weight=True, pi_power=2.0, include_anchors=True, avg_anchor_queue=True,
    )
    assert torch.isfinite(loss_u2) and float(loss_u2.item()) > 0.0
    g_fsu = torch.autograd.grad(loss_u2, f_s, retain_graph=True)[0]
    assert g_fsu[:n_l].count_nonzero() == 0 and g_fsu[n_l:].count_nonzero() > 0
    for name, t in (("Q_u", Q_u), ("pi_u", pi_u)):
        assert torch.autograd.grad(loss_u2, t, retain_graph=True, allow_unused=True)[0] is None

    # Also test single-softmax OT-guided unified cross-space mode
    bank.z.copy_(F.normalize(torch.randn((34, 80), device=dev, generator=g), dim=1))
    bank.y.copy_(torch.arange(34, device=dev) % 17)
    bank.y_oh.copy_(F.one_hot(bank.y, 17).float())
    q_star = F.softmax(torch.randn((n_u, 17), device=dev, generator=g) * 3.0, dim=1).requires_grad_(True)
    anc_h = bank.z.clone().requires_grad_(True)
    anc_f = bank.f_anc.clone().requires_grad_(True)
    loss_og, stats_og = cross_space_relational_distill_loss(
        f_s, n_l, h_u_t, f_u_t, bank,
        anc_h80=anc_h, anc_f32=anc_f, q_star=q_star, pi_u=pi_u,
        temp_t=0.07, temp_s=0.12, use_pi_weight=True, ot_guided=True, aff_power=1.0,
    )
    assert torch.isfinite(loss_og) and float(loss_og.item()) > 0.0
    assert all(torch.isfinite(v) for v in stats_og.values())
    assert 0.0 < float(stats_og["csrd_anc_mass"].item()) < 1.0
    assert 0.0 < float(stats_og["csrd_self_mass"].item()) < 1.0
    g_fsog = torch.autograd.grad(loss_og, f_s, retain_graph=True)[0]
    assert g_fsog[:n_l].count_nonzero() == 0 and g_fsog[n_l:].count_nonzero() > 0
    for name, t in (("h_u_t", h_u_t), ("f_u_t", f_u_t), ("q_star", q_star), ("pi_u", pi_u), ("anc_h", anc_h), ("anc_f", anc_f)):
        assert torch.autograd.grad(loss_og, t, retain_graph=True, allow_unused=True)[0] is None, f"OT-Geo leaked into {name}!"

    # Also test single-softmax joint OT-anchor + dense-peer mode
    loss_jt, stats_jt = cross_space_relational_distill_loss(
        f_s, n_l, h_u_t, f_u_t, bank,
        anc_f32=anc_f, Q_u=Q_u, pi_u=pi_u,
        temp_t=0.07, temp_s=0.12, use_pi_weight=False, joint_ot_peer=True, peer_gamma=0.50,
    )
    assert torch.isfinite(loss_jt) and float(loss_jt.item()) > 0.0
    assert all(torch.isfinite(v) for v in stats_jt.values())
    assert 0.0 < float(stats_jt["csrd_anc_mass"].item()) < 1.0
    assert 0.0 < float(stats_jt["csrd_self_mass"].item()) < 0.5
    g_fsjt = torch.autograd.grad(loss_jt, f_s, retain_graph=True)[0]
    assert g_fsjt[:n_l].count_nonzero() == 0 and g_fsjt[n_l:].count_nonzero() > 0
    for name, t in (("h_u_t", h_u_t), ("f_u_t", f_u_t), ("Q_u", Q_u), ("anc_f", anc_f)):
        assert torch.autograd.grad(loss_jt, t, retain_graph=True, allow_unused=True)[0] is None, f"Joint-RD leaked into {name}!"

    # Verify state_dict round-trip
    sd = bank.state_dict()
    bank2 = CleanOTWithCrossSpaceQueue(n_l=34, dim=80, num_classes=17, u_queue_size=32, cs_queue_size=24, device=str(dev))
    bank2.load_state_dict(sd)
    assert torch.equal(bank2.cs_h_queue, bank.cs_h_queue) and torch.equal(bank2.cs_f_queue, bank.cs_f_queue)
    assert torch.equal(bank2.cs_q_queue, bank.cs_q_queue)
    assert bank2.cs_ptr == bank.cs_ptr and bank2.cs_filled == bank.cs_filled
    return "PASS"
