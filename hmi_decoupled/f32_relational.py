"""Pure Unlabeled Adaptive Relational Distillation directly on projected f32 (Zero Masking, Zero Extra Params).

Strictly confounding-free Module 2 on top of frozen CleanDualScaleOTBank:
- Identical input views and augmentations as M2 (zero token masking, zero adaptive noise, zero extra forward pass).
- Strictly unlabeled-only (zero gradient into labeled slice f_s[:n_l], preventing 1% anchor memorization).
- Operates directly on registered projection head output f32 = model.fusion_projector(h80) (first-project-then-loss,
  zero extra inference parameters, zero gradient into classifier/consistency/iq/tfi heads).
- Supports two clean relational targets from Module 1 (CleanDualScaleOTBank):
    1) mode='anchor': Distills h80's fine-grained 1,122-anchor OT transport plan Q_u into f32 anchor similarities.
    2) mode='proto' : Aligns f32 similarities against 17 clean-anchor prototypes P_c (weighted by Module 1's c_cond)
                      to OT class posterior q_star.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from hmi_decoupled.clean_ot import CleanDualScaleOTBank
from hmi_decoupled.staircase_core import norm_entropy


class CleanOTWithF32Anchors(CleanDualScaleOTBank):
    """Subclasses frozen CleanDualScaleOTBank ONLY to cache teacher weak-view f32 labeled anchors.

    Does not alter any h80 anchor, uncertainty, queue, or solve_clean_ot computation.
    """

    def __init__(self, *args, f32_dim: int = 32, **kwargs):
        super().__init__(*args, **kwargs)
        self.f32_dim = int(f32_dim)
        self.f_anc = torch.zeros((self.n_l, self.f32_dim), device=self.device, dtype=torch.float32)
        self.p_ema = torch.full((self.num_classes,), 1.0 / float(self.num_classes), device=self.device, dtype=torch.float32)

    @torch.inference_mode()
    def init_from_labeled_probed(
        self,
        teacher,
        adapter,
        forward_fn,
        augment_fn,
        feat_key: str = "h80",
        rel_feat_key: str | None = None,
        base_seed: int = 20261121,
        probe_std: float = 0.55,
    ) -> None:
        del rel_feat_key
        teacher.eval()
        probe_gen = torch.Generator(device=self.device).manual_seed(int(base_seed) + 77777)
        zs, fs, u_probes = [], [], []
        xl_all = adapter.x[adapter.lrows_gpu]
        for start in range(0, len(xl_all), 256):
            xb = xl_all[start : start + 256]
            out_c = forward_fn(teacher, xb)
            zs.append(F.normalize(out_c[feat_key].float(), dim=1))
            fs.append(F.normalize(out_c["f32"].float(), dim=1))

            xb_p1 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            xb_p2 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            p_p1 = forward_fn(teacher, xb_p1)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            p_p2 = forward_fn(teacher, xb_p2)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            u_probes.append(0.5 * (norm_entropy(p_p1, self.num_classes) + norm_entropy(p_p2, self.num_classes)))

        self.z.copy_(torch.cat(zs, dim=0))
        self.f_anc.copy_(torch.cat(fs, dim=0))
        self.u.copy_(torch.cat(u_probes, dim=0).clamp(0.0, 1.0))
        self.y.copy_(adapter.y_l)
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self._rebuild_class_index()
        self.z_queue.zero_()
        self.u_ptr = 0
        self.u_filled = 0
        self.p_ema.fill_(1.0 / float(self.num_classes))

    @torch.no_grad()
    def update_labeled_f32(self, lidx: torch.Tensor, f_new: torch.Tensor) -> None:
        m = self.momentum
        fn = F.normalize(f_new.detach().float(), dim=1)
        self.f_anc[lidx] = F.normalize(m * self.f_anc[lidx] + (1.0 - m) * fn, dim=1)

    @torch.no_grad()
    def update_p_ema(self, p_batch_mean: torch.Tensor, alpha: float = 0.05) -> None:
        a = float(alpha)
        self.p_ema.mul_(1.0 - a).add_(p_batch_mean.detach().float(), alpha=a)

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["f_anc"] = self.f_anc.detach().cpu()
        sd["p_ema"] = self.p_ema.detach().cpu()
        return sd

    def load_state_dict(self, sd: dict) -> None:
        super().load_state_dict(sd)
        self.f_anc.copy_(sd["f_anc"].to(self.device))
        if "p_ema" in sd:
            self.p_ema.copy_(sd["p_ema"].to(self.device))
        else:
            self.p_ema.fill_(1.0 / float(self.num_classes))


def f32_adaptive_relational_loss(
    f_s: torch.Tensor,
    n_l: int,
    f_anc: torch.Tensor,
    y_oh: torch.Tensor,
    c_cond: torch.Tensor,
    Q_u: torch.Tensor,
    q_star: torch.Tensor,
    pi_u: torch.Tensor,
    *,
    p_u: torch.Tensor | None = None,
    logits_u: torch.Tensor | None = None,
    p_ema: torch.Tensor | None = None,
    mode: str = "anchor",
    temp: float = 0.12,
    target_temp: float = 1.0,
    use_capacity_prior: bool = False,
    gate: str = "pi",
    symmetric: bool = False,
    norm_mode: str = "l2",
    marg_beta: float = 0.0,
    marg_alpha: float = 0.05,
    marg_weak_f32: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute unlabeled-only Adaptive Relational Distillation loss directly on f32."""
    del marg_weak_f32
    n_u = int(len(q_star))
    if len(f_s) != int(n_l) + n_u:
        raise ValueError(f"Batch mismatch: f_s={f_s.shape}, n_l={n_l}, n_u={n_u}")

    f_raw = f_s[n_l:].float()
    if norm_mode == "l2":
        f_u = F.normalize(f_raw, dim=1)
    elif norm_mode == "batch_rms":
        rms = f_raw.pow(2).sum(dim=1).mean().sqrt().clamp_min(1e-6)
        f_u = f_raw / rms
    else:
        raise ValueError(f"Unknown norm_mode: {norm_mode}")
    anc = F.normalize(f_anc.detach().float(), dim=1)
    qs = q_star.detach().float()

    if gate == "pi":
        w = pi_u.detach().float().clamp(0.0, 1.0)
    elif gate == "pi2":
        w = pi_u.detach().float().clamp(0.0, 1.0).square()
    elif gate == "margin":
        top2 = qs.topk(2, dim=1).values
        w = (top2[:, 0] - top2[:, 1]).clamp(0.0, 1.0)
    elif gate == "margin_agree":
        if p_u is None:
            raise ValueError("gate='margin_agree' requires teacher classifier probabilities p_u")
        top2 = qs.topk(2, dim=1).values
        margin = (top2[:, 0] - top2[:, 1]).clamp(0.0, 1.0)
        agree = (p_u.detach().float() * qs).sum(dim=1).clamp(0.0, 1.0)
        w = (margin * agree).clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unknown gate: {gate}")

    if mode == "anchor":
        sim = f_u @ anc.T
        logits_s = sim / float(temp)
        if use_capacity_prior:
            log_prior = torch.log(c_cond.detach().float().clamp_min(1e-12)).unsqueeze(0)
            logits_s = logits_s + log_prior
        log_s = F.log_softmax(logits_s, dim=1)
        target = Q_u.detach().float()
        if float(target_temp) != 1.0:
            log_t = F.log_softmax(torch.log(target.clamp_min(1e-12)) / float(target_temp), dim=1)
            target = log_t.exp()
        else:
            log_t = torch.log(target.clamp_min(1e-8))
        kl = (target * (log_t - log_s)).sum(dim=1)
        loss_row = (kl * w).sum() / float(n_u)
        if symmetric:
            q_w = target * w.unsqueeze(1)
            col_mass = q_w.sum(dim=0)
            q_col = q_w / col_mass.clamp_min(1e-12).unsqueeze(0)
            log_s_col = F.log_softmax(logits_s, dim=0)
            kl_col = (q_col * (torch.log(q_col.clamp_min(1e-12)) - log_s_col)).sum(dim=0)
            loss_col = (kl_col * (col_mass / float(n_u))).sum()
            loss = 0.5 * (loss_row + loss_col)
            kl_col_mean = (kl_col * (col_mass / col_mass.sum().clamp_min(1e-12))).sum()
        else:
            loss = loss_row
            kl_col_mean = torch.zeros((), device=f_s.device, dtype=torch.float32)
        with torch.no_grad():
            s_cls = log_s.detach().exp() @ y_oh.detach().float()
            cls_agree = (s_cls.argmax(dim=1) == qs.argmax(dim=1)).float().mean()
            top1_sim = sim.detach().max(dim=1).values.mean()
    elif mode == "log_ot_mse":
        sim = f_u @ anc.T
        psi = sim - sim.mean(dim=1, keepdim=True)
        log_q = torch.log(Q_u.detach().float().clamp_min(1e-12))
        phi = float(temp) * (log_q - log_q.mean(dim=1, keepdim=True))
        mse = (psi - phi).pow(2).mean(dim=1)
        loss = (mse * w).sum() / float(n_u)
        kl = mse
        kl_col_mean = torch.zeros((), device=f_s.device, dtype=torch.float32)
        with torch.no_grad():
            s_cls = F.softmax(sim.detach() / float(temp), dim=1) @ y_oh.detach().float()
            cls_agree = (s_cls.argmax(dim=1) == qs.argmax(dim=1)).float().mean()
            top1_sim = sim.detach().max(dim=1).values.mean()
    elif mode == "proto":
        cw = c_cond.detach().float()
        protos = F.normalize(y_oh.detach().float().T @ (cw[:, None] * anc), dim=1)
        sim = f_u @ protos.T
        log_s = F.log_softmax(sim / float(temp), dim=1)
        target = qs
        log_t = torch.log(target.clamp_min(1e-8))
        kl = (target * (log_t - log_s)).sum(dim=1)
        loss = (kl * w).sum() / float(n_u)
        kl_col_mean = torch.zeros((), device=f_s.device, dtype=torch.float32)
        with torch.no_grad():
            cls_agree = (sim.detach().argmax(dim=1) == target.argmax(dim=1)).float().mean()
            top1_sim = sim.detach().max(dim=1).values.mean()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if float(marg_beta) > 0.0:
        if logits_u is None:
            raise ValueError("marg_beta > 0 requires student unlabeled logits_u")
        p_u_s = F.softmax(logits_u.float(), dim=1)
        pb = p_u_s.mean(dim=0)
        p_ref = p_ema.detach().float() if p_ema is not None else pb.detach()
        a = float(marg_alpha)
        p_hat = a * pb + (1.0 - a) * p_ref
        c_float = float(p_u_s.shape[1])
        kl_marg = (p_hat * torch.log(p_hat.clamp_min(1e-6) * c_float)).sum()
        loss = loss + (float(marg_beta) / a) * kl_marg
    else:
        kl_marg = torch.zeros((), device=f_s.device, dtype=torch.float32)

    with torch.no_grad():
        stats = dict(
            rd_kl_raw=kl.detach().mean(),
            rd_kl_col=kl_col_mean.detach(),
            rd_marg_kl=kl_marg.detach(),
            rd_w_mean=w.detach().mean(),
            rd_cls_agree=cls_agree,
            rd_top1_sim=top1_sim,
        )
    return loss, stats


def check_f32_relational(device: torch.device | str = "cpu") -> str:
    """Self-test verifying strict unlabeled-only gradient into f_s[n_l:] and zero leakage elsewhere."""
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(20261201)
    n_l, n_u, n_anc, c = 10, 16, 34, 17
    f_s = torch.randn((n_l + n_u, 32), device=dev, generator=g, requires_grad=True)
    f_anc = F.normalize(torch.randn((n_anc, 32), device=dev, generator=g), dim=1).requires_grad_(True)
    anc_y = torch.arange(n_anc, device=dev) % c
    y_oh = F.one_hot(anc_y, c).float()
    c_cond = torch.full((n_anc,), 1.0 / (n_anc // c), device=dev, requires_grad=True)
    Q_u = F.softmax(torch.randn((n_u, n_anc), device=dev, generator=g), dim=1).requires_grad_(True)
    q_star = (Q_u.detach() @ y_oh).requires_grad_(True)
    pi_u = torch.full((n_u,), 0.8, device=dev, requires_grad=True)
    p_u = F.softmax(torch.randn((n_u, c), device=dev, generator=g), dim=1).requires_grad_(True)

    configs = [
        dict(mode="anchor", temp=0.12, use_capacity_prior=False, gate="pi"),
        dict(mode="anchor", temp=0.12, target_temp=1.5, use_capacity_prior=False, gate="pi"),
        dict(mode="log_ot_mse", temp=0.08, use_capacity_prior=False, gate="pi"),
        dict(mode="anchor", temp=0.12, use_capacity_prior=False, gate="pi", norm_mode="batch_rms"),
        dict(mode="anchor", temp=0.12, use_capacity_prior=False, gate="pi", symmetric=True),
        dict(mode="anchor", temp=0.12, use_capacity_prior=False, gate="pi2"),
        dict(mode="anchor", temp=0.08, use_capacity_prior=True, gate="margin"),
        dict(mode="anchor", temp=0.08, use_capacity_prior=True, gate="margin_agree"),
        dict(mode="proto", temp=0.12, use_capacity_prior=False, gate="pi"),
    ]
    for cfg in configs:
        loss, stats = f32_adaptive_relational_loss(
            f_s, n_l, f_anc, y_oh, c_cond, Q_u, q_star, pi_u, p_u=p_u, **cfg
        )
        assert torch.isfinite(loss) and float(loss.item()) >= 0.0
        assert all(torch.isfinite(v) for v in stats.values())
        g_fs = torch.autograd.grad(loss, f_s, retain_graph=True)[0]
        assert g_fs[:n_l].count_nonzero() == 0, f"{cfg}: labeled slice received grad!"
        assert torch.isfinite(g_fs[n_l:]).all() and g_fs[n_l:].count_nonzero() > 0, f"{cfg}: unlabeled grad missing!"
        if cfg.get("norm_mode") == "batch_rms":
            scale_dot = float((g_fs[n_l:] * f_s[n_l:].detach()).sum().abs().item())
            assert scale_dot < 1e-4, f"batch_rms must be globally scale-invariant, got <g,f>={scale_dot}"
        for name, t in [
            ("f_anc", f_anc), ("c_cond", c_cond), ("Q_u", Q_u),
            ("q_star", q_star), ("pi_u", pi_u), ("p_u", p_u),
        ]:
            grad = torch.autograd.grad(loss, t, retain_graph=True, allow_unused=True)[0]
            assert grad is None, f"{cfg}: leaked grad into {name}!"
    logits_u = torch.randn((n_u, c), device=dev, generator=g, requires_grad=True)
    p_ema = F.softmax(torch.randn((c,), device=dev, generator=g), dim=0).requires_grad_(True)
    loss_b, stats_b = f32_adaptive_relational_loss(
        f_s, n_l, f_anc, y_oh, c_cond, Q_u, q_star, pi_u, p_u=p_u,
        logits_u=logits_u, p_ema=p_ema, mode="anchor", temp=0.12, marg_beta=4.5, marg_alpha=0.05,
    )
    assert torch.isfinite(loss_b) and float(stats_b["rd_marg_kl"].item()) >= 0.0
    g_fsb, g_lgb = torch.autograd.grad(loss_b, (f_s, logits_u), retain_graph=True)
    assert g_fsb[:n_l].count_nonzero() == 0 and g_fsb[n_l:].count_nonzero() > 0
    assert torch.isfinite(g_lgb).all() and g_lgb.count_nonzero() > 0
    assert torch.autograd.grad(loss_b, p_ema, retain_graph=True, allow_unused=True)[0] is None

    return "PASS"
