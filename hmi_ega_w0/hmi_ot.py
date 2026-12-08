"""Zero-Architecture-Change Probed HMI-OT (Module 1) + Dual-Native-Space EGA-KL (Module 2b)
built strictly on unmodified native ThreeHeadModel (h80 + f32 = fusion_projector(h80), 0 added modules).
"""
from __future__ import annotations

import math
import torch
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


def dual_native_ega_kl_loss(
    h80_s_all: torch.Tensor,
    f32_s_all: torch.Tensor,
    anc_h80: torch.Tensor,
    anc_f32: torch.Tensor,
    y_l: torch.Tensor,
    bank_y: torch.Tensor,
    c_cond: torch.Tensor,
    Q_u: torch.Tensor,
    q_star_u: torch.Tensor,
    gamma_u_in: torch.Tensor,
    w_l: torch.Tensor,
    w_u: torch.Tensor,
    num_classes: int = 17,
    temp: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified Shared-Reference Peer-Core Margin-Gated EGA-KL directly on ThreeHeadModel's native
    representations h80 (80-D) and f32 = fusion_projector(h80) (32-D), with zero extra projector modules.
    """
    h_s = F.normalize(h80_s_all.float(), dim=1)
    f_s = F.normalize(f32_s_all.float(), dim=1)
    ah = anc_h80.float()
    af = anc_f32.float()

    log_A_h = F.log_softmax((h_s @ ah.T) / float(temp), dim=1)
    log_A_f = F.log_softmax((f_s @ af.T) / float(temp), dim=1)

    with torch.no_grad():
        same_cls = (bank_y[:, None] == bank_y[None, :]).float()
        deg = (same_cls.sum(dim=1) - 1.0).clamp_min(1.0)
        peer_cos = (((ah @ ah.T) * same_cls).sum(dim=1) - 1.0) / deg
        raw_core = c_cond.float().clamp_min(1e-12) * torch.exp(peer_cos / float(temp))
        cls_sums = torch.stack([raw_core[bank_y == c].sum() for c in range(num_classes)])
        c_proto = (raw_core / cls_sums[bank_y].clamp_min(1e-12)).clamp_min(1e-12)

        P_l = (y_l[:, None] == bank_y[None, :]).float() * c_proto[None, :]
        gamma_u = gamma_u_in.float().clamp(0.0, 1.0).unsqueeze(1)
        Q_sharp = Q_u.float().clamp_min(1e-12).pow(1.0 + gamma_u)
        Q_sharp = Q_sharp / Q_sharp.sum(dim=1, keepdim=True).clamp_min(1e-12)
        yhat_u = q_star_u.argmax(dim=1)
        H_dom = (yhat_u[:, None] == bank_y[None, :]).float() * c_proto[None, :]
        P_u = (1.0 - gamma_u) * Q_sharp + gamma_u * H_dom
        P_target = torch.cat((P_l, P_u), dim=0)
        P_target = P_target / P_target.sum(dim=1, keepdim=True).clamp_min(1e-12)
        log_P = torch.log(P_target.clamp_min(1e-12))
        w_all = torch.cat((w_l.float().clamp(0.0, 1.0), w_u.float().clamp(0.0, 1.0)), dim=0)

    kl_h = (P_target * (log_P - log_A_h)).sum(dim=1)
    kl_f = (P_target * (log_P - log_A_f)).sum(dim=1)
    kl_dual = 0.5 * (kl_h + kl_f)
    loss = (kl_dual * w_all).sum() / w_all.sum().clamp_min(1e-6)
    return loss, gamma_u.squeeze(1).mean(), P_target


class ProbedHMIOTAnchorBank:
    """Stores 1,122 true-labeled anchors in native h80 (80-D) and f32 (32-D) spaces with
    non-collapsing perturbation-probed uncertainty u_eff, and solves two-scale KL chain-rule HMI-OT.
    """

    def __init__(
        self,
        n_l: int = 1122,
        h_dim: int = 80,
        f_dim: int = 32,
        num_classes: int = 17,
        momentum: float = 0.40,
        u_queue_size: int = 415,
        device: str = "cuda",
    ):
        self.n_l = int(n_l)
        self.h_dim = int(h_dim)
        self.f_dim = int(f_dim)
        self.num_classes = int(num_classes)
        self.momentum = float(momentum)
        self.u_queue_size = int(u_queue_size)
        self.device = device

        self.z = torch.zeros((self.n_l, self.h_dim), device=device, dtype=torch.float32)
        self.f_metric = torch.zeros((self.n_l, self.f_dim), device=device, dtype=torch.float32)
        self.u = torch.full((self.n_l,), 0.5, device=device, dtype=torch.float32)
        self.u_init = torch.full((self.n_l,), 0.5, device=device, dtype=torch.float32)
        self.y = torch.zeros((self.n_l,), device=device, dtype=torch.long)
        self.y_oh = torch.zeros((self.n_l, self.num_classes), device=device, dtype=torch.float32)
        self._cls_idx: torch.Tensor | None = None

        self.z_queue = torch.zeros((self.u_queue_size, self.h_dim), device=device, dtype=torch.float32)
        self.p_queue = torch.full(
            (self.u_queue_size, self.num_classes),
            1.0 / float(self.num_classes),
            device=device,
            dtype=torch.float32,
        )
        self.u_ptr = 0
        self.u_filled = 0
        self.last_gamma_u = torch.zeros((1,), device=device, dtype=torch.float32)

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
    def init_from_labeled_probed(self, teacher, adapter, forward_fn, augment_fn, base_seed: int = 20261121, probe_std: float = 0.55):
        was_training = teacher.training
        teacher.eval()
        probe_gen = torch.Generator(device=self.device).manual_seed(int(base_seed) + 77777)
        zs_h80, fs_met, u_cleans, u_probes = [], [], [], []
        xl_all = adapter.x[adapter.lrows_gpu]
        for start in range(0, len(xl_all), 256):
            xb = xl_all[start : start + 256]
            out_c = forward_fn(teacher, xb)
            p_c = out_c["fusion"][:, : self.num_classes].float().softmax(dim=1)
            zs_h80.append(F.normalize(out_c["h80"].float(), dim=1))
            fs_met.append(F.normalize(out_c["f32"].float(), dim=1))
            u_cleans.append(norm_entropy(p_c, self.num_classes))

            xb_p1 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            xb_p2 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            p_p1 = forward_fn(teacher, xb_p1)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            p_p2 = forward_fn(teacher, xb_p2)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            u_probes.append(0.5 * (norm_entropy(p_p1, self.num_classes) + norm_entropy(p_p2, self.num_classes)))

        self.z.copy_(torch.cat(zs_h80, dim=0))
        self.f_metric.copy_(torch.cat(fs_met, dim=0))
        u0 = (0.40 * torch.cat(u_cleans, dim=0) + 0.60 * torch.cat(u_probes, dim=0)).clamp(0.0, 1.0)
        self.u_init.copy_(u0)
        self.u.copy_(u0)
        self.y.copy_(adapter.y_l)
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self._rebuild_class_index()
        self.z_queue.zero_()
        self.p_queue.fill_(1.0 / float(self.num_classes))
        self.u_ptr = 0
        self.u_filled = 0
        if was_training:
            teacher.train()

    @torch.no_grad()
    def update_labeled(self, lidx: torch.Tensor, h80_new: torch.Tensor, f32_new: torch.Tensor, u_probe_new: torch.Tensor):
        m = self.momentum
        hn = F.normalize(h80_new.detach().float(), dim=1)
        fn = F.normalize(f32_new.detach().float(), dim=1)
        self.z[lidx] = F.normalize(m * self.z[lidx] + (1.0 - m) * hn, dim=1)
        self.f_metric[lidx] = F.normalize(m * self.f_metric[lidx] + (1.0 - m) * fn, dim=1)
        self.u[lidx] = (m * self.u[lidx] + (1.0 - m) * u_probe_new.detach().float()).clamp(0.0, 1.0)

    @torch.no_grad()
    def enqueue_unlabeled(self, h80_u_new: torch.Tensor, p_u_new: torch.Tensor):
        zn = F.normalize(h80_u_new.detach().float(), dim=1)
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
    def composite_uncertainty(self) -> torch.Tensor:
        w_proto = torch.exp(-2.0 * self.u_init)
        protos = []
        for c in range(self.num_classes):
            mc = self.y == c
            wc = w_proto[mc].unsqueeze(1)
            pc = F.normalize((self.z[mc] * wc).sum(dim=0, keepdim=True), dim=1)
            protos.append(pc)
        proto_mat = torch.cat(protos, dim=0)
        cos_sim = (self.z * proto_mat[self.y]).sum(dim=1).clamp(-1.0, 1.0)
        d_a = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)
        return (0.45 * self.u_init + 0.35 * self.u + 0.20 * d_a).clamp(0.0, 1.0)

    @torch.no_grad()
    def anchor_capacity_log_marginal(self, alpha: float = 2.50):
        u_eff = self.composite_uncertainty()
        raw = torch.exp(-float(alpha) * u_eff)
        if self._cls_idx is not None:
            sums = raw[self._cls_idx].sum(dim=1)
        else:
            sums = torch.stack([raw[self.y == c].sum() for c in range(self.num_classes)])
        c_cond = (raw / sums[self.y].clamp_min(1e-12)).clamp_min(1e-12)
        c_a = c_cond / float(self.num_classes)
        return torch.log(c_a.clamp_min(1e-12)), torch.log(c_cond), c_cond, u_eff

    @torch.no_grad()
    def solve_hmi_ot(
        self,
        h80_u_batch: torch.Tensor,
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
        b_u = len(h80_u_batch)
        zn = F.normalize(h80_u_batch.detach().float(), dim=1)
        pn = p_u_batch.detach().float().clamp_min(1e-12)
        if use_window and self.u_filled > 0:
            z_q = torch.cat((zn, self.z_queue[: self.u_filled]), dim=0)
            p_q = torch.cat((pn, self.p_queue[: self.u_filled]), dim=0)
        else:
            z_q = zn
            p_q = pn
        m = len(z_q)
        p_bar = p_q.mean(dim=0, keepdim=True).clamp_min(1e-3)

        log_c, log_c_cond, c_cond, u_eff = self.anchor_capacity_log_marginal(alpha=alpha)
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
        w_jsd = (pi * agree_u).clamp(0.0, 1.0)

        top2_w = q_star_w.topk(2, dim=1).values
        margin_lin_w = (top2_w[:, 0] - top2_w[:, 1]).clamp(0.0, 1.0)
        yhat_w = q_star_w.argmax(dim=1)
        modal_w = (p_w_aligned.argmax(dim=1) == yhat_w).float()
        gamma_u = (modal_w[:b_u] * agree_u * margin_lin_w[:b_u]).clamp(0.0, 1.0)
        self.last_gamma_u = gamma_u

        col_mass = Q_win.mean(dim=0)
        cls_mass = torch.stack([col_mass[self.y == c].sum() for c in range(self.num_classes)])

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
            u_anc_std=float(u_eff.std(unbiased=False).item()),
        )
        return Q_u, q_star, pi, agree_u, w_jsd, gamma_u, c_cond, u_eff, p_u_aligned, stats

    def state_dict(self):
        return dict(
            z=self.z.cpu(),
            f_metric=self.f_metric.cpu(),
            u=self.u.cpu(),
            u_init=self.u_init.cpu(),
            y=self.y.cpu(),
            z_queue=self.z_queue.cpu(),
            p_queue=self.p_queue.cpu(),
            u_ptr=self.u_ptr,
            u_filled=self.u_filled,
        )

    def load_state_dict(self, sd):
        self.z.copy_(sd["z"].to(self.device))
        self.f_metric.copy_(sd["f_metric"].to(self.device))
        self.u.copy_(sd["u"].to(self.device))
        self.u_init.copy_(sd["u_init"].to(self.device))
        self.y.copy_(sd["y"].to(self.device))
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self._rebuild_class_index()
        self.z_queue.copy_(sd["z_queue"].to(self.device))
        self.p_queue.copy_(sd["p_queue"].to(self.device))
        self.u_ptr = int(sd["u_ptr"])
        self.u_filled = int(sd["u_filled"])


def run_unit_tests(device: str = "cpu") -> dict:
    with torch.random.fork_rng(devices=[] if device == "cpu" else [torch.cuda.current_device()]):
        torch.manual_seed(20261208)
        bank = ProbedHMIOTAnchorBank(n_l=34, h_dim=16, f_dim=8, num_classes=17, momentum=0.4, u_queue_size=16, device=device)
        z_base = F.normalize(torch.randn((17, 16), device=device), dim=1)
        f_base = F.normalize(torch.randn((17, 8), device=device), dim=1)
        bank.z[:17].copy_(z_base); bank.z[17:].copy_(z_base)
        bank.f_metric[:17].copy_(f_base); bank.f_metric[17:].copy_(f_base)
        bank.y.copy_(torch.arange(34, device=device) % 17)
        bank.y_oh.copy_(F.one_hot(bank.y, 17).float())
        bank.u_init[:17].fill_(0.04); bank.u_init[17:].fill_(0.95)
        bank.u[:17].fill_(0.04); bank.u[17:].fill_(0.95)
        bank._rebuild_class_index()

        log_c, _, c_cond, _ = bank.anchor_capacity_log_marginal(alpha=2.5)
        c_a = log_c.exp()
        cls_c = torch.stack([c_a[bank.y == c].sum() for c in range(17)])
        assert torch.allclose(cls_c, torch.full((17,), 1.0 / 17.0, device=device), atol=1e-6)
        clean_ratio = float(c_a[:17].mean().item() / c_a[17:].mean().item())
        assert clean_ratio > 6.0

        zq = F.normalize(torch.randn((40, 16), device=device), dim=1)
        pq = F.softmax(torch.randn((40, 17), device=device), dim=1)
        _, _, _, _, _, _, _, _, _, st_flat = bank.solve_hmi_ot(
            zq, pq, T_g=0.08, tau_sem=0.05, rho_ot=0.88, max_iters=50, proj_tol=1e-7, use_window=False, override_rho_cls=0.88
        )
        assert st_flat["stationarity_res"] < 1e-5

        p_skew = torch.full((510, 17), -4.0, device=device)
        p_skew[:, 0] = 2.5
        p_skew = F.softmax(p_skew, dim=1)
        z_skew = torch.cat([z_base.repeat(24, 1), z_base[0:1].repeat(102, 1)], dim=0)
        _, _, _, _, _, _, _, _, _, st_flat_sk = bank.solve_hmi_ot(
            z_skew, p_skew, T_g=0.08, tau_sem=0.05, rho_ot=0.88, max_iters=60, proj_tol=1e-5, use_window=False, override_rho_cls=0.88
        )
        _, _, _, _, _, _, _, _, _, st_hmi_sk = bank.solve_hmi_ot(
            z_skew, p_skew, T_g=0.08, tau_sem=0.05, rho_ot=0.88, max_iters=60, proj_tol=1e-5, use_window=False
        )
        assert st_hmi_sk["class_mass_l1"] < st_flat_sk["class_mass_l1"] * 0.90

        hs = F.normalize(torch.randn((25, 16), device=device), dim=1).requires_grad_(True)
        fs = F.normalize(torch.randn((25, 8), device=device), dim=1).requires_grad_(True)
        yl = torch.arange(5, device=device) % 17
        Qu, q_u, _, _, w_j, gam_u, cc, ue, _, _ = bank.solve_hmi_ot(zq[:20], pq[:20], use_window=False)
        wl = torch.exp(-2.5 * ue[:5])
        loss_e, _, _ = dual_native_ega_kl_loss(
            hs, fs, bank.z, bank.f_metric, yl, bank.y, cc, Qu, q_u, gam_u, wl, w_j, num_classes=17, temp=0.12
        )
        loss_e.backward()
        assert torch.isfinite(hs.grad).all() and hs.grad.count_nonzero() > 0
        assert torch.isfinite(fs.grad).all() and fs.grad.count_nonzero() > 0

    return dict(
        status="PASS",
        zero_added_network_modules=True,
        clean_to_noisy_ratio=round(clean_ratio, 3),
        skew_l1_flat_vs_hmi=[round(st_flat_sk["class_mass_l1"], 4), round(st_hmi_sk["class_mass_l1"], 4)],
        dual_native_grad_finite=True,
    )


if __name__ == "__main__":
    import json

    print(json.dumps(run_unit_tests("cuda" if torch.cuda.is_available() else "cpu"), indent=2))
