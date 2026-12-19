"""Pruned Pure Dual-Scale Column-Relaxed Optimal Transport (Clean Module 1).

Removes all legacy/non-OT confounders from SingleSpaceHMIOTBank:
  - No tau_sem teacher-logit injection into OT transport cost (pure cosine geometry sim / T_g)
  - No legacy q_cls_u / w_cls / p_u_aligned / agree_u / gamma_u post-processing
  - No duplicate z_rel bank or unlabeled probability queue p_queue
  - No redundant per-step stationarity_res recomputation during training
  - Paired with equal-weight L_sup (no w_sup_l confounder in M2 vs M1 ablation).
"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from hmi_decoupled.staircase_core import norm_entropy


class CleanDualScaleOTBank:
    """Single-space h80 labeled anchor bank + FIFO unlabeled feature window for pure geometric OT."""

    def __init__(
        self,
        n_l: int = 1122,
        dim: int = 80,
        num_classes: int = 17,
        momentum: float = 0.40,
        u_queue_size: int = 318,
        device: str = "cuda",
    ):
        self.n_l = int(n_l)
        self.dim = int(dim)
        self.num_classes = int(num_classes)
        self.momentum = float(momentum)
        self.u_queue_size = int(u_queue_size)
        self.device = device

        self.z = torch.zeros((self.n_l, self.dim), device=device, dtype=torch.float32)
        self.u = torch.full((self.n_l,), 0.5, device=device, dtype=torch.float32)
        self.y = torch.zeros((self.n_l,), device=device, dtype=torch.long)
        self.y_oh = torch.zeros((self.n_l, self.num_classes), device=device, dtype=torch.float32)
        self._cls_idx: torch.Tensor | None = None

        self.z_queue = torch.zeros((self.u_queue_size, self.dim), device=device, dtype=torch.float32)
        self.u_ptr = 0
        self.u_filled = 0

    @torch.no_grad()
    def _rebuild_class_index(self) -> None:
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
    def init_from_labeled_probed(
        self,
        teacher,
        adapter,
        forward_fn,
        augment_fn,
        feat_key: str = "h80",
        rel_feat_key: str | None = None,  # kept optional for signature parity; unused
        base_seed: int = 20261121,
        probe_std: float = 0.55,
    ) -> None:
        del rel_feat_key
        teacher.eval()
        probe_gen = torch.Generator(device=self.device).manual_seed(int(base_seed) + 77777)
        zs, u_probes = [], []
        xl_all = adapter.x[adapter.lrows_gpu]
        for start in range(0, len(xl_all), 256):
            xb = xl_all[start : start + 256]
            out_c = forward_fn(teacher, xb)
            zs.append(F.normalize(out_c[feat_key].float(), dim=1))

            xb_p1 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            xb_p2 = augment_fn(xb, probe_gen, probe_std, probe_std, max_shift=0)
            p_p1 = forward_fn(teacher, xb_p1)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            p_p2 = forward_fn(teacher, xb_p2)["fusion"][:, : self.num_classes].float().softmax(dim=1)
            u_probes.append(0.5 * (norm_entropy(p_p1, self.num_classes) + norm_entropy(p_p2, self.num_classes)))

        self.z.copy_(torch.cat(zs, dim=0))
        self.u.copy_(torch.cat(u_probes, dim=0).clamp(0.0, 1.0))
        self.y.copy_(adapter.y_l)
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self._rebuild_class_index()
        self.z_queue.zero_()
        self.u_ptr = 0
        self.u_filled = 0

    @torch.no_grad()
    def update_labeled(self, lidx: torch.Tensor, z_new: torch.Tensor, u_probe_new: torch.Tensor) -> None:
        m = self.momentum
        zn = F.normalize(z_new.detach().float(), dim=1)
        self.z[lidx] = F.normalize(m * self.z[lidx] + (1.0 - m) * zn, dim=1)
        self.u[lidx] = (m * self.u[lidx] + (1.0 - m) * u_probe_new.detach().float()).clamp(0.0, 1.0)

    @torch.no_grad()
    def enqueue_unlabeled(self, z_u_new: torch.Tensor) -> None:
        zn = F.normalize(z_u_new.detach().float(), dim=1)
        n = len(zn)
        cap = self.u_queue_size
        if n >= cap:
            self.z_queue.copy_(zn[-cap:])
            self.u_ptr = 0
            self.u_filled = cap
            return
        end = self.u_ptr + n
        if end <= cap:
            self.z_queue[self.u_ptr : end].copy_(zn)
        else:
            first = cap - self.u_ptr
            self.z_queue[self.u_ptr :].copy_(zn[:first])
            self.z_queue[: n - first].copy_(zn[first:])
        self.u_ptr = end % cap
        self.u_filled = min(cap, self.u_filled + n)

    @torch.no_grad()
    def anchor_capacity_log_marginal(self, alpha: float = 2.40):
        u_anc = self.u.float().clamp(0.0, 1.0)
        raw = torch.exp(-float(alpha) * u_anc)
        if self._cls_idx is not None:
            sums = raw[self._cls_idx].sum(dim=1)
        else:
            sums = torch.zeros((self.num_classes,), device=raw.device, dtype=torch.float32)
            sums.index_add_(0, self.y, raw)
        c_cond = (raw / sums[self.y].clamp_min(1e-12)).clamp_min(1e-12)
        c_a = c_cond / float(self.num_classes)
        return torch.log(c_a.clamp_min(1e-12)), torch.log(c_cond), c_cond, u_anc

    @torch.no_grad()
    def solve_clean_ot(
        self,
        z_u_batch: torch.Tensor,
        T_g: float = 0.08,
        alpha: float = 2.40,
        rho_ot: float = 0.88,
        max_iters: int = 20,
        proj_tol: float = 1e-3,
        use_window: bool = True,
        override_rho_cls: float | None = None,
    ):
        """Pure geometric dual-scale column-relaxed Sinkhorn OT (no teacher-logit injection)."""
        b_u = len(z_u_batch)
        zn = F.normalize(z_u_batch.detach().float(), dim=1)
        if use_window and self.u_filled > 0:
            z_q = torch.cat((zn, self.z_queue[: self.u_filled]), dim=0)
        else:
            z_q = zn
        m = len(z_q)

        log_c, log_c_cond, c_cond, u_anc = self.anchor_capacity_log_marginal(alpha=alpha)
        log_k = (z_q @ self.z.T) / float(T_g)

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

        col_mass = Q_win.mean(dim=0)
        cls_mass = torch.zeros((self.num_classes,), device=col_mass.device, dtype=torch.float32)
        cls_mass.index_add_(0, self.y, col_mass)

        stats = dict(
            ot_steps=int(steps_used),
            rho_cls=round(float(rho_cls), 5),
            proj_res=float(proj_res),
            log_v_std=float(log_v.std(unbiased=False).item()),
            cls_mass_min=float(cls_mass.min().item()),
            cls_mass_max=float(cls_mass.max().item()),
            class_mass_l1=float((cls_mass - 1.0 / self.num_classes).abs().sum().item()),
            u_anc_std=float(u_anc.std(unbiased=False).item()),
        )
        return Q_u, q_star, pi, c_cond, u_anc, stats

    def state_dict(self) -> dict:
        return dict(
            z=self.z.cpu(),
            u=self.u.cpu(),
            y=self.y.cpu(),
            z_queue=self.z_queue.cpu(),
            u_ptr=self.u_ptr,
            u_filled=self.u_filled,
        )

    def load_state_dict(self, sd: dict) -> None:
        self.z.copy_(sd["z"].to(self.device))
        self.u.copy_(sd["u"].to(self.device))
        self.y.copy_(sd["y"].to(self.device))
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self._rebuild_class_index()
        zq = sd["z_queue"].to(self.device)
        cap = self.u_queue_size
        filled = min(int(sd["u_filled"]), len(zq), cap)
        self.z_queue.zero_()
        if filled > 0:
            self.z_queue[:filled].copy_(zq[:filled])
        self.u_filled = filled
        self.u_ptr = (int(sd["u_ptr"]) % cap) if filled < cap else 0


def check_clean_ot(device: str = "cpu") -> dict:
    """Unit test for CleanDualScaleOTBank: capacity prior, dual-scale balancing, stationarity & round-trip."""
    devices = [] if device == "cpu" else [torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(20261218)
        bank = CleanDualScaleOTBank(n_l=34, dim=16, num_classes=17, momentum=0.4, u_queue_size=32, device=device)
        z_base = F.normalize(torch.randn((17, 16), device=device), dim=1)
        bank.z[:17].copy_(z_base)
        bank.z[17:].copy_(z_base)
        bank.y.copy_(torch.arange(34, device=device) % 17)
        bank.y_oh.copy_(F.one_hot(bank.y, 17).float())
        bank.u[:17].fill_(0.04)
        bank.u[17:].fill_(0.95)
        bank._rebuild_class_index()

        log_c, _, c_cond, _ = bank.anchor_capacity_log_marginal(alpha=2.40)
        c_a = log_c.exp()
        cls_c = torch.stack([c_a[bank.y == c].sum() for c in range(17)])
        assert torch.allclose(cls_c, torch.full((17,), 1.0 / 17.0, device=device), atol=1e-6)
        clean_ratio = float(c_a[:17].mean().item() / c_a[17:].mean().item())
        assert clean_ratio > 8.0

        # Stationarity check on random batch
        zq_rand = F.normalize(torch.randn((40, 16), device=device), dim=1)
        _, _, _, _, _, st_fp = bank.solve_clean_ot(
            zq_rand, T_g=0.08, alpha=2.40, rho_ot=0.88, max_iters=60, proj_tol=1e-7,
            use_window=False, override_rho_cls=0.88,
        )
        assert st_fp["proj_res"] < 1e-5, f"Stationarity residual too high: {st_fp['proj_res']}"

        # Skewed batch: dual-scale OT must balance classes much better than flat column relaxation
        z_skew = torch.cat([z_base.repeat(24, 1), z_base[0:1].repeat(102, 1)], dim=0)
        _, _, _, _, _, st_flat = bank.solve_clean_ot(
            z_skew, T_g=0.08, alpha=2.40, rho_ot=0.88, max_iters=60, proj_tol=1e-5,
            use_window=False, override_rho_cls=0.88,
        )
        Q_u, q_star, pi, _, _, st_dual = bank.solve_clean_ot(
            z_skew, T_g=0.08, alpha=2.40, rho_ot=0.88, max_iters=60, proj_tol=1e-5,
            use_window=False,
        )
        assert st_dual["class_mass_l1"] < st_flat["class_mass_l1"] * 0.90
        assert torch.allclose(Q_u.sum(dim=1), torch.ones((len(z_skew),), device=device), atol=1e-5)
        assert torch.allclose(q_star.sum(dim=1), torch.ones((len(z_skew),), device=device), atol=1e-5)
        assert float(pi.min().item()) > 0.0 and float(pi.max().item()) <= 1.0 + 1e-6

        # Enqueue + checkpoint round-trip
        bank.enqueue_unlabeled(z_base)
        sd = bank.state_dict()
        bank2 = CleanDualScaleOTBank(n_l=34, dim=16, num_classes=17, momentum=0.4, u_queue_size=32, device=device)
        bank2.load_state_dict(sd)
        assert torch.equal(bank2.z, bank.z) and torch.equal(bank2.u, bank.u)
        assert torch.equal(bank2.z_queue, bank.z_queue) and bank2.u_filled == 17

    return dict(
        status="PASS",
        clean_to_noisy_ratio=round(clean_ratio, 3),
        skew_l1_flat_vs_dual=[round(st_flat["class_mass_l1"], 4), round(st_dual["class_mass_l1"], 4)],
        fp_proj_res=round(st_fp["proj_res"], 7),
    )
