"""Module 1: Prior-Debiased Joint Feature-Semantic Semi-Relaxed Optimal Transport (JS-OT v3)
with Stateless In-Window Class-Balanced Top-K_c Consensus + Cross-View SupCon helper.

Zero extra inference parameters, zero external DA/CPL running buffers:
  1) Window-prior de-biasing over the M=512 Sinkhorn query window prevents bloated classes
     from starving polyphase classes inside log_sem.
  2) Semi-relaxed Sinkhorn over all 1,122 true-labeled anchors with exact 1/17 class capacity.
  3) Stateless In-Window Class-Balanced Top-K_c Consensus caps over-confident dominant classes
     (e.g. FRANK/LFM) while admitting high-SNR sibling-competing classes (e.g. P2) into SupCon.
"""
import math

import torch
from torch.nn import functional as F


def norm_entropy(p: torch.Tensor, num_classes: int = 17) -> torch.Tensor:
    p_c = p.float().clamp_min(1e-12)
    return (-(p_c * torch.log(p_c)).sum(dim=1) / math.log(float(num_classes))).clamp(0.0, 1.0)


def cross_view_supcon_loss(z_query: torch.Tensor, z_key_detached: torch.Tensor,
                           labels: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
    zq = F.normalize(z_query.float(), dim=1)
    zk = F.normalize(z_key_detached.detach().float(), dim=1)
    n = len(zq)
    if n < 2:
        return zq.sum() * 0.0
    all_k = torch.cat((zq, zk), dim=0)
    all_y = torch.cat((labels, labels), dim=0)
    logits = (zq @ all_k.T) / float(temp)
    self_mask = torch.zeros((n, 2 * n), dtype=torch.bool, device=zq.device)
    self_mask[torch.arange(n, device=zq.device), torch.arange(n, device=zq.device)] = True
    logits = logits.masked_fill(self_mask, -1e4)
    pos_mask = (labels[:, None] == all_y[None, :]) & (~self_mask)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_cnt = pos_mask.sum(dim=1).clamp_min(1)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_cnt.float()
    return -mean_log_pos.mean()


class JSOTAnchorBank:
    """Stores all 1,122 true-labeled anchors (z_a, y_a, u_a) + FIFO unlabeled query window
    (z_queue, p_queue) and solves Prior-Debiased Joint Feature-Semantic Semi-Relaxed OT.
    """

    def __init__(self, n_l: int = 1122, dim: int = 80, num_classes: int = 17,
                 momentum: float = 0.40, u_queue_size: int = 415, device: str = "cuda"):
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

        self.z_queue = torch.zeros((self.u_queue_size, self.dim), device=device, dtype=torch.float32)
        self.p_queue = torch.full((self.u_queue_size, self.num_classes), 1.0 / self.num_classes,
                                  device=device, dtype=torch.float32)
        self.u_ptr = 0
        self.u_filled = 0

    @torch.inference_mode()
    def init_from_labeled(self, teacher, adapter, forward_train_fn):
        was_training = teacher.training
        teacher.eval()
        zs, us = [], []
        xl_all = adapter.x[adapter.lrows_gpu]
        for start in range(0, len(xl_all), 256):
            out = forward_train_fn(teacher, xl_all[start : start + 256])
            p_l = out["fusion"][:, : self.num_classes].float().softmax(dim=1)
            zs.append(F.normalize(out["z_gig"].float(), dim=1))
            us.append(norm_entropy(p_l, self.num_classes))
        self.z.copy_(torch.cat(zs, dim=0))
        self.u.copy_(torch.cat(us, dim=0))
        self.y.copy_(adapter.y_l)
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self.z_queue.zero_()
        self.p_queue.fill_(1.0 / self.num_classes)
        self.u_ptr = 0
        self.u_filled = 0
        if was_training:
            teacher.train()

    @torch.no_grad()
    def update_labeled(self, lidx: torch.Tensor, z_new: torch.Tensor, u_new: torch.Tensor):
        m = self.momentum
        zn = F.normalize(z_new.detach().float(), dim=1)
        self.z[lidx] = F.normalize(m * self.z[lidx] + (1.0 - m) * zn, dim=1)
        self.u[lidx] = (m * self.u[lidx] + (1.0 - m) * u_new.detach().float()).clamp(0.0, 1.0)

    @torch.no_grad()
    def enqueue_unlabeled(self, z_u_new: torch.Tensor, p_u_new: torch.Tensor):
        zn = F.normalize(z_u_new.detach().float(), dim=1)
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
    def anchor_capacity_log_marginal(self, alpha: float = 2.50):
        raw = torch.exp(-float(alpha) * self.u.float())
        sums = torch.stack([raw[self.y == c].sum() for c in range(self.num_classes)])
        c_a = (raw / sums[self.y].clamp_min(1e-12)) / float(self.num_classes)
        return torch.log(c_a.clamp_min(1e-12)), c_a

    @torch.no_grad()
    def solve_js_ot(
        self,
        z_u_batch: torch.Tensor,
        p_u_batch: torch.Tensor,
        T_g: float = 0.10,
        tau_sem: float = 0.05,
        sem_floor: float = 0.08,
        alpha: float = 2.50,
        rho_ot: float = 0.88,
        n_iters: int = 6,
        topk: int = 32,
        diff_beta: float = 0.50,
        con_class_frac: float = 0.38,
        con_conf_floor: float = 0.78,
        use_window: bool = True,
    ):
        b_u = len(z_u_batch)
        zn = F.normalize(z_u_batch.detach().float(), dim=1)
        pn = p_u_batch.detach().float()
        if use_window and self.u_filled > 0:
            z_q = torch.cat((zn, self.z_queue[: self.u_filled]), dim=0)
            p_q = torch.cat((pn, self.p_queue[: self.u_filled]), dim=0)
        else:
            z_q = zn
            p_q = pn
        m = len(z_q)

        # 1) Stateless bounded window-marginal prior de-biasing over M=512 Sinkhorn window
        p_mean = p_q.mean(dim=0, keepdim=True).clamp_min(1e-3)
        debias_ratio = ((1.0 / float(self.num_classes)) / p_mean).pow(0.60).clamp(0.65, 1.55)
        p_q_bal = p_q * debias_ratio
        p_q_bal = p_q_bal / p_q_bal.sum(dim=1, keepdim=True).clamp_min(1e-12)

        # 2) Joint feature-semantic semi-relaxed Sinkhorn OT
        log_c, _ = self.anchor_capacity_log_marginal(alpha=alpha)
        sim = z_q @ self.z.T
        if float(tau_sem) > 0.0:
            log_sem = torch.log(p_q_bal[:, self.y].clamp_min(float(sem_floor)))
            log_k = (sim + float(tau_sem) * log_sem) / float(T_g)
        else:
            log_k = sim / float(T_g)

        log_v = torch.zeros((self.n_l,), device=self.z.device, dtype=torch.float32)
        log_m = math.log(float(m))
        for _ in range(int(n_iters)):
            log_u = -log_m - torch.logsumexp(log_k + (log_v + log_c).unsqueeze(0), dim=1)
            log_col = torch.logsumexp(log_k + log_u.unsqueeze(1), dim=0)
            log_v = -float(rho_ot) * log_col

        log_a_win = log_k + (log_v + log_c).unsqueeze(0)
        k_eff = min(int(topk), self.n_l)
        top_v_w, top_idx_w = log_a_win.topk(k_eff, dim=1)
        top_w_w = F.softmax(top_v_w, dim=1)
        q_ot_w = (top_w_w.unsqueeze(-1) * self.y_oh[top_idx_w]).sum(dim=1)

        q_tilde_w = (1.0 - float(diff_beta)) * p_q_bal + float(diff_beta) * q_ot_w
        q_tilde_w = q_tilde_w / q_tilde_w.sum(dim=1, keepdim=True).clamp_min(1e-12)

        # 3) Stateless In-Window Class-Balanced Top-K_c Consensus for SupCon
        conf_w, yhat_w = q_tilde_w.max(dim=1)
        agree_w = (p_q_bal.argmax(dim=1) == q_ot_w.argmax(dim=1)) & (conf_w >= float(con_conf_floor))
        k_c = max(1, int(round(float(con_class_frac) * m / float(self.num_classes))))
        keep_w = torch.zeros((m,), dtype=torch.bool, device=self.z.device)
        for c in range(self.num_classes):
            idx_c = torch.nonzero(agree_w & (yhat_w == c), as_tuple=False).squeeze(1)
            if len(idx_c) <= k_c:
                keep_w[idx_c] = True
            else:
                top_loc = conf_w[idx_c].topk(k_c, largest=True).indices
                keep_w[idx_c[top_loc]] = True

        top_w = top_w_w[:b_u]
        top_idx = top_idx_w[:b_u]
        q_ot = q_ot_w[:b_u]
        pi = q_ot.max(dim=1).values
        p_u_bal = p_q_bal[:b_u]
        q_tilde = q_tilde_w[:b_u]
        con_mask = keep_w[:b_u]

        col_mass = torch.exp(log_v + log_c + log_col)
        cls_mass = torch.stack([col_mass[self.y == c].sum() for c in range(self.num_classes)])
        stats = dict(
            log_v_std=float(log_v.std(unbiased=False).item()),
            cls_mass_min=float(cls_mass.min().item()),
            cls_mass_max=float(cls_mass.max().item()),
            class_mass_l1=float((cls_mass - 1.0 / self.num_classes).abs().sum().item()),
        )
        return top_w, top_idx, q_ot, pi, p_u_bal, q_tilde, con_mask, stats

    def state_dict(self):
        return dict(
            z=self.z.cpu(),
            u=self.u.cpu(),
            y=self.y.cpu(),
            z_queue=self.z_queue.cpu(),
            p_queue=self.p_queue.cpu(),
            u_ptr=self.u_ptr,
            u_filled=self.u_filled,
        )

    def load_state_dict(self, sd):
        self.z.copy_(sd["z"].to(self.device))
        self.u.copy_(sd["u"].to(self.device))
        self.y.copy_(sd["y"].to(self.device))
        self.y_oh.copy_(F.one_hot(self.y, self.num_classes).float())
        self.z_queue.copy_(sd["z_queue"].to(self.device))
        self.p_queue.copy_(sd["p_queue"].to(self.device))
        self.u_ptr = int(sd["u_ptr"])
        self.u_filled = int(sd["u_filled"])


def run_unit_tests(device: str = "cpu") -> dict:
    with torch.random.fork_rng(devices=[] if device == "cpu" else [torch.cuda.current_device()]):
        torch.manual_seed(20261204)
        bank = JSOTAnchorBank(n_l=34, dim=16, num_classes=17, momentum=0.4, u_queue_size=16, device=device)
        z_base = F.normalize(torch.randn((17, 16), device=device), dim=1)
        bank.z[:17].copy_(z_base)
        bank.z[17:].copy_(z_base)
        bank.y.copy_(torch.arange(34, device=device) % 17)
        bank.y_oh.copy_(F.one_hot(bank.y, 17).float())
        bank.u[:17].fill_(0.05)
        bank.u[17:].fill_(0.95)

        log_c, c_a = bank.anchor_capacity_log_marginal(alpha=2.5)
        cls_c = torch.stack([c_a[bank.y == c].sum() for c in range(17)])
        assert torch.allclose(cls_c, torch.full((17,), 1.0 / 17.0, device=device), atol=1e-6)
        clean_ratio = float(c_a[:17].mean().item() / c_a[17:].mean().item())
        assert clean_ratio > 8.0

        # Semantic disambiguation on balanced batch across classes
        bank.z[1].copy_(bank.z[0])
        bank.z[18].copy_(bank.z[0])
        zq = bank.z.clone()
        pq = F.one_hot(bank.y, 17).float() * 0.96 + 0.04 / 17.0
        _, _, q_feat, _, _, _, _, _ = bank.solve_js_ot(zq, pq, T_g=0.10, tau_sem=0.0, topk=8, use_window=False)
        _, _, q_joint, _, _, _, _, _ = bank.solve_js_ot(zq, pq, T_g=0.10, tau_sem=0.05, topk=8, use_window=False)
        assert float(q_joint[0, 0].item()) > float(q_feat[0, 0].item()) + 0.15
        assert torch.allclose(q_joint.sum(dim=1), torch.ones(34, device=device), atol=1e-5)

        # Verify in-window per-class Top-K_c cap prevents bloated class flooding while admitting minority class
        # Restore distinct class directions first (since test above copied z[0] into z[1], z[18])
        bank.z[:17].copy_(z_base)
        bank.z[17:].copy_(z_base)
        # Base 34 balanced samples (2/class) + 8 extra bloated samples in class 2 -> m=42, k_c = round(0.40*42/17) = 1
        z_flood = torch.cat([bank.z[:34], bank.z[2:3].repeat(8, 1)], dim=0)
        p_base = F.one_hot(bank.y[:34], 17).float() * 0.84 + 0.16 / 17.0
        p_extra = F.one_hot(torch.full((8,), 2, device=device), 17).float() * 0.96 + 0.04 / 17.0
        p_flood = torch.cat([p_base, p_extra], dim=0)
        _, _, _, _, _, qt_f, cm_f, _ = bank.solve_js_ot(
            z_flood, p_flood, T_g=0.10, tau_sem=0.05, topk=2, con_class_frac=0.40, con_conf_floor=0.78, use_window=False
        )
        cls2_mask = qt_f.argmax(dim=1) == 2
        cls5_mask = qt_f.argmax(dim=1) == 5
        assert int((cm_f & cls2_mask).sum().item()) == 1 and int((cm_f & cls5_mask).sum().item()) == 1

        bank.enqueue_unlabeled(zq[:10], pq[:10])
        sd = bank.state_dict()
        bank2 = JSOTAnchorBank(n_l=34, dim=16, num_classes=17, momentum=0.4, u_queue_size=16, device=device)
        bank2.load_state_dict(sd)
        assert torch.equal(bank.z, bank2.z) and torch.equal(bank.p_queue, bank2.p_queue)

        zs = F.normalize(torch.randn((20, 16), device=device), dim=1).requires_grad_(True)
        zt = F.normalize(torch.randn((20, 16), device=device), dim=1)
        loss = cross_view_supcon_loss(zs, zt, torch.arange(20, device=device) % 5, temp=0.15)
        loss.backward()
        assert torch.isfinite(zs.grad).all() and zs.grad.count_nonzero() > 0

    return dict(
        status="PASS",
        class_capacity_exact=True,
        clean_to_noisy_ratio=round(clean_ratio, 3),
        semantic_disambiguation_verified=True,
        window_balanced_topk_verified=True,
        roundtrip_exact=True,
        supcon_grad_finite=True,
    )


if __name__ == "__main__":
    import json
    print(json.dumps(run_unit_tests("cuda" if torch.cuda.is_available() else "cpu"), indent=2))
