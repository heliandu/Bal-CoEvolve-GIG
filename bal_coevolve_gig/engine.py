"""Bal-CoEvolve-GIG training engine: TG-POG, B-CPL, FP-OLC, evaluation, and pseudo-pool audit."""
import numpy as np
import torch
from torch.nn import functional as F

from .data import EVAL_BATCH, augment_iq, normalized
from .metrics import rich_metrics, risk_coverage_auc
from .models.gig import NUM_CLASSES, forward_gig, update_ema


def cross_view_supcon_loss(z_query, z_key_detached, labels, temp=0.15):
    zq = F.normalize(z_query.float(), dim=1)
    zk = F.normalize(z_key_detached.detach().float(), dim=1)
    n = len(zq)
    if n < 2:
        return zq.sum() * 0.0
    all_k = torch.cat((zq, zk), dim=0)
    all_y = torch.cat((labels, labels), dim=0)
    logits = (zq @ all_k.T) / temp
    self_mask = torch.zeros((n, 2 * n), dtype=torch.bool, device=zq.device)
    self_mask[torch.arange(n, device=zq.device), torch.arange(n, device=zq.device)] = True
    logits = logits.masked_fill(self_mask, -1e4)
    pos_mask = (labels[:, None] == all_y[None, :]) & (~self_mask)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_cnt = pos_mask.sum(dim=1).clamp_min(1)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_cnt.float()
    return -mean_log_pos.mean()


class BalCoEvolveState:
    """Maintains TG-POG pure labeled anchor queue Q_L and B-CPL online DA / CPL statistics."""

    def __init__(self, config: dict, per_class=16, dim=64, device="cuda"):
        self.config = config
        self.k = int(per_class)
        self.dim = int(dim)
        self.device = device
        self.z = F.normalize(torch.randn((NUM_CLASSES, self.k, self.dim), device=device), dim=-1)
        self.ptr = torch.zeros((NUM_CLASSES,), dtype=torch.long, device=device)
        self.y = torch.arange(NUM_CLASSES, device=device)[:, None].expand(NUM_CLASSES, self.k).reshape(-1).contiguous()
        self.onehot = F.one_hot(self.y, NUM_CLASSES).float()
        self.p_bar = torch.full((NUM_CLASSES,), 1.0 / NUM_CLASSES, dtype=torch.float32, device=device)
        self.class_pass_ema = torch.zeros((NUM_CLASSES,), dtype=torch.float32, device=device)
        self.updates = 0
        self.initialized = False

    @torch.inference_mode()
    def init_from_labeled(self, teacher, adapter):
        was_training = teacher.training
        teacher.eval()
        z_chunks = []
        for start in range(0, len(adapter.lrows), 512):
            idx = adapter.lrows_gpu[start : start + 512]
            z_chunks.append(F.normalize(forward_gig(teacher, adapter.x[idx])["z_gig"].float(), dim=1))
        z_l = torch.cat(z_chunks, dim=0)
        y_l = adapter.y_l
        for c in range(NUM_CLASSES):
            zc = z_l[y_l == c]
            n_c = len(zc)
            if n_c >= self.k:
                self.z[c].copy_(zc[: self.k])
            elif n_c > 0:
                rep = (self.k + n_c - 1) // n_c
                self.z[c].copy_(zc.repeat(rep, 1)[: self.k])
        self.ptr.zero_()
        self.p_bar.fill_(1.0 / NUM_CLASSES)
        self.class_pass_ema.zero_()
        self.updates = 0
        self.initialized = True
        if was_training:
            teacher.train()

    @torch.no_grad()
    def enqueue_labeled(self, z_l, y_l):
        z_norm = F.normalize(z_l.detach().float(), dim=1)
        for c in y_l.unique():
            ci = int(c.item())
            zc = z_norm[y_l == ci]
            for row in zc:
                p = int(self.ptr[ci].item())
                self.z[ci, p].copy_(row)
                self.ptr[ci] = (p + 1) % self.k

    @torch.no_grad()
    def align_distribution(self, p_u):
        ratio = ((1.0 / NUM_CLASSES) / self.p_bar.clamp_min(1e-3)).pow(self.config["da_power"])
        p_da = p_u * ratio.unsqueeze(0)
        return p_da / p_da.sum(dim=1, keepdim=True).clamp_min(1e-12)

    @torch.no_grad()
    def update_da(self, p_u_mean):
        ema = self.config["da_ema"]
        self.p_bar.mul_(ema).add_(p_u_mean.detach().float(), alpha=1.0 - ema)
        self.p_bar.div_(self.p_bar.sum().clamp_min(1e-12))

    @torch.no_grad()
    def get_cpl_thresholds(self):
        max_v = float(self.class_pass_ema.max().item())
        if self.updates < 20 or max_v < 1e-4:
            return torch.full((NUM_CLASSES,), self.config["cpl_tau_max"], dtype=torch.float32, device=self.device)
        beta = (self.class_pass_ema / max_v).clamp(0.0, 1.0)
        mapped = beta / (2.0 - beta)
        return self.config["cpl_tau_min"] + (self.config["cpl_tau_max"] - self.config["cpl_tau_min"]) * mapped

    @torch.no_grad()
    def update_cpl(self, y_hat, high_pass_mask):
        n = max(1, len(y_hat))
        counts = torch.bincount(y_hat[high_pass_mask], minlength=NUM_CLASSES).float() / float(n)
        if self.updates == 0:
            self.class_pass_ema.copy_(counts)
        else:
            self.class_pass_ema.mul_(self.config["cpl_ema"]).add_(counts, alpha=1.0 - self.config["cpl_ema"])
        self.updates += 1

    def flat_z(self):
        return self.z.reshape(NUM_CLASSES * self.k, self.dim)

    def state_dict(self):
        return dict(
            z=self.z.cpu(),
            ptr=self.ptr.cpu(),
            p_bar=self.p_bar.cpu(),
            class_pass_ema=self.class_pass_ema.cpu(),
            updates=self.updates,
            initialized=self.initialized,
        )

    def load_state_dict(self, d):
        self.z.copy_(d["z"].to(self.device))
        self.ptr.copy_(d["ptr"].to(self.device))
        self.p_bar.copy_(d["p_bar"].to(self.device))
        self.class_pass_ema.copy_(d["class_pass_ema"].to(self.device))
        self.updates = int(d["updates"])
        self.initialized = bool(d["initialized"])


def compute_topo_authority(h_topo_u, config: dict):
    mu = h_topo_u.mean()
    sd = h_topo_u.std(unbiased=False).clamp_min(1e-4)
    z_score = -(h_topo_u - mu) / sd
    lo, hi = config["topo_rel_min"], config["topo_rel_max"]
    return lo + (hi - lo) * torch.sigmoid(z_score)


def train_step(
    model,
    teacher,
    opt,
    scaler,
    aug,
    noise,
    adapter,
    l_ids,
    u_ids,
    weight,
    ramp,
    done,
    state: BalCoEvolveState,
    spec: dict,
    config: dict,
    smoke: bool = False,
):
    x_l, y_l = adapter.labeled_batch(l_ids)
    x_u = adapter.unlabeled_batch(u_ids)
    n_l = len(y_l)
    x_all = torch.cat((x_l, x_u), dim=0)
    n_all = len(x_all)
    n_u = n_all - n_l

    s_view = augment_iq(x_all, aug)
    t_view = augment_iq(x_all, aug)
    weak_u = s_view[n_l:]
    eps = torch.randn(weak_u.shape, device=weak_u.device, generator=noise)
    rms = weak_u.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    strong_u = normalized(weak_u + config["student_extra_noise"] * rms * eps)
    student_in = torch.cat((s_view[:n_l], strong_u), dim=0)

    use_tg_pog = spec["use_tg_pog"]
    use_b_cpl = spec["use_b_cpl"]
    use_fp_olc = spec["use_fp_olc"]

    with torch.no_grad():
        out_t = forward_gig(teacher, t_view)
        p_t_all = out_t["fusion"][:, :NUM_CLASSES].softmax(dim=1).float()
        z_t_all = F.normalize(out_t["z_gig"].float(), dim=1)
        h_topo_u = out_t["h_topo"][n_l:].float()

        e_l = F.one_hot(y_l, NUM_CLASSES).float()
        p_u_raw = p_t_all[n_l:]
        p_u_da = state.align_distribution(p_u_raw) if use_b_cpl else p_u_raw

        z_u_t = z_t_all[n_l:]
        ar_u = torch.arange(n_u, device="cuda")

        if use_tg_pog:
            z_q = state.flat_z().detach()
            e_q = state.onehot
            Z_g = torch.cat((z_t_all[:n_l], z_t_all[n_l:], z_q), dim=0)
            P_g = torch.cat((e_l, p_u_da, e_q), dim=0)
            rel_u = compute_topo_authority(h_topo_u, config)
            rel_g = torch.cat(
                (torch.ones((n_l,), device="cuda"), rel_u, torch.ones((len(z_q),), device="cuda")), dim=0
            )
            sim_u_g = z_u_t @ Z_g.T
            sim_u_g[ar_u, ar_u + n_l] = -1e4
            sem_u_g = (p_u_da @ P_g.T).clamp_min(1e-4)
            logits_ssl = (
                (sim_u_g / config["outer_feat_temp"])
                + torch.log(sem_u_g)
                + torch.log(rel_g.clamp_min(1e-4)).unsqueeze(0)
            )
            logits_ssl[ar_u, ar_u + n_l] = -1e4
        else:
            Z_g = torch.cat((z_t_all[:n_l], z_t_all[n_l:]), dim=0)
            P_g = torch.cat((e_l, p_u_da), dim=0)
            rel_u = torch.ones((n_u,), device="cuda")
            sim_u_g = z_u_t @ Z_g.T
            sim_u_g[ar_u, ar_u + n_l] = -1e4
            logits_ssl = sim_u_g / config["outer_feat_temp"]
            logits_ssl[ar_u, ar_u + n_l] = -1e4

        top_v, top_i = logits_ssl.topk(config["outer_topk"], dim=1)
        top_w = F.softmax(top_v, dim=1)
        a_out_ssl = torch.zeros_like(sim_u_g)
        a_out_ssl.scatter_(1, top_i, top_w)

        p_diff = a_out_ssl @ P_g
        p_tilde_raw = (1.0 - config["diff_alpha"]) * p_u_raw + config["diff_alpha"] * p_diff
        p_tilde_raw = p_tilde_raw / p_tilde_raw.sum(dim=1, keepdim=True).clamp_min(1e-12)

        l1_shift = (p_u_raw - p_tilde_raw).abs().sum(dim=1)
        if use_b_cpl:
            stab_w = torch.exp(-config["stab_eta"] * l1_shift)
            p_tilde_bal = state.align_distribution(p_tilde_raw)
            conf_bal, y_bal = p_tilde_bal.max(dim=1)
            tau_c = state.get_cpl_thresholds()
            high_pass = conf_bal >= config["cpl_tau_max"]
            pass_mask = conf_bal >= tau_c[y_bal]
            w_u = stab_w * pass_mask.float()
            state.update_da(p_tilde_raw.mean(dim=0))
            state.update_cpl(y_bal, high_pass)
        else:
            stab_w = torch.ones_like(l1_shift)
            p_tilde_bal = p_tilde_raw
            conf_bal, y_bal = p_tilde_bal.max(dim=1)
            tau_c = torch.full((NUM_CLASSES,), config["cpl_tau_max"], dtype=torch.float32, device="cuda")
            pass_mask = conf_bal >= config["cpl_tau_max"]
            w_u = pass_mask.float()

        if use_tg_pog:
            state.enqueue_labeled(z_t_all[:n_l], y_l)

    opt.zero_grad(set_to_none=True)
    out_s = forward_gig(model, student_in)
    logits, other = out_s["fusion"].split(NUM_CLASSES, dim=1)
    z_s_all = out_s["z_gig"].float()
    z_s_u_norm = F.normalize(z_s_all[n_l:], dim=1)

    supervised = F.cross_entropy(logits[:n_l], y_l, reduction="sum") / n_all
    consistency = (other.softmax(dim=1) - p_t_all.detach()).square().mean()
    matching = F.mse_loss(logits, other)

    log_p_s_u = F.log_softmax(logits[n_l:].float(), dim=1)
    ce_soft_u = -(p_tilde_bal.detach() * log_p_s_u).sum(dim=1)
    pl_loss = config["pl_weight"] * ramp * ((ce_soft_u * w_u).sum() / n_all)

    if pass_mask.any():
        idx_u_sel = torch.nonzero(pass_mask, as_tuple=False).squeeze(1) + n_l
        idx_sup = torch.cat((torch.arange(n_l, device="cuda"), idx_u_sel), dim=0)
        y_sup = torch.cat((y_l, y_bal[pass_mask]), dim=0)
    else:
        idx_sup = torch.arange(n_l, device="cuda")
        y_sup = y_l
    metric_loss = config["metric_loss_weight"] * cross_view_supcon_loss(
        z_s_all[idx_sup], z_t_all[idx_sup], y_sup, temp=config["metric_temp"]
    )

    if use_fp_olc:
        sim_s_g = (z_s_u_norm @ Z_g.detach().T) / config["outer_stu_temp"]
        sim_s_g[ar_u, ar_u + n_l] = -1e4
        log_a_out_s = F.log_softmax(sim_s_g, dim=1)
        outer_link_loss = config["outer_link_weight"] * ramp * (
            -(a_out_ssl.detach() * (log_a_out_s - torch.log(a_out_ssl.detach().clamp_min(1e-8)))).sum(dim=1).mean()
        )
    else:
        outer_link_loss = torch.zeros((), device="cuda", dtype=torch.float32)

    loss = (
        supervised
        + weight * consistency
        + config["matching_weight"] * matching
        + pl_loss
        + metric_loss
        + outer_link_loss
    )
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss in {spec['desc']}")

    if smoke:
        check_params = [
            ("fusion.classifier", model.heads["fusion"].classifier.weight),
            ("fusion.consistency", model.heads["fusion"].consistency.weight),
            ("gig_projector.last", model.gig_projector[-1].weight),
        ]
        if spec["use_inner_gnn"]:
            check_params.extend([
                ("inner_gnn.lin1", model.inner_gnn.lin1.weight),
                ("inner_gnn.lin2", model.inner_gnn.lin2.weight),
                ("inner_gnn.res_scale", model.inner_gnn.res_scale),
            ])
        for name, param in check_params:
            g = torch.autograd.grad(loss, param, retain_graph=True)[0]
            assert torch.isfinite(g).all() and g.count_nonzero() > 0, f"Zero/nonfinite grad on {name}"

    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    prev_scale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = scaler.get_scale() < prev_scale
    if not skipped:
        update_ema(model, teacher, done + 1, ema_decay=config["ema"])

    return dict(
        sup=float(supervised),
        cons=float(consistency),
        pl=float(pl_loss),
        metric=float(metric_loss),
        outer_link=float(outer_link_loss),
        total=float(loss),
        skipped=int(skipped),
        sel_rate=float(pass_mask.float().mean().item()),
        mean_stab_w=float(stab_w.mean().item()),
        rel_u_min=float(rel_u.min().item()),
        rel_u_mean=float(rel_u.mean().item()),
        rel_u_max=float(rel_u.max().item()),
        p_bar_min=float(state.p_bar.min().item()),
        p_bar_max=float(state.p_bar.max().item()),
        tau_min=float(tau_c.min().item()),
        tau_max=float(tau_c.max().item()),
    )


@torch.inference_mode()
def evaluate_gig_model(model, d):
    model.eval()
    chunks = []
    for x in d.val.split(EVAL_BATCH):
        chunks.append(forward_gig(model, x)["fusion"][:, :NUM_CLASSES].softmax(dim=1).cpu())
    q = torch.cat(chunks).numpy()
    assert np.isfinite(q).all()
    m = rich_metrics(d, q)
    pred = dict(id=d.val_ids, predicted=q.argmax(1), probability=q)
    gt6 = d.snr > -6
    le6 = d.snr <= -6
    hit = pred["predicted"] == d.truth
    m["gt_m6"] = float(hit[gt6].mean())
    m["le_m6"] = float(hit[le6].mean())
    return m, pred


def summarize_pseudo_selection(sel_mask, y_hat, scores, truth=None, snr=None):
    n_total = len(sel_mask)
    n_sel = int(sel_mask.sum())
    sel_y = y_hat[sel_mask]
    counts = np.bincount(sel_y, minlength=NUM_CLASSES) if n_sel > 0 else np.zeros(NUM_CLASSES, dtype=np.int64)
    out = dict(
        n_total=int(n_total),
        n_selected=n_sel,
        coverage=round(float(n_sel / max(n_total, 1)), 4),
        min_class_n=int(counts.min()),
        max_class_n=int(counts.max()),
        class_std=round(float(counts.std()), 2),
        class_counts=counts.tolist(),
    )
    if truth is not None:
        correct = y_hat == truth
        out["aurc_score"] = round(risk_coverage_auc(scores, correct), 5)
        if n_sel > 0:
            out["purity"] = round(float(correct[sel_mask].mean()), 4)
            per_cls_pur = []
            for c in range(NUM_CLASSES):
                mc = sel_mask & (y_hat == c)
                per_cls_pur.append(round(float(correct[mc].mean()), 4) if mc.any() else 0.0)
            out["min_class_purity"] = round(float(min(per_cls_pur)), 4)
        else:
            out["purity"] = 0.0
            out["min_class_purity"] = 0.0
        if snr is not None:
            for tag, mask_snr in (("gt_m6", snr > -6), ("le_m6", snr <= -6), ("low_lem8", snr <= -8)):
                m_sub = sel_mask & mask_snr
                out[f"{tag}_coverage"] = round(float(m_sub.sum() / max(mask_snr.sum(), 1)), 4)
                out[f"{tag}_purity"] = round(float(correct[m_sub].mean()), 4) if m_sub.any() else 0.0
    return out


@torch.inference_mode()
def audit_pseudo_pool(teacher, adapter, d, state: BalCoEvolveState, spec: dict, config: dict, save_dir):
    teacher.eval()
    use_tg_pog = spec["use_tg_pog"]
    use_b_cpl = spec["use_b_cpl"]

    if use_tg_pog:
        Z_anc = state.flat_z()
        E_anc = state.onehot
    else:
        z_chunks = []
        for start in range(0, len(adapter.lrows), 512):
            idx = adapter.lrows_gpu[start : start + 512]
            z_chunks.append(F.normalize(forward_gig(teacher, adapter.x[idx])["z_gig"].float(), dim=1))
        Z_anc = torch.cat(z_chunks, dim=0)
        E_anc = F.one_hot(adapter.y_l, NUM_CLASSES).float()

    tau_c = (
        state.get_cpl_thresholds().cpu().numpy()
        if use_b_cpl
        else np.full((NUM_CLASSES,), config["cpl_tau_max"], dtype=np.float32)
    )

    def _extract(x_tensor):
        n = len(x_tensor)
        p_tildes, scores_list = [], []
        for start in range(0, n, 1024):
            xb = x_tensor[start : start + 1024].cuda(non_blocking=True)
            o = forward_gig(teacher, xb)
            zq = F.normalize(o["z_gig"].float(), dim=1)
            pq_raw = o["fusion"][:, :NUM_CLASSES].softmax(dim=1).float()
            pq_da = state.align_distribution(pq_raw) if use_b_cpl else pq_raw
            sim = zq @ Z_anc.T
            if use_tg_pog:
                sem = (pq_da @ E_anc.T).clamp_min(1e-4)
                l_ssl = (sim / config["outer_feat_temp"]) + torch.log(sem)
            else:
                l_ssl = sim / config["outer_feat_temp"]
            tv, ti = l_ssl.topk(config["outer_topk"], dim=1)
            tw = F.softmax(tv, dim=1)
            a_out = torch.zeros_like(sim)
            a_out.scatter_(1, ti, tw)
            p_diff = a_out @ E_anc
            pt_raw = (1.0 - config["diff_alpha"]) * pq_raw + config["diff_alpha"] * p_diff
            pt_raw = pt_raw / pt_raw.sum(dim=1, keepdim=True).clamp_min(1e-12)
            if use_b_cpl:
                stab = torch.exp(-config["stab_eta"] * (pq_raw - pt_raw).abs().sum(dim=1))
                pt_bal = state.align_distribution(pt_raw)
            else:
                stab = torch.ones((len(xb),), device="cuda")
                pt_bal = pt_raw
            p_tildes.append(pt_bal.cpu().numpy())
            scores_list.append((pt_bal.max(dim=1).values * stab).cpu().numpy())
        p_bal = np.concatenate(p_tildes, axis=0)
        scores = np.concatenate(scores_list, axis=0)
        conf = p_bal.max(axis=1)
        y_hat = p_bal.argmax(axis=1)
        sel = conf >= tau_c[y_hat]
        return dict(sel=sel, y_hat=y_hat.astype(np.int64), scores=scores.astype(np.float32), probs=p_bal.astype(np.float32))

    val_res = _extract(d.val)
    val_stats = summarize_pseudo_selection(val_res["sel"], val_res["y_hat"], val_res["scores"], truth=d.truth, snr=d.snr)
    u_res = _extract(adapter.x[adapter.urows_gpu])
    u_stats = summarize_pseudo_selection(u_res["sel"], u_res["y_hat"], u_res["scores"])
    np.savez_compressed(
        save_dir / "gig_pseudo_pool.npz",
        urows=adapter.urows,
        selected_mask=u_res["sel"],
        pseudo_label=u_res["y_hat"],
        score=u_res["scores"],
        probability=u_res["probs"],
    )
    return dict(val_pseudo_audit=val_stats, train_u_pool=u_stats, tau_c=[round(float(v), 4) for v in tau_c])
