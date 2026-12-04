"""Core UCOT-SSL training step, Clean-BN EMA update, evaluation, preflight, and replay audit."""
from copy import deepcopy
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .config import ARM_NAME, BASE_SEED, CONFIG, FUSED_DIM, NUM_CLASSES
from .data import EVAL_BATCH, augment_iq, normalized, restore_rng, rng_state, save_pt
from .metrics import rich_metrics, risk_coverage_auc
from .models import ThreeHeadModel, tfi
from .ot_bank import UncertaintyCostOTAnchorBank, norm_entropy, unit_test_ucot


def forward_model(net, iq: torch.Tensor) -> dict:
    """Native single-head forward pass returning fusion logits [B, 17] and pooled feature h80 [B, 80]."""
    with torch.amp.autocast("cuda", dtype=torch.float16):
        iq_tokens = net.iq_branch(iq)
        spec = tfi(iq)
        tfi_tokens = net.tfi_branch(spec)
    if iq_tokens.shape[1:] != (80, 64) or tfi_tokens.shape[1:] != (32, 4, 80):
        raise ValueError(f"Unexpected token layout: {iq_tokens.shape}, {tfi_tokens.shape}")
    with torch.amp.autocast("cuda", enabled=False):
        a = net.view_norms[0](iq_tokens.float().transpose(1, 2))
        b = net.view_norms[1](tfi_tokens.float().reshape(len(iq), 128, 80))
        fused, _, _ = net.fusion(net.embedding(a, b))
        h80 = fused.mean(dim=1)
        logits = net.heads["fusion"](net.fusion_projector(h80))
        return dict(fusion=logits, h80=h80)


@torch.no_grad()
def update_ema(model, teacher, step: int, ema_decay: float = CONFIG["ema"]) -> float:
    """Parameter-only EMA update; teacher preserves its independent clean-view BN buffers."""
    alpha = min(float(ema_decay), 1.0 - 1.0 / float(step + 1))
    for online, moving in zip(model.parameters(), teacher.parameters()):
        moving.lerp_(online, 1.0 - alpha)
    return alpha


def init_models(weights: dict):
    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)
    torch.manual_seed(BASE_SEED)
    torch.cuda.manual_seed_all(BASE_SEED)

    model = ThreeHeadModel(BASE_SEED).cuda()
    model.load_state_dict(weights, strict=True)
    teacher = deepcopy(model).requires_grad_(False)
    opt = torch.optim.SGD(
        model.parameters(), lr=CONFIG["initial_lr"], momentum=0.9, weight_decay=2e-4, nesterov=True
    )
    scaler = torch.cuda.amp.GradScaler(init_scale=128)
    aug = torch.Generator(device="cuda").manual_seed(BASE_SEED + 62000)
    noise = torch.Generator(device="cuda").manual_seed(BASE_SEED + 1000)
    return model, teacher, opt, scaler, aug, noise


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
    ramp: float,
    done: int,
    bank: UncertaintyCostOTAnchorBank,
    smoke: bool = False,
) -> dict:
    x_l, y_l, lidx = adapter.labeled_batch(l_ids)
    x_u = adapter.unlabeled_batch(u_ids)
    n_l = len(y_l)
    x_all = torch.cat((x_l, x_u), dim=0)
    n_all = len(x_all)

    s_view = augment_iq(x_all, aug)
    t_view = augment_iq(x_all, aug)
    weak_u = s_view[n_l:]
    eps = torch.randn(weak_u.shape, device=weak_u.device, generator=noise)
    rms = weak_u.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    strong_u = normalized(weak_u + CONFIG["student_extra_noise"] * rms * eps)
    student_in = torch.cat((s_view[:n_l], strong_u), dim=0)

    # Teacher processes CLEAN t_view in train() mode -> clean BN running statistics
    with torch.no_grad():
        out_t = forward_model(teacher, t_view)
        p_t_all = out_t["fusion"].softmax(dim=1).float()
        z_t_all = F.normalize(out_t["h80"].float(), dim=1)
        u_t_all = norm_entropy(p_t_all)

        p_l_t = p_t_all[:n_l]
        p_u_raw = p_t_all[n_l:]
        z_u_t = z_t_all[n_l:]
        u_u_t = u_t_all[n_l:]

        top_w, top_idx, q_g, pi, ot_stats = bank.solve_ucot(
            z_u_t,
            T_g=CONFIG["ot_T_g"],
            alpha=CONFIG["ot_alpha"],
            rho_ot=CONFIG["ot_rho"],
            n_iters=CONFIG["ot_iters"],
            topk=CONFIG["ot_topk"],
            use_window=True,
        )

        q_tilde = (1.0 - CONFIG["diff_beta"]) * p_u_raw + CONFIG["diff_beta"] * q_g
        q_tilde = q_tilde / q_tilde.sum(dim=1, keepdim=True).clamp_min(1e-12)
        l1_gap = (p_u_raw - q_g).abs().sum(dim=1)
        g_agree = torch.exp(-CONFIG["agree_eta"] * l1_gap)
        w_sem = (pi * g_agree).clamp(0.0, 1.0)
        q_mse_target = torch.cat((p_l_t, q_tilde), dim=0)

        bank.update_labeled(lidx, z_t_all[:n_l], u_t_all[:n_l])
        bank.enqueue_unlabeled(z_u_t)

    opt.zero_grad(set_to_none=True)
    out_s = forward_model(model, student_in)
    logits_s = out_s["fusion"]
    p_s_all = logits_s.float().softmax(dim=1)
    z_s_u = F.normalize(out_s["h80"][n_l:].float(), dim=1)

    # Loss 1: Supervised anchor CE on labeled batch
    loss_sup = F.cross_entropy(logits_s[:n_l], y_l, reduction="sum") / float(n_all)

    # Loss 2: Unified OT-anchored bounded semantic consistency (Brier/MSE + continuous soft CE)
    loss_mse = CONFIG["lambda_mse"] * ramp * (p_s_all - q_mse_target.detach()).square().mean()
    log_p_s_u = F.log_softmax(logits_s[n_l:].float(), dim=1)
    ce_soft_u = -(q_tilde.detach() * log_p_s_u).sum(dim=1)
    loss_soft_ce = CONFIG["lambda_soft_ce"] * ramp * ((ce_soft_u * w_sem.detach()).sum() / float(n_all))
    loss_sem = loss_mse + loss_soft_ce

    # Loss 3: 100% unlabeled OT anchor-relational structural consistency KL(sg(A^w) || A^s)
    sim_s_anc = (z_s_u @ bank.z.detach().T) / float(CONFIG["rel_T_s"])
    log_a_s = F.log_softmax(sim_s_anc, dim=1)
    log_a_s_top = log_a_s.gather(1, top_idx)
    kl_rel = -(top_w.detach() * (log_a_s_top - torch.log(top_w.detach().clamp_min(1e-8)))).sum(dim=1)
    loss_rel = CONFIG["lambda_rel"] * ramp * kl_rel.mean()

    loss = loss_sup + loss_sem + loss_rel
    if not torch.isfinite(loss):
        raise FloatingPointError(
            f"Nonfinite loss in UCOT-SSL: sup={loss_sup.item()}, mse={loss_mse.item()}, "
            f"ce={loss_soft_ce.item()}, rel={loss_rel.item()}"
        )

    if smoke:
        assert logits_s.shape == (n_all, NUM_CLASSES)
        check_params = [
            ("heads.fusion.weight", model.heads["fusion"].weight),
            ("fusion.attention.q.weight", model.fusion.attention.q.weight),
            ("iq_branch.stem.1.weight", model.iq_branch.stem[1].weight),
            ("tfi_branch.stem.1.weight", model.tfi_branch.stem[1].weight),
        ]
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
        update_ema(model, teacher, done + 1, CONFIG["ema"])

    return dict(
        sup=float(loss_sup.item()),
        mse=float(loss_mse.item()),
        soft_ce=float(loss_soft_ce.item()),
        sem=float(loss_sem.item()),
        rel=float(loss_rel.item()),
        total=float(loss.item()),
        skipped=int(skipped),
        pi_mean=float(pi.mean().item()),
        agree_mean=float(g_agree.mean().item()),
        w_sem_mean=float(w_sem.mean().item()),
        l1_gap_mean=float(l1_gap.mean().item()),
        u_u_mean=float(u_u_t.mean().item()),
        u_anc_mean=float(bank.u.mean().item()),
        **ot_stats,
    )


@torch.inference_mode()
def evaluate_model(model, d):
    model.eval()
    chunks = []
    for x in d.val.split(EVAL_BATCH):
        chunks.append(forward_model(model, x)["fusion"].softmax(dim=1).cpu())
    q = torch.cat(chunks).numpy()
    assert np.isfinite(q).all()
    m = rich_metrics(d, q)
    pred = dict(id=d.val_ids, predicted=q.argmax(1), probability=q)
    hit = pred["predicted"] == d.truth
    m["gt_m6"] = float(hit[d.snr > -6].mean())
    m["le_m6"] = float(hit[d.snr <= -6].mean())
    u_ent = -(np.clip(q, 1e-12, 1.0) * np.log(np.clip(q, 1e-12, 1.0))).sum(axis=1) / math.log(NUM_CLASSES)
    m["aurc_ent"] = float(risk_coverage_auc(1.0 - u_ent, hit))
    m["u_mean"] = float(u_ent.mean())
    return m, pred


@torch.inference_mode()
def audit_ucot_val(teacher, bank: UncertaintyCostOTAnchorBank, d) -> dict:
    """Offline diagnostic on full 37,400 Val set comparing UCOT (rho=0.75) vs row-Softmax (rho=0)."""
    was_training = teacher.training
    teacher.eval()
    zs, ps = [], []
    for s in range(0, len(d.val), 1024):
        out = forward_model(teacher, d.val[s : s + 1024])
        zs.append(F.normalize(out["h80"].float(), dim=1))
        ps.append(out["fusion"].softmax(dim=1).float())
    if was_training:
        teacher.train()

    zv = torch.cat(zs, dim=0)
    pv = torch.cat(ps, dim=0)
    perm = torch.as_tensor(np.random.default_rng(20261203).permutation(len(zv)), device="cuda")
    inv_perm = torch.argsort(perm)
    zv_s = zv[perm]

    q_ot_chunks, q_sm_chunks, pi_chunks = [], [], []
    for s in range(0, len(zv_s), 512):
        zb = zv_s[s : s + 512]
        _, _, q_ot_b, pi_b, _ = bank.solve_ucot(
            zb, T_g=CONFIG["ot_T_g"], alpha=CONFIG["ot_alpha"], rho_ot=CONFIG["ot_rho"],
            n_iters=CONFIG["ot_iters"], topk=CONFIG["ot_topk"], use_window=False,
        )
        _, _, q_sm_b, _, _ = bank.solve_ucot(
            zb, T_g=CONFIG["ot_T_g"], alpha=CONFIG["ot_alpha"], rho_ot=0.0,
            n_iters=1, topk=CONFIG["ot_topk"], use_window=False,
        )
        q_ot_chunks.append(q_ot_b)
        q_sm_chunks.append(q_sm_b)
        pi_chunks.append(pi_b)

    q_ot = torch.cat(q_ot_chunks, dim=0)[inv_perm]
    q_sm = torch.cat(q_sm_chunks, dim=0)[inv_perm]
    pi_ot = torch.cat(pi_chunks, dim=0)[inv_perm]
    agree = torch.exp(-CONFIG["agree_eta"] * (pv - q_ot).abs().sum(dim=1))
    w_sem = (pi_ot * agree).cpu().numpy()

    p_np = pv.cpu().numpy()
    q_ot_np = q_ot.cpu().numpy()
    q_sm_np = q_sm.cpu().numpy()
    bl_np = (1.0 - CONFIG["diff_beta"]) * p_np + CONFIG["diff_beta"] * q_ot_np

    y = d.truth
    lo = d.snr <= -8
    vlo = d.snr <= -10
    hi = d.snr >= 0
    ok_m = p_np.argmax(1) == y
    ok_ot = q_ot_np.argmax(1) == y
    ok_sm = q_sm_np.argmax(1) == y
    ok_bl = bl_np.argmax(1) == y
    cnt_ot = np.bincount(q_ot_np.argmax(1), minlength=NUM_CLASSES)
    cnt_sm = np.bincount(q_sm_np.argmax(1), minlength=NUM_CLASSES)

    return dict(
        model_acc=round(float(ok_m.mean()), 4),
        ucot_graph_acc=round(float(ok_ot.mean()), 4),
        row_softmax_graph_acc=round(float(ok_sm.mean()), 4),
        ucot_blend_acc=round(float(ok_bl.mean()), 4),
        ucot_low_acc=round(float(ok_ot[lo].mean()), 4),
        row_softmax_low_acc=round(float(ok_sm[lo].mean()), 4),
        ucot_class_std=round(float(cnt_ot.std()), 2),
        row_softmax_class_std=round(float(cnt_sm.std()), 2),
        net_ucot_vs_model=int((~ok_m & ok_ot).sum() - (ok_m & ~ok_ot).sum()),
        net_blend_vs_model=int((~ok_m & ok_bl).sum() - (ok_m & ~ok_bl).sum()),
        w_sem_high_snr=round(float(w_sem[hi].mean()), 4),
        w_sem_low_snr=round(float(w_sem[lo].mean()), 4),
        w_sem_vlow_snr=round(float(w_sem[vlo].mean()), 4),
        anchor_u_min=round(float(bank.u.min().item()), 4),
        anchor_u_med=round(float(bank.u.median().item()), 4),
        anchor_u_max=round(float(bank.u.max().item()), 4),
    )


def run_preflight(weights, adapter, d, l_batches, u_batches, work_root: Path) -> dict:
    torch.cuda.reset_peak_memory_stats()
    ut = unit_test_ucot("cuda")
    model, teacher, opt, scaler, aug, noise = init_models(weights)

    init_m, _ = evaluate_model(teacher, d)
    assert abs(init_m["accuracy"] - 0.564358) < 2e-4, f"B1 init parity mismatch: {init_m['accuracy']}"

    bank = UncertaintyCostOTAnchorBank(
        n_l=len(adapter.lrows), dim=FUSED_DIM,
        momentum=CONFIG["bank_momentum"], u_queue_size=CONFIG["u_queue_size"],
    )
    bank.init_from_labeled(teacher, adapter, forward_model)
    init_ot_audit = audit_ucot_val(teacher, bank, d)

    model.train()
    teacher.train()
    bn_before = {k: v.clone() for k, v in teacher.named_buffers() if k.endswith("num_batches_tracked")}
    w_before = model.heads["fusion"].weight.detach().clone()
    rows = [
        train_step(model, teacher, opt, scaler, aug, noise, adapter,
                   l_batches[i], u_batches[i], 0.5, i, bank, smoke=(i == 0))
        for i in range(3)
    ]
    assert not any(r["skipped"] for r in rows)
    assert all(torch.equal(v, bn_before[k] + 3) for k, v in teacher.named_buffers() if k in bn_before)
    assert all(p.grad is None for p in teacher.parameters())
    assert bank.u_filled == 3 * CONFIG["unlabeled_per_batch"]
    head_delta = float((model.heads["fusion"].weight - w_before).abs().max().item())
    assert head_delta > 0

    tmp = work_root / ARM_NAME / "preflight_roundtrip.pt"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    save_pt(tmp, dict(
        model=model.state_dict(), teacher=teacher.state_dict(),
        optimizer=opt.state_dict(), scaler=scaler.state_dict(), bank=bank.state_dict(),
        augment_rng=aug.get_state(), noise_rng=noise.get_state(), global_rng=rng_state(),
    ))
    sd = torch.load(tmp, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    teacher.load_state_dict(sd["teacher"])
    opt.load_state_dict(sd["optimizer"])
    scaler.load_state_dict(sd["scaler"])
    bank.load_state_dict(sd["bank"])
    aug.set_state(sd["augment_rng"])
    noise.set_state(sd["noise_rng"])
    restore_rng(sd["global_rng"])
    tmp.unlink()

    return dict(
        status="PASS",
        arm=ARM_NAME,
        unit_test=ut,
        initial_accuracy=init_m["accuracy"],
        init_ot_audit=init_ot_audit,
        extra_train_params=0,
        extra_infer_params=0,
        teacher_clean_bn_exact=True,
        head_delta=head_delta,
        step0=rows[0],
        step2=rows[2],
        peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
    )


@torch.inference_mode()
def replay_audit(d, passes: int, work_root: Path) -> dict:
    arm_dir = work_root / ARM_NAME
    ckpt = torch.load(arm_dir / "last.pt", map_location="cpu", weights_only=False)
    saved = np.load(arm_dir / f"epoch{passes}_ema.npz")
    teacher = ThreeHeadModel(BASE_SEED).cuda()
    teacher.load_state_dict(ckpt["teacher"], strict=True)
    m, replay = evaluate_model(teacher, d)
    max_prob_diff = float(np.max(np.abs(replay["probability"] - saved["probability"])))
    pred_exact = bool(np.array_equal(replay["predicted"], saved["predicted"]))
    assert pred_exact and max_prob_diff == 0.0, f"Replay mismatch: diff={max_prob_diff}"
    return dict(
        status="PASS",
        test_opened=False,
        u_labels_read=False,
        snr_used_in_fit=False,
        arm=ARM_NAME,
        extra_train_params=0,
        extra_infer_params=0,
        pred_exact=pred_exact,
        max_prob_diff=max_prob_diff,
        accuracy=m["accuracy"],
        gt_m6=m["gt_m6"],
        le_m6=m["le_m6"],
        low_accuracy=m["low_accuracy"],
        very_low_accuracy=m["very_low_accuracy"],
        skipped_total=int(sum(r["skipped"] for r in ckpt["history"])),
    )
