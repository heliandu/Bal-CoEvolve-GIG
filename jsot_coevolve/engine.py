"""Core JS-OT Co-Evolution training step, Clean-BN EMA update, evaluation, preflight, and bit-exact vanilla replay audit."""
from copy import deepcopy
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ARM_NAME, BASE_SEED, CONFIG, FUSED_DIM, NUM_CLASSES
from .data import EVAL_BATCH, augment_iq, normalized, restore_rng, rng_state, save_pt
from .js_ot import JSOTAnchorBank, cross_view_supcon_loss, norm_entropy, run_unit_tests
from .metrics import rich_metrics, risk_coverage_auc
from .models import FusionLogits, ThreeHeadModel, tfi


def build_residual_mlp_projector(in_dim: int = FUSED_DIM, hidden_dim: int = 128, out_dim: int = FUSED_DIM) -> nn.Sequential:
    """Pretrained-anchored residual metric projector (train-only, stripped at inference)."""
    proj = nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )
    nn.init.normal_(proj[-1].weight, std=0.02)
    nn.init.zeros_(proj[-1].bias)
    return proj


def forward_vanilla(net: nn.Module, iq: torch.Tensor) -> dict:
    """Native single-head ThreeHeadModel forward pass (0 extra inference parameters)."""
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


def forward_train(net: nn.Module, iq: torch.Tensor) -> dict:
    """Training forward pass: h80 = fused.mean(1), z_gig = h80 + gig_projector(h80)."""
    out = forward_vanilla(net, iq)
    out["z_gig"] = out["h80"] + net.gig_projector(out["h80"])
    return out


def strip_to_vanilla_state_dict(state_dict: dict) -> dict:
    """Strips train-only gig_projector and FusionLogits.consistency so state_dict loads
    with strict=True into an unmodified vanilla single-head ThreeHeadModel (0 extra infer params).
    """
    clean = {}
    for k, v in state_dict.items():
        if k.startswith("gig_projector.") or k.startswith("heads.fusion.consistency."):
            continue
        if k == "heads.fusion.classifier.weight":
            clean["heads.fusion.weight"] = v
        elif k == "heads.fusion.classifier.bias":
            clean["heads.fusion.bias"] = v
        else:
            clean[k] = v
    return clean


@torch.no_grad()
def update_ema(model: nn.Module, teacher: nn.Module, step: int, ema_decay: float = CONFIG["ema"]) -> float:
    """Parameter-only EMA update; teacher preserves independent clean-view BN statistics."""
    alpha = min(float(ema_decay), 1.0 - 1.0 / float(step + 1))
    for online, moving in zip(model.parameters(), teacher.parameters()):
        moving.lerp_(online, 1.0 - alpha)
    return alpha


def _init_base_mean_teacher(weights: dict, initial_lr: float):
    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)
    torch.manual_seed(BASE_SEED)
    torch.cuda.manual_seed_all(BASE_SEED)

    model = ThreeHeadModel(BASE_SEED)
    model.heads["fusion"] = FusionLogits(model.heads["fusion"])
    model.cuda()
    teacher = deepcopy(model).requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9, weight_decay=2e-4, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    aug = torch.Generator(device="cuda").manual_seed(BASE_SEED + 62000)

    prefix = "heads.fusion."
    state = {key: value for key, value in weights.items() if not key.startswith(prefix)}
    for head in ("classifier", "consistency"):
        for name in ("weight", "bias"):
            state[f"{prefix}{head}.{name}"] = weights[prefix + name]
    model.load_state_dict(state)
    teacher.load_state_dict(state)

    noise = torch.Generator(device="cuda").manual_seed(BASE_SEED + 1000)
    return model, teacher, opt, scaler, aug, noise


def init_models(weights: dict):
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])
    model, teacher, opt, scaler, aug, noise = _init_base_mean_teacher(weights, CONFIG["initial_lr"])

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(CONFIG["seed"] + 7001)
        model.gig_projector = build_residual_mlp_projector(
            FUSED_DIM, CONFIG["metric_hidden"], CONFIG["metric_dim"]
        ).cuda()

    teacher.gig_projector = build_residual_mlp_projector(
        FUSED_DIM, CONFIG["metric_hidden"], CONFIG["metric_dim"]
    ).cuda()
    teacher.gig_projector.load_state_dict(model.gig_projector.state_dict())
    teacher.gig_projector.requires_grad_(False)

    opt.add_param_group({"params": list(model.gig_projector.parameters())})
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
    cons_w: float,
    ramp: float,
    done: int,
    bank: JSOTAnchorBank,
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

    con_frac = CONFIG["con_frac_min"] + CONFIG["con_frac_span"] * ramp

    # Module 1: Clean-view Teacher + Prior-Debiased JS-OT over all 1,122 True Anchors
    with torch.no_grad():
        out_t = forward_train(teacher, t_view)
        p_t_all = out_t["fusion"][:, :NUM_CLASSES].float().softmax(dim=1)
        z_t_all = F.normalize(out_t["z_gig"].float(), dim=1)
        u_t_all = norm_entropy(p_t_all, NUM_CLASSES)

        p_u_raw = p_t_all[n_l:]
        z_u_t = z_t_all[n_l:]
        anc_z = bank.z.detach().clone()

        top_w, top_idx, q_ot, pi, p_u_bal, q_tilde, con_mask, ot_stats = bank.solve_js_ot(
            z_u_t,
            p_u_raw,
            T_g=CONFIG["ot_T_g"],
            tau_sem=CONFIG["ot_tau_sem"],
            sem_floor=CONFIG["ot_sem_floor"],
            alpha=CONFIG["ot_alpha"],
            rho_ot=CONFIG["ot_rho"],
            n_iters=CONFIG["ot_iters"],
            topk=CONFIG["ot_topk"],
            diff_beta=CONFIG["diff_beta"],
            con_class_frac=con_frac,
            con_conf_floor=CONFIG["con_conf_floor"],
            use_window=True,
        )

        l1_gap = (p_u_bal - q_ot).abs().sum(dim=1)
        agree = torch.exp(-CONFIG["agree_eta"] * l1_gap)
        w_sem = (pi * agree).clamp(0.0, 1.0)

        b_c = float(CONFIG["cons_ot_beta"])
        q_cons_u = (1.0 - b_c) * p_u_bal + b_c * q_ot
        q_cons_u = q_cons_u / q_cons_u.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q_cons_all = torch.cat((p_t_all[:n_l], q_cons_u), dim=0)

        y_tilde = q_tilde.argmax(dim=1)

        bank.update_labeled(lidx, z_t_all[:n_l], u_t_all[:n_l])
        bank.enqueue_unlabeled(z_u_t, p_u_raw)

    opt.zero_grad(set_to_none=True)
    out_s = forward_train(model, student_in)
    logits, other = out_s["fusion"].split(NUM_CLASSES, dim=1)
    z_s_all = out_s["z_gig"].float()
    z_s_u_norm = F.normalize(z_s_all[n_l:], dim=1)

    # Module 2a (Classifier Space): Decoupled Brier shield + continuous w_sem OT soft-CE
    sup = F.cross_entropy(logits[:n_l], y_l, reduction="sum") / float(n_all)
    cons = cons_w * (other.float().softmax(dim=1) - q_cons_all.detach()).square().mean()
    match = CONFIG["matching_weight"] * F.mse_loss(logits.float(), other.float())

    log_p_s_u = F.log_softmax(logits[n_l:].float(), dim=1)
    ce_soft_u = -(q_tilde.detach() * log_p_s_u).sum(dim=1)
    pl = CONFIG["pl_weight"] * ramp * ((ce_soft_u * w_sem.detach()).sum() / float(n_all))

    # Module 2b (Metric Space): Window-Balanced Consensus Cross-View SupCon + 100% U OT Relational KL
    if con_mask.any():
        idx_u_sel = torch.nonzero(con_mask, as_tuple=False).squeeze(1) + n_l
        idx_sup = torch.cat((torch.arange(n_l, device="cuda"), idx_u_sel), dim=0)
        y_sup = torch.cat((y_l, y_tilde[con_mask]), dim=0)
    else:
        idx_sup = torch.arange(n_l, device="cuda")
        y_sup = y_l
    supcon_w = CONFIG["metric_loss_weight"] * (0.35 + 0.65 * ramp)
    supcon = supcon_w * cross_view_supcon_loss(
        z_s_all[idx_sup], out_t["z_gig"].float()[idx_sup], y_sup, temp=CONFIG["metric_temp"]
    )

    sim_s_anc = (z_s_u_norm @ anc_z.T) / float(CONFIG["rel_T_s"])
    log_a_s = F.log_softmax(sim_s_anc, dim=1)
    log_a_s_top = log_a_s.gather(1, top_idx)
    kl_rel = -(top_w.detach() * (log_a_s_top - torch.log(top_w.detach().clamp_min(1e-8)))).sum(dim=1)
    rel = CONFIG["rel_weight"] * ramp * kl_rel.mean()

    loss = sup + cons + match + pl + supcon + rel
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss in {ARM_NAME}")

    if smoke:
        for name, param in (
            ("fusion.classifier", model.heads["fusion"].classifier.weight),
            ("fusion.consistency", model.heads["fusion"].consistency.weight),
            ("gig_projector.last", model.gig_projector[-1].weight),
            ("iq_branch.stem", model.iq_branch.stem[1].weight),
            ("tfi_branch.stem", model.tfi_branch.stem[1].weight),
        ):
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
        sup=float(sup.item()),
        cons=float(cons.item()),
        match=float(match.item()),
        pl=float(pl.item()),
        supcon=float(supcon.item()),
        rel=float(rel.item()),
        total=float(loss.item()),
        skipped=int(skipped),
        pi_mean=float(pi.mean().item()),
        agree_mean=float(agree.mean().item()),
        w_sem_mean=float(w_sem.mean().item()),
        con_rate=float(con_mask.float().mean().item()),
        u_anc_mean=float(bank.u.mean().item()),
        **ot_stats,
    )


@torch.inference_mode()
def evaluate_model(model, d, is_vanilla: bool = False):
    model.eval()
    chunks = []
    for x in d.val.split(EVAL_BATCH):
        logits = forward_vanilla(model, x)["fusion"]
        if not is_vanilla:
            logits = logits[:, :NUM_CLASSES]
        chunks.append(logits.float().softmax(dim=1).cpu())
    q = torch.cat(chunks).numpy()
    assert np.isfinite(q).all()
    m = rich_metrics(d, q)
    pred = dict(id=d.val_ids, predicted=q.argmax(1), probability=q)
    hit = pred["predicted"] == d.truth
    m["gt_m6"] = float(hit[d.snr > -6].mean())
    m["le_m6"] = float(hit[d.snr <= -6].mean())
    u_ent = -(np.clip(q, 1e-12, 1.0) * np.log(np.clip(q, 1e-12, 1.0))).sum(axis=1) / math.log(NUM_CLASSES)
    m["aurc_ent"] = float(risk_coverage_auc(1.0 - u_ent, hit))
    sfm_i = d.names.index("SFM")
    fsk4_i = d.names.index("4FSK")
    hi = d.snr >= 0
    m["sfm_hi"] = float((pred["predicted"][(d.truth == sfm_i) & hi] == sfm_i).mean())
    m["fsk4_hi"] = float((pred["predicted"][(d.truth == fsk4_i) & hi] == fsk4_i).mean())
    return m, pred


@torch.inference_mode()
def audit_js_ot_val(teacher, bank: JSOTAnchorBank, d, con_frac: float = 0.45) -> dict:
    was_training = teacher.training
    teacher.eval()
    zs, ps = [], []
    for x in d.val.split(512):
        out = forward_train(teacher, x)
        zs.append(F.normalize(out["z_gig"].float(), dim=1))
        ps.append(out["fusion"][:, :NUM_CLASSES].float().softmax(dim=1))
    if was_training:
        teacher.train()

    zv = torch.cat(zs, dim=0)
    pv = torch.cat(ps, dim=0)
    perm = torch.as_tensor(np.random.default_rng(20261203).permutation(len(zv)), device="cuda")
    inv = torch.argsort(perm)
    zv_s, pv_s = zv[perm], pv[perm]

    q_js_list, q_f_list, qt_list, con_list = [], [], [], []
    for s in range(0, len(zv_s), 512):
        _, _, q_js, _, _, qt, cm, _ = bank.solve_js_ot(
            zv_s[s : s + 512], pv_s[s : s + 512],
            T_g=CONFIG["ot_T_g"], tau_sem=CONFIG["ot_tau_sem"], sem_floor=CONFIG["ot_sem_floor"],
            alpha=CONFIG["ot_alpha"], rho_ot=CONFIG["ot_rho"], n_iters=CONFIG["ot_iters"],
            topk=CONFIG["ot_topk"], diff_beta=CONFIG["diff_beta"],
            con_class_frac=con_frac, con_conf_floor=CONFIG["con_conf_floor"], use_window=False,
        )
        _, _, q_f, _, _, _, _, _ = bank.solve_js_ot(
            zv_s[s : s + 512], pv_s[s : s + 512],
            T_g=CONFIG["ot_T_g"], tau_sem=0.0, sem_floor=CONFIG["ot_sem_floor"],
            alpha=CONFIG["ot_alpha"], rho_ot=CONFIG["ot_rho"], n_iters=CONFIG["ot_iters"],
            topk=CONFIG["ot_topk"], diff_beta=CONFIG["diff_beta"],
            con_class_frac=con_frac, con_conf_floor=CONFIG["con_conf_floor"], use_window=False,
        )
        q_js_list.append(q_js)
        q_f_list.append(q_f)
        qt_list.append(qt)
        con_list.append(cm)

    q_js_np = torch.cat(q_js_list, dim=0)[inv].cpu().numpy()
    q_f_np = torch.cat(q_f_list, dim=0)[inv].cpu().numpy()
    q_tilde_np = torch.cat(qt_list, dim=0)[inv].cpu().numpy()
    con_sel = torch.cat(con_list, dim=0)[inv].cpu().numpy()
    p_np = pv.cpu().numpy()

    y = d.truth
    lo = d.snr <= -8
    ok_m = p_np.argmax(1) == y
    ok_js = q_js_np.argmax(1) == y
    ok_f = q_f_np.argmax(1) == y
    ok_bl = q_tilde_np.argmax(1) == y
    cnt_js = np.bincount(q_js_np.argmax(1), minlength=NUM_CLASSES)
    cnt_con = np.bincount(q_tilde_np.argmax(1)[con_sel], minlength=NUM_CLASSES) if con_sel.any() else np.zeros(NUM_CLASSES)

    return dict(
        model_acc=round(float(ok_m.mean()), 5),
        js_ot_acc=round(float(ok_js.mean()), 5),
        feat_only_ot_acc=round(float(ok_f.mean()), 5),
        js_ot_low_acc=round(float(ok_js[lo].mean()), 5),
        feat_only_low_acc=round(float(ok_f[lo].mean()), 5),
        blend_acc=round(float(ok_bl.mean()), 5),
        net_blend_vs_model=int(ok_bl.sum() - ok_m.sum()),
        js_ot_class_std=round(float(cnt_js.std()), 2),
        consensus_rate=round(float(con_sel.mean()), 4),
        consensus_purity=round(float((q_tilde_np.argmax(1)[con_sel] == y[con_sel]).mean()) if con_sel.any() else 0.0, 4),
        consensus_class_min=int(cnt_con.min()),
        consensus_class_max=int(cnt_con.max()),
    )


def run_preflight(weights, adapter, d, l_batches, u_batches, work_root: Path) -> dict:
    torch.cuda.reset_peak_memory_stats()
    ut = run_unit_tests("cuda")
    model, teacher, opt, scaler, aug, noise = init_models(weights)

    vanilla = ThreeHeadModel(BASE_SEED).cuda()
    vanilla.load_state_dict(strip_to_vanilla_state_dict(teacher.state_dict()), strict=True)
    teacher.eval()
    vanilla.eval()
    with torch.inference_mode():
        a = forward_train(teacher, d.val[:64])["fusion"][:, :NUM_CLASSES]
        b = forward_vanilla(vanilla, d.val[:64])["fusion"]
        strip_diff = float((a - b).abs().max().item())
    assert strip_diff == 0.0, f"Strip diff nonzero: {strip_diff}"
    extra_train = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in vanilla.parameters())
    del vanilla

    init_m, _ = evaluate_model(teacher, d, is_vanilla=False)
    assert abs(init_m["accuracy"] - 0.564358) < 2e-4, f"B1 init mismatch: {init_m['accuracy']}"

    bank = JSOTAnchorBank(
        n_l=len(adapter.lrows), dim=CONFIG["metric_dim"], num_classes=NUM_CLASSES,
        momentum=CONFIG["bank_momentum"], u_queue_size=CONFIG["u_queue_size"],
    )
    bank.init_from_labeled(teacher, adapter, forward_train)
    init_audit = audit_js_ot_val(teacher, bank, d, con_frac=CONFIG["con_frac_min"])
    assert init_audit["js_ot_acc"] > init_audit["feat_only_ot_acc"], f"JS-OT failed to beat feat-OT at init: {init_audit}"
    assert init_audit["consensus_purity"] >= 0.92, f"Low consensus purity at init: {init_audit}"

    model.train()
    teacher.train()
    bn = {k: v.clone() for k, v in teacher.named_buffers() if k.endswith("num_batches_tracked")}
    w_cls0 = model.heads["fusion"].classifier.weight.detach().clone()
    w_proj0 = model.gig_projector[-1].weight.detach().clone()
    rows = [
        train_step(model, teacher, opt, scaler, aug, noise, adapter,
                   l_batches[i], u_batches[i], 50.0, 0.5, i, bank, smoke=(i == 0))
        for i in range(3)
    ]
    assert not any(r["skipped"] for r in rows)
    assert all(torch.equal(v, bn[k] + 3) for k, v in teacher.named_buffers() if k in bn)
    assert all(p.grad is None for p in teacher.parameters())
    assert bank.u_filled == 3 * CONFIG["unlabeled_per_batch"]
    cls_delta = float((model.heads["fusion"].classifier.weight - w_cls0).abs().max().item())
    proj_delta = float((model.gig_projector[-1].weight - w_proj0).abs().max().item())
    assert cls_delta > 0 and proj_delta > 0

    tmp = work_root / ARM_NAME / "preflight_roundtrip.pt"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    save_pt(tmp, dict(
        model=model.state_dict(), teacher=teacher.state_dict(),
        optimizer=opt.state_dict(), scaler=scaler.state_dict(), bank=bank.state_dict(),
        augment_rng=aug.get_state(), noise_rng=noise.get_state(), global_rng=rng_state(),
    ))
    r1 = train_step(model, teacher, opt, scaler, aug, noise, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, bank)
    expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd = torch.load(tmp, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    teacher.load_state_dict(sd["teacher"])
    opt.load_state_dict(sd["optimizer"])
    scaler.load_state_dict(sd["scaler"])
    bank.load_state_dict(sd["bank"])
    aug.set_state(sd["augment_rng"])
    noise.set_state(sd["noise_rng"])
    restore_rng(sd["global_rng"])
    r2 = train_step(model, teacher, opt, scaler, aug, noise, adapter, l_batches[3], u_batches[3], 50.0, 0.5, 3, bank)
    resume_diff = max(float((v - expected[k]).abs().max().item()) for k, v in model.state_dict().items())
    assert resume_diff < 1e-4 and abs(r1["total"] - r2["total"]) < 1e-4, f"Resume diff: {resume_diff}"
    tmp.unlink()

    return dict(
        status="PASS",
        arm=ARM_NAME,
        unit_test=ut,
        initial_accuracy=init_m["accuracy"],
        initial_sfm_hi=init_m["sfm_hi"],
        init_ot_audit=init_audit,
        extra_train_params=extra_train,
        extra_infer_params=0,
        infer_strip_diff=strip_diff,
        teacher_clean_bn_exact=True,
        cls_delta=cls_delta,
        proj_delta=proj_delta,
        resume_max_diff=resume_diff,
        step0=rows[0],
        step2=rows[2],
        peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
    )


@torch.inference_mode()
def replay_audit(d, passes: int, work_root: Path) -> dict:
    """Loads stripped checkpoint strictly into unmodified vanilla single-head ThreeHeadModel."""
    arm_dir = work_root / ARM_NAME
    ckpt = torch.load(arm_dir / "last.pt", map_location="cpu", weights_only=False)
    saved = np.load(arm_dir / f"epoch{passes}_ema.npz")
    vanilla_teacher = ThreeHeadModel(BASE_SEED).cuda()
    vanilla_teacher.load_state_dict(strip_to_vanilla_state_dict(ckpt["teacher"]), strict=True)
    m, replay = evaluate_model(vanilla_teacher, d, is_vanilla=True)
    max_prob_diff = float(np.max(np.abs(replay["probability"] - saved["probability"])))
    pred_exact = bool(np.array_equal(replay["predicted"], saved["predicted"]))
    assert pred_exact and max_prob_diff == 0.0, f"Replay mismatch: diff={max_prob_diff}"
    return dict(
        status="PASS",
        test_opened=False,
        u_labels_read=False,
        snr_used_in_fit=False,
        arm=ARM_NAME,
        extra_infer_params=0,
        consistency_head_loaded=False,
        metric_projector_loaded=False,
        pred_exact=pred_exact,
        max_prob_diff=max_prob_diff,
        accuracy=m["accuracy"],
        high_accuracy=m["high_accuracy"],
        low_accuracy=m["low_accuracy"],
        very_low_accuracy=m["very_low_accuracy"],
        sfm_hi=m["sfm_hi"],
        fsk4_hi=m["fsk4_hi"],
        skipped_total=int(sum(r["skipped"] for r in ckpt["history"])),
    )
