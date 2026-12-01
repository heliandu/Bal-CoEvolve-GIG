"""Bal-CoEvolve-GIG graph modules: InnerFusedGNN, 64-D metric projector, and EMA utilities."""
from copy import deepcopy
import math
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .backbone import FusionLogits, ThreeHeadModel, tfi

NUM_CLASSES = 17
INNER_NODES = 32
FUSED_DIM = 80
BASE_SEED = 20261121


class InnerFusedGNN(nn.Module):
    """Intra-pulse graph over 32 pooled fused tokens with off-diagonal topological entropy output."""

    def __init__(self, dim=FUSED_DIM, n_nodes=INNER_NODES, k=6, dense_temp=0.20, mp_temp=0.25):
        super().__init__()
        self.dim = dim
        self.n_nodes = n_nodes
        self.k = k
        self.dense_temp = float(dense_temp)
        self.mp_temp = float(mp_temp)

        self.node_norm = nn.LayerNorm(dim)
        self.ln1 = nn.LayerNorm(dim)
        self.lin1 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.lin2 = nn.Linear(dim, dim)
        self.att_pool = nn.Linear(dim, 1)
        self.out_ln = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.10, dtype=torch.float32))

    def forward(self, fused: torch.Tensor):
        b, seq_len, d = fused.shape
        assert seq_len == 192 and d == self.dim
        stride = seq_len // self.n_nodes
        nodes = F.avg_pool1d(fused.transpose(1, 2), kernel_size=stride, stride=stride).transpose(1, 2)

        n_norm = F.normalize(self.node_norm(nodes), dim=-1)
        sim = torch.bmm(n_norm, n_norm.transpose(1, 2))
        eye = torch.eye(self.n_nodes, dtype=torch.bool, device=fused.device).unsqueeze(0)
        sim_off = sim.masked_fill(eye, -1e4)

        a_dense = F.softmax(sim_off / self.dense_temp, dim=-1)
        log_a = torch.log(a_dense.clamp_min(1e-8))
        row_ent = -(a_dense * log_a).sum(dim=-1) / math.log(self.n_nodes - 1)
        h_topo = row_ent.mean(dim=-1).clamp(0.0, 1.0)

        top_vals, top_idx = sim_off.topk(self.k, dim=-1)
        top_w = F.softmax(top_vals / self.mp_temp, dim=-1)
        a_sparse = torch.zeros_like(sim)
        a_sparse.scatter_(-1, top_idx, top_w)
        a_mp = 0.5 * a_sparse + 0.5 * eye.float()

        h1 = nodes + F.gelu(self.lin1(torch.bmm(a_mp, self.ln1(nodes))))
        h2 = h1 + F.gelu(self.lin2(torch.bmm(a_mp, self.ln2(h1))))

        att = F.softmax(self.att_pool(h2), dim=1)
        g_vec = (h2 * att).sum(dim=1)
        h_gig = fused.mean(dim=1) + self.res_scale * self.out_proj(self.out_ln(g_vec))
        return h_gig, h_topo


def build_mlp_projector(in_dim=FUSED_DIM, hidden_dim=128, out_dim=64) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


def forward_gig(net: nn.Module, iq: torch.Tensor) -> dict:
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
        if net.inner_gnn is not None:
            h_gig, h_topo = net.inner_gnn(fused)
        else:
            h_gig = fused.mean(dim=1)
            h_topo = torch.full((len(iq),), 0.5, device=iq.device, dtype=torch.float32)
        fusion_logits = net.heads["fusion"](net.fusion_projector(h_gig))
        z_gig = net.gig_projector(h_gig)
        return dict(fusion=fusion_logits, h_gig=h_gig, h_topo=h_topo, z_gig=z_gig)


@torch.no_grad()
def update_ema(model: nn.Module, teacher: nn.Module, step: int, ema_decay: float = 0.97) -> float:
    alpha = min(ema_decay, 1.0 - 1.0 / (step + 1))
    for online, moving in zip(model.parameters(), teacher.parameters()):
        moving.lerp_(online, 1 - alpha)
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


def init_models(weights: dict, spec: dict, config: dict):
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    model, teacher, opt, scaler, aug, noise = _init_base_mean_teacher(weights, config["initial_lr"])

    # Always draw inner_gnn first inside fork_rng so gig_projector init is bit-identical across ALL 5 arms
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(config["seed"] + 7001)
        _inner = InnerFusedGNN(
            dim=FUSED_DIM,
            n_nodes=config["inner_nodes"],
            k=config["inner_knn_k"],
            dense_temp=config["inner_dense_temp"],
            mp_temp=config["inner_mp_temp"],
        ).cuda()
        model.gig_projector = build_mlp_projector(
            FUSED_DIM, config["metric_hidden"], config["metric_dim"]
        ).cuda()

    teacher.gig_projector = build_mlp_projector(
        FUSED_DIM, config["metric_hidden"], config["metric_dim"]
    ).cuda()
    teacher.gig_projector.load_state_dict(model.gig_projector.state_dict())
    teacher.gig_projector.requires_grad_(False)

    if spec["use_inner_gnn"]:
        model.inner_gnn = _inner
        teacher.inner_gnn = InnerFusedGNN(
            dim=FUSED_DIM,
            n_nodes=config["inner_nodes"],
            k=config["inner_knn_k"],
            dense_temp=config["inner_dense_temp"],
            mp_temp=config["inner_mp_temp"],
        ).cuda()
        teacher.inner_gnn.load_state_dict(model.inner_gnn.state_dict())
        teacher.inner_gnn.requires_grad_(False)

        gnn_other = [p for n, p in model.inner_gnn.named_parameters() if n != "res_scale"]
        opt.add_param_group({"params": gnn_other + list(model.gig_projector.parameters())})
        opt.add_param_group({"params": [model.inner_gnn.res_scale], "weight_decay": 0.0})
    else:
        del _inner
        model.inner_gnn = None
        teacher.inner_gnn = None
        opt.add_param_group({"params": list(model.gig_projector.parameters())})

    return model, teacher, opt, scaler, aug, noise
