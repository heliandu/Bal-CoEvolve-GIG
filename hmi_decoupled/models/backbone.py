"""Dual-view IQ + TFI differential-attention backbone for Radar17."""
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F

from .blocks import (
    BACKBONE_CONFIG,
    PatchTokenSTFTBranch,
    ResidualConv1DBlock,
    TemporalConvBlock,
)


def tfi(iq: torch.Tensor) -> torch.Tensor:
    """Compute [B, 1, 128, 128] Blackman-window STFT magnitude spectrogram from IQ [B, 2, 1024]."""
    with torch.amp.autocast("cuda", enabled=False):
        x = torch.complex(iq[:, 0].float(), iq[:, 1].float())
        w = torch.blackman_window(31, periodic=True, device=iq.device)
        frames = F.pad(x, (15, 15)).unfold(-1, 31, 8)
        spec = torch.fft.fft(frames * w, n=128, dim=-1) / w.sum()
        result = spec.abs().transpose(1, 2).unsqueeze(1).contiguous()
        if tuple(result.shape[1:]) != (1, 128, 128):
            raise ValueError("Expected TFI[B,1,128,128]")
        return result


class IQPyramidEncoder(nn.Module):
    """Progressive learned 1D downsampling IQ encoder emitting [B, 80, 64] tokens."""

    widths = (32, 48, 64, 80)
    lengths = (512, 256, 128, 64)

    def __init__(self, drop: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.BatchNorm1d(2),
            nn.Conv1d(2, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.high_res = ResidualConv1DBlock(32, 32, kernel_size=5, drop=drop)
        self.downsample = ResidualConv1DBlock(32, 32, kernel_size=5, stride=2, drop=drop)
        self.resnet = nn.Sequential(
            ResidualConv1DBlock(32, 32, kernel_size=5, dilation=1, drop=drop),
            ResidualConv1DBlock(32, 32, kernel_size=3, dilation=2, drop=drop),
            ResidualConv1DBlock(32, 32, kernel_size=3, dilation=4, drop=drop),
        )
        self.tcn = nn.ModuleList(
            [TemporalConvBlock(c, kernel_size=3, dilation=1, drop=drop) for c in self.widths]
        )
        self.stage_downsamples = nn.ModuleList(
            [
                ResidualConv1DBlock(a, b, kernel_size=5, stride=2, drop=drop)
                for a, b in zip(self.widths[:-1], self.widths[1:])
            ]
        )

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        if iq.ndim != 3 or tuple(iq.shape[1:]) != (2, 1024):
            raise ValueError("Expected IQ[B,2,1024]")
        x = self.resnet(self.downsample(self.high_res(self.stem(iq.float()))))
        for i, block in enumerate(self.tcn):
            x = block(x)
            if tuple(x.shape[1:]) != (self.widths[i], self.lengths[i]):
                raise ValueError("Pyramid stage shape changed: " + str((i, tuple(x.shape))))
            if i < len(self.stage_downsamples):
                x = self.stage_downsamples[i](x)
        return x


def seeded_head_init(model: nn.Module, seed: int) -> None:
    """Deterministic per-module initialization for embedding, fusion, and heads."""
    for name, module in model.named_modules():
        if name.startswith(("iq_branch", "tfi_branch", "view_norms")):
            continue
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + int(hashlib.sha256(name.encode()).hexdigest()[:7], 16))
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    for name, p in model.named_parameters():
        if name.startswith("embedding.") and any(x in name for x in ("iq_pos", "tf_time", "tf_freq", "view")):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + int(hashlib.sha256(name.encode()).hexdigest()[:7], 16))
                nn.init.normal_(p, std=0.01)


class Embedding(nn.Module):
    """Aligns IQ [B, 64, 80] and TFI [B, 128, 80] tokens with modality & positional embeddings."""

    def __init__(self):
        super().__init__()
        d = 80
        self.proj = nn.ModuleList([nn.Linear(d, d), nn.Linear(d, d)])
        self.iq_pos = nn.Parameter(torch.zeros(1, 64, d))
        self.tf_time = nn.Parameter(torch.zeros(1, 32, 1, d))
        self.tf_freq = nn.Parameter(torch.zeros(1, 1, 4, d))
        self.view = nn.Parameter(torch.zeros(2, d))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                self.proj[0](a) + self.iq_pos + self.view[0],
                self.proj[1](b) + (self.tf_time + self.tf_freq).reshape(1, 128, 80) + self.view[1],
            ],
            dim=1,
        )


class Attention(nn.Module):
    """Differential cross-view attention: M = A1 V1, R = A2 V2 - lambda A1 V1."""

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(80, 160, bias=False)
        self.k = nn.Linear(80, 160, bias=False)
        self.v1 = nn.Linear(80, 80, bias=False)
        self.v2 = nn.Linear(80, 80, bias=False)
        self.difference_lambda = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, maps: bool = False):
        b, n, d = x.shape
        split = lambda z: z.reshape(b, n, 4, 20).transpose(1, 2)
        merge = lambda z: z.transpose(1, 2).reshape(b, n, d)
        q1, q2 = self.q(x).chunk(2, -1)
        k1, k2 = self.k(x).chunk(2, -1)
        q1, q2, k1, k2 = map(split, (q1, q2, k1, k2))
        v1, v2 = split(self.v1(x)), split(self.v2(x))
        a1 = torch.softmax(q1 @ k1.transpose(-1, -2) / math.sqrt(20), -1)
        a2 = torch.softmax(q2 @ k2.transpose(-1, -2) / math.sqrt(20), -1)
        main = a1 @ v1
        correction = a2 @ v2 - self.difference_lambda * main
        if maps:
            return merge(main), merge(correction), a1, a2, v1, v2
        return merge(main), merge(correction)


class Fusion(nn.Module):
    """Gated differential-attention fusion block emitting fused [B, 192, 80] tokens."""

    def __init__(self):
        super().__init__()
        self.attention_norm = nn.LayerNorm(80)
        self.attention = Attention()
        self.gate = nn.Sequential(nn.Linear(160, 80), nn.GELU(), nn.Linear(80, 80), nn.Sigmoid())
        self.fnn_norm = nn.LayerNorm(80)
        self.fnn = nn.Sequential(
            nn.Linear(80, 160),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(160, 80),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor):
        main, correction = self.attention(self.attention_norm(x))
        gate = self.gate(torch.cat([main.mean(1), correction.mean(1)], -1))
        fused = main + gate[:, None, :] * correction
        return fused + self.fnn(self.fnn_norm(fused)), main, gate


class BaseDualViewModel(nn.Module):
    """Base dual-view IQ+TFI backbone matching pretrained initialization.pt state keys."""

    def __init__(self, seed: int = 20261121):
        super().__init__()
        self.kind = "difference_snr"
        cfg = dict(BACKBONE_CONFIG)
        dim, drop = cfg.pop("dim"), cfg.pop("drop")
        cfg.pop("iq_token_len")
        self.iq_branch = IQPyramidEncoder()
        self.tfi_branch = PatchTokenSTFTBranch(dim, drop=drop, **cfg)
        self.view_norms = nn.ModuleList([nn.LayerNorm(80), nn.LayerNorm(80)])
        self.embedding = Embedding()
        self.fusion = Fusion()
        self.projector = nn.Sequential(nn.LayerNorm(80), nn.Linear(80, 80), nn.GELU(), nn.Linear(80, 32))
        self.classifier = nn.Linear(32, 17)
        self.main_projector = nn.Sequential(nn.LayerNorm(80), nn.Linear(80, 80), nn.GELU(), nn.Linear(80, 32))
        seeded_head_init(self, seed)


class ThreeHeadModel(nn.Module):
    """Three-head wrapper exposing iq, tfi, and fusion heads on top of BaseDualViewModel."""

    def __init__(self, seed: int = 20261121):
        super().__init__()
        backbone = BaseDualViewModel(seed)
        self.iq_branch = backbone.iq_branch
        self.tfi_branch = backbone.tfi_branch
        self.view_norms = backbone.view_norms
        self.embedding = backbone.embedding
        self.fusion = backbone.fusion
        self.fusion_projector = backbone.projector
        self.heads = nn.ModuleDict(
            {
                "iq": nn.Linear(80, 17),
                "tfi": nn.Linear(80, 17),
                "fusion": backbone.classifier,
            }
        )

    def forward(self, iq: torch.Tensor):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            iq_tokens = self.iq_branch(iq)
            tfi_tokens = self.tfi_branch(tfi(iq))
        if iq_tokens.shape[1:] != (80, 64) or tfi_tokens.shape[1:] != (32, 4, 80):
            raise ValueError("Unexpected IQ or TFI token layout")
        with torch.amp.autocast("cuda", enabled=False):
            a = self.view_norms[0](iq_tokens.float().transpose(1, 2))
            b = self.view_norms[1](tfi_tokens.float().reshape(len(iq), 128, 80))
            fused, _, _ = self.fusion(self.embedding(a, b))
            return {
                "iq": self.heads["iq"](a.mean(1)),
                "tfi": self.heads["tfi"](b.mean(1)),
                "fusion": self.heads["fusion"](self.fusion_projector(fused.mean(1))),
            }


class FusionLogits(nn.Module):
    """Dual classification + Mean Teacher consistency logits head."""

    def __init__(self, classifier: nn.Linear):
        super().__init__()
        self.classifier = classifier
        self.consistency = nn.Linear(classifier.in_features, classifier.out_features)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.classifier(z), self.consistency(z)), dim=1)
