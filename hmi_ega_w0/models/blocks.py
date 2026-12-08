"""IQ/TFI backbone building blocks and default configuration."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d

BACKBONE_CONFIG = {
    "dim": 80,
    "iq_token_len": 64,
    "drop": 0.2,
    "patch_freq": 8,
    "patch_time": 32,
    "freq_groups": 4,
    "residual_type": "directional_dcn_residual",
    "difference_enhance": "directional_residual",
    "direction_kernel": 7,
    "dcn_groups": 2,
    "dcn_ffn_ratio": 1.95,
    "diff_proj_groups": 2,
    "dcn_offset_mode": "shared",
    "stage_max_time_offsets": (4.0, 4.0, 4.0, 4.0),
    "stage_max_freq_offsets": (1.5, 1.5, 1.5, 1.5),
    "dcn_residual_limit": 0.2,
    "diff_residual_limit": 0.1,
}


class TemporalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, drop: float = 0.0):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ResidualConv1DBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
        drop: float = 0.0,
    ):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
        )
        if in_channels == out_channels and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.shortcut(x) + self.net(x))


class ResidualConv2DBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=(3, 3),
        stride=(1, 1),
        drop: float = 0.0,
    ):
        super().__init__()
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout2d(drop),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=(1, 1),
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        if in_channels == out_channels and stride == (1, 1):
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.shortcut(x) + self.net(x))


class CenterDifferenceDepthwiseConv2d(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int] = (1, 1),
    ):
        super().__init__()
        if any(size <= 0 or size % 2 == 0 for size in kernel_size):
            raise ValueError("Center-difference kernels must contain positive odd sizes.")
        self.channels = int(channels)
        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kernel_size[0] // 2, kernel_size[1] // 2),
            groups=channels,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial = self.conv(x)
        center_kernel = self.conv.weight.sum(dim=(2, 3), keepdim=True)
        center = F.conv2d(
            x,
            center_kernel,
            stride=self.conv.stride,
            groups=self.channels,
        )
        return spatial - center


class PatchFeatureDecomposition(nn.Module):
    def __init__(self, channels: int, groups: int = 8, scale_init: float = 1e-5):
        super().__init__()
        if groups < 1 or channels % groups != 0:
            raise ValueError(f"patch_diff_proj_groups={groups} must divide channels={channels}.")
        self.norm = nn.BatchNorm2d(channels)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, groups=groups, bias=False)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), float(scale_init)))
        self.act = nn.GELU()
        self.reset_identity_projection()

    def reset_identity_projection(self):
        channels_per_group = self.proj.in_channels // self.proj.groups
        with torch.no_grad():
            self.proj.weight.zero_()
            for output_channel in range(self.proj.out_channels):
                local_channel = output_channel % channels_per_group
                self.proj.weight[output_channel, local_channel, 0, 0] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.proj(self.norm(x))
        residual = projected - projected.mean(dim=(2, 3), keepdim=True)
        return self.act(projected + self.scale * residual)


class PatchDirectionalResidualDifference(nn.Module):
    def __init__(self, channels: int, groups: int = 8, residual_limit: float = 0.1):
        super().__init__()
        if groups < 1 or channels % groups != 0 or (2 * channels) % groups != 0:
            raise ValueError(f"patch_diff_proj_groups={groups} must divide channels={channels}.")
        if residual_limit <= 0.0:
            raise ValueError("patch_diff_residual_limit must be positive.")
        self.residual_limit = float(residual_limit)
        self.norm = nn.BatchNorm2d(channels)
        self.proj = nn.Conv2d(2 * channels, channels, kernel_size=1, groups=groups, bias=False)
        self.raw_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.last_scale_abs_mean = None
        self.last_scale_abs_max = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        time_difference = z - z.mean(dim=3, keepdim=True)
        freq_difference = z - z.mean(dim=2, keepdim=True)
        difference = self.proj(torch.cat((time_difference, freq_difference), dim=1))
        scale = self.residual_limit * torch.tanh(self.raw_scale)
        detached_scale = scale.detach().abs()
        self.last_scale_abs_mean = detached_scale.mean()
        self.last_scale_abs_max = detached_scale.amax()
        return x + scale * difference


class PatchDirectionalDeformResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int] = (1, 1),
        direction_kernel: int = 7,
        dcn_groups: int = 2,
        ffn_ratio: float = 1.95,
        max_freq_offset: float = 1.5,
        max_time_offset: float = 4.0,
        drop: float = 0.0,
    ):
        super().__init__()
        if DeformConv2d is None:
            raise ImportError("patch_residual_type=directional_dcn requires torchvision.ops.DeformConv2d.")
        if direction_kernel <= 0 or direction_kernel % 2 == 0:
            raise ValueError("patch_direction_kernel must be a positive odd integer.")
        if dcn_groups < 1 or out_channels % dcn_groups != 0:
            raise ValueError(f"patch_dcn_groups={dcn_groups} must divide out_channels={out_channels}.")
        if ffn_ratio <= 0.0:
            raise ValueError("patch_dcn_ffn_ratio must be positive.")
        if max_freq_offset <= 0.0 or max_time_offset <= 0.0:
            raise ValueError("Patch deformable offset limits must be positive.")

        self.kernel_points = 9
        self.max_freq_offset = float(max_freq_offset)
        self.max_time_offset = float(max_time_offset)
        self.norm = nn.BatchNorm2d(in_channels)
        self.time_difference = CenterDifferenceDepthwiseConv2d(
            in_channels, kernel_size=(direction_kernel, 1), stride=stride
        )
        self.freq_difference = CenterDifferenceDepthwiseConv2d(
            in_channels, kernel_size=(1, direction_kernel), stride=stride
        )
        self.time_offset = nn.Conv2d(in_channels, self.kernel_points, kernel_size=1)
        self.freq_offset = nn.Conv2d(in_channels, self.kernel_points, kernel_size=1)
        self.local_content = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.deform_conv = DeformConv2d(
            out_channels, out_channels, kernel_size=3, padding=1, groups=dcn_groups, bias=False
        )
        self.post_deform = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout2d(drop),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=2,
                dilation=2,
                groups=out_channels,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        hidden_channels = max(1, int(round(out_channels * ffn_ratio)))
        self.ffn = nn.Sequential(
            nn.Conv2d(out_channels, hidden_channels, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Dropout2d(drop),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if in_channels == out_channels and stride == (1, 1):
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.act = nn.GELU()
        self.last_offset_shape = None
        self.last_offset_abs_mean = None
        self.last_offset_abs_max = None
        self.reset_initial_offsets()
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def reset_initial_offsets(self):
        nn.init.zeros_(self.time_offset.weight)
        nn.init.zeros_(self.time_offset.bias)
        nn.init.zeros_(self.freq_offset.weight)
        nn.init.zeros_(self.freq_offset.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        time_offset = torch.tanh(self.time_offset(self.time_difference(z))) * self.max_time_offset
        freq_offset = torch.tanh(self.freq_offset(self.freq_difference(z))) * self.max_freq_offset
        offset = torch.stack((freq_offset, time_offset), dim=2).flatten(1, 2)
        detached_offset = offset.detach()
        self.last_offset_shape = tuple(offset.shape)
        self.last_offset_abs_mean = detached_offset.abs().mean()
        self.last_offset_abs_max = detached_offset.abs().amax()

        content = self.local_content(z)
        content = self.deform_conv(content, offset)
        content = self.post_deform(content)
        content = self.ffn(content)
        return self.act(self.shortcut(x) + content)


class PatchDirectionalResidualDeformBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int] = (1, 1),
        direction_kernel: int = 7,
        dcn_groups: int = 2,
        ffn_ratio: float = 2.0,
        max_freq_offset: float = 1.0,
        max_time_offset: float = 2.0,
        residual_limit: float = 0.2,
        offset_mode: str = "shared",
        drop: float = 0.0,
    ):
        super().__init__()
        if DeformConv2d is None:
            raise ImportError(
                "patch_residual_type=directional_dcn_residual requires torchvision.ops.DeformConv2d."
            )
        if direction_kernel <= 0 or direction_kernel % 2 == 0:
            raise ValueError("patch_direction_kernel must be a positive odd integer.")
        if dcn_groups < 1 or out_channels % dcn_groups != 0:
            raise ValueError(f"patch_dcn_groups={dcn_groups} must divide out_channels={out_channels}.")
        if ffn_ratio <= 0.0:
            raise ValueError("patch_dcn_ffn_ratio must be positive.")
        if max_freq_offset <= 0.0 or max_time_offset <= 0.0:
            raise ValueError("Patch deformable offset limits must be positive.")
        if residual_limit <= 0.0:
            raise ValueError("patch_dcn_residual_limit must be positive.")
        if offset_mode != "shared":
            raise ValueError("directional_dcn_residual currently requires patch_dcn_offset_mode=shared.")

        self.kernel_points = 9
        self.max_freq_offset = float(max_freq_offset)
        self.max_time_offset = float(max_time_offset)
        self.residual_limit = float(residual_limit)
        self.offset_mode = offset_mode
        self.norm = nn.BatchNorm2d(in_channels)
        # TFI uses H=freq and W=time.
        self.time_difference = CenterDifferenceDepthwiseConv2d(
            in_channels, kernel_size=(1, direction_kernel), stride=stride
        )
        self.freq_difference = CenterDifferenceDepthwiseConv2d(
            in_channels, kernel_size=(direction_kernel, 1), stride=stride
        )
        self.time_offset = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.freq_offset = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.local_content = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.deform_conv = DeformConv2d(
            out_channels, out_channels, kernel_size=3, padding=1, groups=dcn_groups, bias=False
        )
        self.raw_deform_scale = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        self.post_deform = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout2d(drop),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=2,
                dilation=2,
                groups=out_channels,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        hidden_channels = max(1, int(round(out_channels * ffn_ratio)))
        self.ffn = nn.Sequential(
            nn.Conv2d(out_channels, hidden_channels, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Dropout2d(drop),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if in_channels == out_channels and stride == (1, 1):
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.act = nn.GELU()
        self.last_offset_shape = None
        self.last_offset_abs_mean = None
        self.last_offset_abs_max = None
        self.last_deform_scale_abs_mean = None
        self.last_deform_scale_abs_max = None
        self.last_fixed_deform_delta_abs_mean = None
        self.last_mixed_fixed_abs_max = None
        self.reset_initial_offsets()

    def reset_initial_offsets(self):
        nn.init.zeros_(self.time_offset.weight)
        nn.init.zeros_(self.time_offset.bias)
        nn.init.zeros_(self.freq_offset.weight)
        nn.init.zeros_(self.freq_offset.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        shared_time_offset = torch.tanh(self.time_offset(self.time_difference(z))) * self.max_time_offset
        shared_freq_offset = torch.tanh(self.freq_offset(self.freq_difference(z))) * self.max_freq_offset
        time_offset = shared_time_offset.expand(-1, self.kernel_points, -1, -1)
        freq_offset = shared_freq_offset.expand(-1, self.kernel_points, -1, -1)
        offset = torch.stack((freq_offset, time_offset), dim=2).flatten(1, 2)
        detached_offset = offset.detach()
        self.last_offset_shape = tuple(offset.shape)
        self.last_offset_abs_mean = detached_offset.abs().mean()
        self.last_offset_abs_max = detached_offset.abs().amax()

        fixed_content = self.local_content(z)
        deform_content = self.deform_conv(fixed_content, offset)
        deform_scale = self.residual_limit * torch.tanh(self.raw_deform_scale)
        detached_scale = deform_scale.detach().abs()
        self.last_deform_scale_abs_mean = detached_scale.mean()
        self.last_deform_scale_abs_max = detached_scale.amax()
        self.last_fixed_deform_delta_abs_mean = (deform_content.detach() - fixed_content.detach()).abs().mean()
        mixed_content = fixed_content + deform_scale * (deform_content - fixed_content)
        self.last_mixed_fixed_abs_max = (mixed_content.detach() - fixed_content.detach()).abs().amax()
        hidden = self.post_deform(mixed_content)
        hidden = hidden + self.ffn(hidden)
        return self.act(self.shortcut(x) + hidden)


class FrequencyGroupTokenizer(nn.Module):
    def __init__(
        self,
        channels: int,
        patch_freq: int = 8,
        patch_time: int = 32,
        freq_groups: int = 4,
        hidden_dim: int | None = None,
        drop: float = 0.0,
    ):
        super().__init__()
        if patch_freq % freq_groups != 0:
            raise ValueError("stft_patch_freq must be divisible by stft_freq_groups.")
        self.patch_freq = int(patch_freq)
        self.patch_time = int(patch_time)
        self.freq_groups = int(freq_groups)
        hidden_dim = hidden_dim or max(channels // 2, 8)
        self.score = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.patch_freq, self.patch_time):
            x = F.adaptive_avg_pool2d(x, (self.patch_freq, self.patch_time))
        bsz, channels, freq, time = x.shape
        group_size = freq // self.freq_groups
        x = x.view(bsz, channels, self.freq_groups, group_size, time)
        x = x.permute(0, 4, 2, 3, 1).contiguous()
        weight = F.softmax(self.score(x), dim=3)
        return (x * weight).sum(dim=3)


class PatchTokenSTFTBranch(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        patch_freq: int = 8,
        patch_time: int = 32,
        freq_groups: int = 4,
        residual_type: str = "standard",
        difference_enhance: str = "none",
        direction_kernel: int = 7,
        dcn_groups: int = 2,
        dcn_ffn_ratio: float = 1.95,
        max_freq_offset: float = 1.5,
        max_time_offset: float = 4.0,
        diff_proj_groups: int = 8,
        diff_scale_init: float = 1e-5,
        dcn_offset_mode: str = "per_point",
        stage_max_time_offsets=(4.0, 4.0, 4.0, 4.0),
        stage_max_freq_offsets=(1.5, 1.5, 1.5, 1.5),
        dcn_residual_limit: float = 0.2,
        diff_residual_limit: float = 0.1,
        drop: float = 0.0,
    ):
        super().__init__()
        if residual_type not in {"standard", "directional_dcn", "directional_dcn_residual"}:
            raise ValueError(
                "patch residual_type must be one of: standard, directional_dcn, directional_dcn_residual."
            )
        if difference_enhance not in {"none", "feature_decomp", "directional_residual"}:
            raise ValueError(
                "patch difference_enhance must be one of: none, feature_decomp, directional_residual."
            )
        stage_max_time_offsets = _parse_float_sequence(stage_max_time_offsets, 4, "patch_stage_max_time_offsets")
        stage_max_freq_offsets = _parse_float_sequence(stage_max_freq_offsets, 4, "patch_stage_max_freq_offsets")
        stem_dim = max(embed_dim // 3, 24)
        mid_dim = max(embed_dim // 2, 32)
        self.stem = nn.Sequential(
            nn.BatchNorm2d(1),
            nn.Conv2d(1, stem_dim, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1), bias=False),
            nn.BatchNorm2d(stem_dim),
            nn.GELU(),
            nn.Dropout2d(drop),
        )

        block_specs = (
            (stem_dim, stem_dim, (2, 1)),
            (stem_dim, mid_dim, (2, 2)),
            (mid_dim, mid_dim, (1, 1)),
            (mid_dim, embed_dim, (2, 1)),
        )
        if residual_type == "standard":
            blocks = [
                ResidualConv2DBlock(in_c, out_c, kernel_size=(3, 3), stride=stride, drop=drop)
                for in_c, out_c, stride in block_specs
            ]
        elif residual_type == "directional_dcn":
            blocks = [
                PatchDirectionalDeformResidualBlock(
                    in_c,
                    out_c,
                    stride=stride,
                    direction_kernel=direction_kernel,
                    dcn_groups=dcn_groups,
                    ffn_ratio=dcn_ffn_ratio,
                    max_freq_offset=max_freq_offset,
                    max_time_offset=max_time_offset,
                    drop=drop,
                )
                for in_c, out_c, stride in block_specs
            ]
        else:
            blocks = [
                PatchDirectionalResidualDeformBlock(
                    in_c,
                    out_c,
                    stride=stride,
                    direction_kernel=direction_kernel,
                    dcn_groups=dcn_groups,
                    ffn_ratio=dcn_ffn_ratio,
                    max_freq_offset=stage_max_freq_offsets[idx],
                    max_time_offset=stage_max_time_offsets[idx],
                    residual_limit=dcn_residual_limit,
                    offset_mode=dcn_offset_mode,
                    drop=drop,
                )
                for idx, (in_c, out_c, stride) in enumerate(block_specs)
            ]
        self.resnet = nn.Sequential(*blocks)
        if difference_enhance == "feature_decomp":
            self.difference_enhancers = nn.ModuleList(
                [PatchFeatureDecomposition(in_c, groups=diff_proj_groups, scale_init=diff_scale_init) for in_c, _, _ in block_specs]
            )
        elif difference_enhance == "directional_residual":
            self.difference_enhancers = nn.ModuleList(
                [PatchDirectionalResidualDifference(in_c, groups=diff_proj_groups, residual_limit=diff_residual_limit) for in_c, _, _ in block_specs]
            )
        else:
            self.difference_enhancers = None
        self.residual_type = residual_type
        self.difference_enhance = difference_enhance
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Dropout2d(drop),
        )
        self.tokenizer = FrequencyGroupTokenizer(
            embed_dim,
            patch_freq=patch_freq,
            patch_time=patch_time,
            freq_groups=freq_groups,
            hidden_dim=max(embed_dim // 2, 8),
            drop=drop,
        )

    def forward(self, stft: torch.Tensor) -> torch.Tensor:
        if torch.is_complex(stft):
            stft = stft.abs()
        if stft.dim() == 3:
            stft = stft.unsqueeze(1)
        if stft.dim() != 4:
            raise ValueError(f"Unexpected STFT shape: {tuple(stft.shape)}")

        x = self.stem(stft.float())
        if self.difference_enhancers is None:
            x = self.resnet(x)
        else:
            for enhancement, block in zip(self.difference_enhancers, self.resnet):
                x = block(enhancement(x))
        x = self.proj(x)
        return self.tokenizer(x)


def _parse_float_sequence(value, expected_len: int, name: str) -> tuple[float, ...]:
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
    else:
        items = list(value)
    if len(items) != expected_len:
        raise ValueError(f"{name} must contain {expected_len} floats, got {value!r}.")
    parsed = tuple(float(item) for item in items)
    if any(item <= 0.0 for item in parsed):
        raise ValueError(f"{name} values must be positive, got {value!r}.")
    return parsed
