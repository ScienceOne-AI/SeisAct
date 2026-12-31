"""Shared multiscale waveform CNN, patching, and token projection."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def masked_mean(x, mask):
    return (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ResidualMLPProjector(nn.Module):
    """Refine each LayerNorm-projected waveform token on its original time grid."""

    def __init__(self, norm, hidden_features):
        super().__init__()
        if type(hidden_features) is not int or hidden_features < 1:
            raise ValueError("Residual MLP hidden_features must be a positive integer")
        self.norm = norm
        (width,) = norm.normalized_shape
        factory = {"device": norm.weight.device, "dtype": norm.weight.dtype}
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden_features, **factory),
            nn.GELU(),
            nn.Linear(hidden_features, width, **factory),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, tokens):
        projected = self.norm(tokens)
        return projected + self.mlp(projected)


class MultiScaleBlock(nn.Module):
    """SeisMoLLM convolution topology with channel LayerNorm instead of BN."""

    def __init__(self, inc, outc, kernel, stride, scale_stride, scales):
        super().__init__()
        self.stride = stride
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(inc, inc, 1, bias=False),
                    nn.Conv1d(inc, outc, kernel + scale_stride * i, stride, bias=False),
                    ChannelNorm(outc),
                    nn.GELU(),
                )
                for i in range(scales)
            ]
        )
        self.project = nn.Conv1d(outc * scales, outc, 1, bias=False)
        self.norm = ChannelNorm(outc)

    def forward(self, x, mask):
        outputs = []
        for branch in self.branches:
            y = branch[0](x)
            conv = branch[1]
            padding = (self.stride - x.shape[-1] % self.stride) % self.stride
            padding += conv.kernel_size[0] - self.stride
            y = conv(F.pad(y, (padding // 2, padding - padding // 2)))
            outputs.append(branch[3](branch[2](y)))
        lengths = mask.sum(-1)
        n = outputs[0].shape[-1]
        mask = (
            torch.arange(n, device=x.device)[None]
            < ((lengths + self.stride - 1) // self.stride)[:, None]
        )
        x = self.norm(self.project(torch.cat(outputs, dim=1)))
        return x * mask[:, None], mask


class WaveformFrontend(nn.Module):
    """Masked multiscale CNN and waveform patch projection, before Qwen."""

    def __init__(self, config, *, with_projection=True):
        super().__init__()
        self.config = config
        front = config["frontend"]
        self.full_record_arrivals = config.get("full_record_arrivals", False)
        if self.full_record_arrivals and "local_channels" in front:
            raise ValueError(
                "Full-record decoding uses Qwen tokens as its waveform features"
            )
        if front.get("checkpoint") is not None:
            raise ValueError("Unified frontend must not load SeisMoLLM weights")
        channels = [3] + front["channels"]
        self.convs = nn.ModuleList(
            [
                MultiScaleBlock(
                    channels[i], channels[i + 1], k, s, ss, front["scale_num"]
                )
                for i, (k, s, ss) in enumerate(
                    zip(
                        front["kernel_sizes"],
                        front["strides"],
                        front["scale_strides"],
                        strict=True,
                    )
                )
            ]
        )
        first_norm_bias_std = front.get("first_stage_norm_bias_std", 0.0)
        if first_norm_bias_std:
            # Break the all-zero feature path on valid silent waveform intervals
            # before successive normalization layers can amplify its gradients.
            for branch in self.convs[0].branches:
                nn.init.normal_(branch[2].norm.bias, std=first_norm_bias_std)
        self.local_channels = front.get("local_channels", channels[-1])
        self.local_conv = None
        if "local_channels" in front:
            # Both final blocks read the same third-stage feature grid.
            self.local_conv = MultiScaleBlock(
                channels[-2],
                self.local_channels,
                front["kernel_sizes"][-1],
                front["strides"][-1],
                front["scale_strides"][-1],
                front["scale_num"],
            )
        self.patch_size = config["tokenizer"]["patch_size"]
        self.local_stride = 1
        for stride in front["strides"]:
            self.local_stride *= stride
        self.temporal_stride = self.local_stride * self.patch_size
        self.token_dim = channels[-1] * self.patch_size
        if with_projection:
            self.hidden_size = config.get("input_projection", {}).get(
                "out_features", self.token_dim
            )
            self._init_input_projection()

    def _init_input_projection(self):
        projection_config = self.config.get("input_projection", {})
        projection = projection_config.get("mode", "linear_layer_norm")
        if projection == "linear_layer_norm":
            self.input_projection = nn.Sequential(
                nn.Linear(self.token_dim, self.hidden_size),
                nn.LayerNorm(self.hidden_size),
            )
        elif projection in {"layer_norm", "residual_mlp"}:
            if self.token_dim != self.hidden_size:
                raise ValueError(
                    f"Native tokens require width {self.hidden_size}, got {self.token_dim}"
                )
            self.input_projection = nn.LayerNorm(self.hidden_size)
            if projection == "residual_mlp":
                self.input_projection = ResidualMLPProjector(
                    self.input_projection, projection_config.get("hidden_features")
                )
        else:
            raise ValueError(f"Unknown input projection mode: {projection}")

    @staticmethod
    def _mask_waveform(waveform, time_mask, component_mask, allow_empty_components):
        if waveform.ndim != 3 or waveform.shape[1] != 3:
            raise ValueError("waveform must be ENZ [B,3,T]")
        b, _, t = waveform.shape
        if time_mask is None:
            time_mask = torch.ones(b, t, dtype=torch.bool, device=waveform.device)
        time_mask = time_mask.bool()
        if time_mask.shape != (b, t) or not time_mask.any(-1).all():
            raise ValueError("Every record needs a nonempty time mask")
        if (time_mask[:, 1:] & ~time_mask[:, :-1]).any():
            raise ValueError(
                "Only contiguous valid prefixes followed by right padding are supported"
            )
        x = waveform * time_mask[:, None]
        if component_mask is not None:
            if component_mask.shape != (b, 3) or (
                not allow_empty_components and not component_mask.any(-1).all()
            ):
                raise ValueError("Every record needs a valid ENZ component")
            x = x * component_mask[:, :, None]
        return x, time_mask

    def _patch_waveform(self, x, time_mask):
        pad = (-x.shape[-1]) % self.temporal_stride
        x = F.pad(x, (0, pad))
        mask = F.pad(time_mask, (0, pad), value=False)
        for index, block in enumerate(self.convs):
            if self.local_conv is not None and index == len(self.convs) - 1:
                local, local_mask = self.local_conv(x, mask)
            x, mask = block(x, mask)
        if self.local_conv is None:
            local, local_mask = (None if self.full_record_arrivals else x), mask
        n = x.shape[-1] // self.patch_size
        tokens = (
            x.reshape(x.shape[0], x.shape[1], n, self.patch_size)
            .permute(0, 2, 1, 3)
            .flatten(2)
        )
        token_mask = mask.reshape(x.shape[0], n, self.patch_size).any(-1)
        return tokens, token_mask, local, local_mask

    def forward(
        self,
        waveform,
        time_mask=None,
        component_mask=None,
        *,
        allow_empty_components=False,
    ):
        x, time_mask = self._mask_waveform(
            waveform, time_mask, component_mask, allow_empty_components
        )
        tokens, token_mask, _, _ = self._patch_waveform(x, time_mask)
        return self.input_projection(tokens) * token_mask[..., None], token_mask
