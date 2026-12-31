"""Shared continuous-waveform Qwen encoder; no language head or baseline weights."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3Model

from accelerate import init_empty_weights

from .local_global_decoder import LocalGlobalDecoder
from .waveform import ChannelNorm, WaveformFrontend, masked_mean
from .waveform import MultiScaleBlock as MultiScaleBlock

TASKS = (
    "event_detection",
    "phase_identification",
    "arrival_picking",
    "back_azimuth_estimation",
    "epicentral_distance_estimation",
    "magnitude_estimation",
    "polarity_classification",
)
SCALES = ("ml", "md", "mw")
LOCAL_TASKS = {"arrival_picking", "phase_identification", "polarity_classification"}


@dataclass
class EncoderOutput:
    last_hidden_state: torch.Tensor
    token_mask: torch.Tensor
    local_features: torch.Tensor | None
    local_mask: torch.Tensor
    input_mask: torch.Tensor
    input_samples: int
    temporal_stride: int = 64
    local_stride: int = 8
    condition_hidden_state: torch.Tensor | None = None


class SeismicEncoder(WaveformFrontend):
    def __init__(self, config):
        super().__init__(config, with_projection=False)
        backbone = config["backbone"]
        family = backbone.get("family", "qwen3")
        if family != "qwen3":
            raise ValueError("This export requires Qwen3")
        cfg = Qwen3Config.from_dict(backbone["architecture"])
        cfg._attn_implementation = backbone.get("attention_implementation", "sdpa")
        # Parameters are assigned directly from the local safetensors file.
        # Keep non-persistent rotary buffers on the CPU during construction.
        with init_empty_weights(include_buffers=False):
            base = Qwen3Model(cfg)
        self.hidden_size = base.config.hidden_size
        self.max_positions = base.config.max_position_embeddings
        self._init_input_projection()
        self.condition_projection = (
            nn.Linear(5, self.hidden_size)
            if config.get("waveform_condition_token", False)
            else None
        )
        adapter = config.get("adaptation", {})
        if adapter.get("mode") != "lora":
            raise ValueError("Expected the native SeisAct LoRA backbone")
        self.backbone = get_peft_model(
            base,
            LoraConfig(
                r=adapter["rank"],
                lora_alpha=adapter["alpha"],
                lora_dropout=adapter["dropout"],
                bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj"],
            ),
            autocast_adapter_dtype=False,
        )

    def encode(
        self,
        waveform,
        time_mask=None,
        component_mask=None,
        *,
        log_amplitude_scale=None,
        allow_empty_components=False,
    ):
        encoded, _ = self.encode_sequence(
            waveform,
            time_mask,
            component_mask,
            log_amplitude_scale=log_amplitude_scale,
            allow_empty_components=allow_empty_components,
        )
        return encoded

    def encode_sequence(
        self,
        waveform,
        time_mask=None,
        component_mask=None,
        *,
        log_amplitude_scale=None,
        allow_empty_components=False,
        prefix_ids=None,
        suffix_ids=None,
        suffix_mask=None,
        suffix_embeddings=None,
        bos_token_id=None,
    ):
        """Read waveform states and optional text states from one causal sequence."""
        if prefix_ids is not None and suffix_ids is not None:
            raise ValueError("Use one text direction per sequence")
        if suffix_ids is None and (
            suffix_mask is not None or suffix_embeddings is not None
        ):
            raise ValueError("Text suffix mask and embeddings require suffix ids")
        x, time_mask = self._mask_waveform(
            waveform, time_mask, component_mask, allow_empty_components
        )
        b, _, t = x.shape
        has_signal = (
            x.ne(0).any(dim=(1, 2)) if self.condition_projection is not None else None
        )
        tokens, token_mask, local, local_mask = self._patch_waveform(x, time_mask)
        n = tokens.shape[1]
        prefix_length = int(self.condition_projection is not None)
        if n + prefix_length > self.max_positions:
            raise ValueError(
                f"Record exceeds Qwen context: {n + prefix_length}>{self.max_positions}; no truncation applied"
            )
        embeds = self.input_projection(tokens)
        attention_mask = token_mask
        if self.condition_projection is not None:
            dtype = self.condition_projection.weight.dtype
            if log_amplitude_scale is None:
                log_amplitude_scale = torch.full((b,), torch.nan, device=x.device)
            if log_amplitude_scale.shape != (b,):
                raise ValueError(
                    "log_amplitude_scale must have one value per record [B]"
                )
            if component_mask is None:
                component_mask = torch.ones(b, 3, dtype=torch.bool, device=x.device)
            amp = log_amplitude_scale.to(device=x.device, dtype=dtype)
            has_amp = amp.isfinite() & has_signal
            # The availability flag distinguishes an unknown scale from log10(1).
            conditions = torch.cat(
                [
                    amp.masked_fill(~has_amp, 0)[:, None],
                    has_amp[:, None],
                    component_mask.bool(),
                ],
                dim=1,
            ).to(dtype)
            condition = self.condition_projection(conditions)[:, None]
            embeds = torch.cat([condition.to(embeds.dtype), embeds], dim=1)
            attention_mask = F.pad(token_mask, (1, 0), value=True)
        wave_start = 0
        text_indices = None
        if prefix_ids is not None:
            if prefix_ids.ndim != 1 or not prefix_ids.numel():
                raise ValueError("Expected a shared, nonempty text prefix [P]")
            text = self.backbone.get_input_embeddings()(prefix_ids)
            wave_start = text.shape[0]
            embeds = torch.cat([text.to(embeds.dtype).expand(b, -1, -1), embeds], dim=1)
            attention_mask = F.pad(attention_mask, (wave_start, 0), value=True)
        elif suffix_ids is not None:
            if (
                suffix_ids.ndim != 2
                or suffix_ids.shape[0] != b
                or not suffix_ids.shape[1]
                or suffix_mask is None
                or suffix_ids.shape != suffix_mask.shape
            ):
                raise ValueError("Expected text suffix ids and mask [B,S]")
            suffix_mask = suffix_mask.bool()
            if (
                not suffix_mask[:, 0].all()
                or (suffix_mask[:, 1:] & ~suffix_mask[:, :-1]).any()
            ):
                raise ValueError("Text suffix requires nonempty right-padded sequences")
            text = (
                self.backbone.get_input_embeddings()(suffix_ids)
                if suffix_embeddings is None
                else suffix_embeddings
            )
            if text.shape != (*suffix_ids.shape, self.hidden_size):
                raise ValueError("Suffix embeddings must have shape [B,S,H]")
            # Place text immediately after the valid waveform, before any batch padding.
            width = attention_mask.shape[1]
            length = attention_mask.sum(-1, keepdim=True)
            size = text.shape[1]
            columns = torch.arange(width + size, device=x.device)[None, :]
            order = torch.where(
                columns < length,
                columns,
                torch.where(
                    columns < length + size, width + columns - length, columns - size
                ),
            )
            embeds = torch.cat([embeds, text.to(embeds.dtype)], dim=1)
            embeds = embeds.gather(1, order[..., None].expand(-1, -1, embeds.shape[-1]))
            attention_mask = torch.cat([attention_mask, suffix_mask], dim=1).gather(
                1, order
            )
            text_indices = length + torch.arange(size, device=x.device)[None, :]
        if bos_token_id is not None:
            bos = self.backbone.get_input_embeddings().weight[bos_token_id]
            embeds = torch.cat((bos.to(embeds.dtype).expand(b, 1, -1), embeds), dim=1)
            attention_mask = F.pad(attention_mask, (1, 0), value=True)
            wave_start += 1
            if text_indices is not None:
                text_indices = text_indices + 1
        if embeds.shape[1] > self.max_positions:
            raise ValueError("Combined waveform and text exceed Qwen context")
        dtype = next(self.backbone.parameters()).dtype
        embeds = embeds.to(dtype)
        positions = attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        with torch.autocast(
            x.device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
        ):
            h = self.backbone(
                inputs_embeds=embeds,
                attention_mask=attention_mask.long(),
                position_ids=positions,
                use_cache=False,
            ).last_hidden_state
        text_hidden = (
            h.gather(1, text_indices[..., None].expand(-1, -1, h.shape[-1]))
            if text_indices is not None
            else None
        )
        wave_h = h[:, wave_start + prefix_length : wave_start + prefix_length + n]
        encoded = EncoderOutput(
            wave_h * token_mask[..., None],
            token_mask,
            local,
            local_mask,
            time_mask,
            t,
            self.temporal_stride,
            self.local_stride,
            condition_hidden_state=(
                h[:, wave_start : wave_start + 1] if prefix_length else None
            ),
        )
        return encoded, text_hidden

    forward = encode


class SeismicMultiTaskModel(nn.Module):
    @staticmethod
    def _temporal_decoder(channels):
        layers = []
        for _ in range(3):
            layers.extend(
                [
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv1d(channels, channels, 7, padding=3),
                    ChannelNorm(channels),
                    nn.GELU(),
                ]
            )
        return nn.Sequential(*layers)

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tasks = TASKS
        self.encoder = SeismicEncoder(config)
        h = self.encoder.hidden_size
        c = self.encoder.local_channels
        self.decoder_channels = c
        self.context_projection = nn.Linear(h, c * self.encoder.patch_size)
        self.cnn_local_skip = True
        self.fusion = nn.Sequential(nn.Conv1d(2 * c, c, 1), ChannelNorm(c), nn.GELU())
        self.local_global_decoder = LocalGlobalDecoder(h, c, self._temporal_decoder(c))

    def forward(
        self,
        waveform,
        time_mask,
        component_mask,
        task=None,
        log_amplitude_scale=None,
        allow_empty_components=False,
    ):
        selected = (task,) if isinstance(task, str) else task
        encoded = self.encoder(
            waveform,
            time_mask,
            component_mask,
            log_amplitude_scale=log_amplitude_scale,
            allow_empty_components=allow_empty_components,
        )
        outputs = self.decode(
            encoded, selected, log_amplitude_scale=log_amplitude_scale
        )
        return outputs[task] if isinstance(task, str) else outputs

    def decode(self, encoded, tasks=None, *, log_amplitude_scale=None):
        """Read task outputs from one encoded record with its waveform time grid."""
        selected = self.tasks if tasks is None else tuple(tasks)
        if not set(selected) <= set(self.tasks):
            raise ValueError(f"Task not enabled: {set(selected) - set(self.tasks)}")
        pooled, local = self.measurement_features(encoded, selected)
        decoder = self.local_global_decoder
        raw = decoder(selected, pooled, local, encoded, log_amplitude_scale)
        return self.native_readout(raw)

    def measurement_features(self, encoded, tasks, *, cnn_local_skip=None):
        """Prepare frozen local or pooled inputs for the requested measurements."""
        h = encoded.last_hidden_state.float()
        local = None
        pooled = None
        if LOCAL_TASKS.intersection(tasks):
            b, n, _ = h.shape
            c = self.decoder_channels
            context = (
                self.context_projection(h)
                .reshape(b, n, c, self.encoder.patch_size)
                .permute(0, 2, 1, 3)
                .flatten(2)
            )
            local = context
            if self.fusion is not None:
                use_skip = (
                    self.cnn_local_skip if cnn_local_skip is None else cnn_local_skip
                )
                cnn = encoded.local_features
                if not use_skip:
                    cnn = torch.zeros_like(cnn)
                local = self.fusion(torch.cat([cnn, context], 1))
            local = local * encoded.local_mask[:, None]
        if set(tasks) - LOCAL_TASKS:
            pooled = masked_mean(h, encoded.token_mask)
        return pooled, local

    @staticmethod
    def native_readout(raw):
        if "back_azimuth_estimation" in raw:
            task = "back_azimuth_estimation"
            raw[task] = F.normalize(raw[task].float(), dim=-1, eps=1e-8)
        if "epicentral_distance_estimation" in raw:
            task = "epicentral_distance_estimation"
            raw[task] = F.softplus(raw[task].float().squeeze(-1))
        if "event_detection" in raw:
            raw["event_detection"] = raw["event_detection"].squeeze(-1)
        return raw
