"""Nested local and global measurement heads with independent output rows."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .waveform import masked_mean

PICK = "arrival_picking"
AZIMUTH = "back_azimuth_estimation"
DISTANCE = "epicentral_distance_estimation"
MAGNITUDE = "magnitude_estimation"
LOCAL_FIELDS = {
    PICK: slice(0, 2),  # dense P and S
    "phase_identification": slice(2, 4),
    "polarity_classification": slice(4, 6),
}
GLOBAL_FIELDS = {
    "event_detection": slice(0, 1),
    AZIMUTH: slice(1, 3),
    DISTANCE: slice(3, 4),
    MAGNITUDE: slice(4, 7),  # ML, Md, Mw
}


def upsample_local(temporal, local, encoded):
    mask = encoded.local_mask
    for layer in temporal:
        local = layer(local)
        if isinstance(layer, nn.Upsample):
            mask = mask.repeat_interleave(2, dim=-1)
        local = local * mask[:, None]
    return local[:, :, : encoded.input_samples].transpose(1, 2)


def select_readout_rows(readout, fields, tasks):
    rows = []
    kept = {}
    for task in tasks:
        original = fields[task]
        start = len(rows)
        rows.extend(range(original.start, original.stop))
        kept[task] = slice(start, len(rows))
    selected = nn.Linear(
        readout.in_features,
        len(rows),
        device=readout.weight.device,
        dtype=readout.weight.dtype,
    )
    with torch.no_grad():
        selected.weight.copy_(readout.weight[rows])
        selected.bias.copy_(readout.bias[rows])
    return selected, kept


def split_head(head, task):
    """Give a task an independent trunk with the same initial weights and logits."""
    separate = deepcopy(head)
    separate.keep_tasks((task,))
    head.keep_tasks(tuple(t for t in head.fields if t != task))
    return separate


class LocalMeasurementHead(nn.Module):
    def __init__(self, width, temporal):
        super().__init__()
        self.temporal = temporal
        self.readout = nn.Linear(width, 6)
        self.fields = LOCAL_FIELDS

    def keep_tasks(self, tasks):
        self.readout, self.fields = select_readout_rows(
            self.readout, self.fields, tasks
        )

    def forward(self, local, encoded, tasks):
        temporal = upsample_local(self.temporal, local, encoded)
        outputs = {}
        pooled_tasks = [task for task in tasks if task != PICK]
        if pooled_tasks:
            features = masked_mean(temporal, encoded.input_mask)
            logits = self.readout(features)
            outputs.update(
                {task: logits[:, self.fields[task]] for task in pooled_tasks}
            )
        if PICK in tasks:
            channels = self.fields[PICK]
            picks = F.linear(
                temporal, self.readout.weight[channels], self.readout.bias[channels]
            )
            outputs[PICK] = picks.transpose(1, 2) * encoded.input_mask[:, None]
        return outputs


class GlobalMeasurementHead(nn.Module):
    def __init__(self, summary_width):
        super().__init__()
        self.summary_projection = nn.Linear(summary_width, 128)
        self.amplitude_projection = nn.Linear(1, 128, bias=False)
        self.readout = nn.Linear(128, 7)
        self.fields = GLOBAL_FIELDS

    def keep_tasks(self, tasks):
        self.readout, self.fields = select_readout_rows(
            self.readout, self.fields, tasks
        )
        if MAGNITUDE not in self.fields:
            self.amplitude_projection = None

    def forward(self, summary, tasks, log_amplitude_scale):
        features = self.summary_projection(summary)
        pooled_tasks = [task for task in tasks if task != MAGNITUDE]
        outputs = {}
        if pooled_tasks:
            logits = self.readout(F.gelu(features))
            outputs.update(
                {task: logits[:, self.fields[task]] for task in pooled_tasks}
            )
        if MAGNITUDE in tasks:
            if log_amplitude_scale is None:
                raise ValueError("Magnitude requires retained log_amplitude_scale")
            amp = self.amplitude_projection(
                log_amplitude_scale.reshape(-1, 1).to(features.dtype)
            )
            rows = self.fields[MAGNITUDE]
            outputs[MAGNITUDE] = F.linear(
                F.gelu(features + amp),
                self.readout.weight[rows],
                self.readout.bias[rows],
            )
        return outputs


class LocalGlobalDecoder(nn.Module):
    def __init__(self, summary_width, local_width, temporal):
        super().__init__()
        self.local_head = LocalMeasurementHead(local_width, temporal)
        self.global_head = GlobalMeasurementHead(summary_width)
        self.picking_head = split_head(self.local_head, PICK)

    def forward(self, tasks, summary, local, encoded, log_amplitude_scale):
        outputs = {}
        for head in self.children():
            selected = tuple(task for task in tasks if task in head.fields)
            if selected:
                if isinstance(head, LocalMeasurementHead):
                    outputs.update(head(local, encoded, selected))
                else:
                    outputs.update(head(summary, selected, log_amplitude_scale))
        return {task: outputs[task] for task in tasks}
