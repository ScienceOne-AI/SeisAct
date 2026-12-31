"""Inference functions from the native SeisAct experiment snapshot."""
import math
import re
import unicodedata
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from .seismic_qwen import SCALES, TASKS
from .peaks import _detect_peaks

PICK = "arrival_picking"

PHASE = "phase_identification"

POLARITY = "polarity_classification"

MAG = "magnitude_estimation"

DETECT = "event_detection"

AZIMUTH = "back_azimuth_estimation"

DISTANCE = "epicentral_distance_estimation"

def padded_tokens(sequences, pad_id):
    ids = pad_sequence(
        [torch.tensor(s, dtype=torch.long) for s in sequences],
        batch_first=True,
        padding_value=pad_id,
    )
    return ids, torch.arange(ids.shape[1])[None] < torch.tensor(
        [len(s) for s in sequences]
    )[:, None]

def pick_phases(probabilities, config):
    """Return one highest eligible peak per phase, matching upstream default topk=1."""
    output = np.full(probabilities.shape[:2], -10000000, dtype=np.int64)
    for row, sequence in enumerate(probabilities):
        for phase in range(2):
            peaks = _detect_peaks(
                sequence[phase],
                mph=config["phase_thresholds"][phase],
                mpd=int(config["min_peak_distance_s"] * config["sampling_rate_hz"]),
                topk=1,
            )
            if peaks.size:
                output[row, phase] = peaks[0]
    return output

RATE = 100

HALF_POLARITY_WINDOW = 200

SCALE_PATTERN = re.compile(
    r"(?<![a-z0-9_])(ml|md|mw)(?![a-z0-9_])", re.IGNORECASE | re.ASCII
)

def requested_scale(question):
    scales = {
        s.lower()
        for s in SCALE_PATTERN.findall(unicodedata.normalize("NFKC", question))
    }
    return next(iter(scales)) if len(scales) == 1 else None

def raw_inputs(waveform, time_mask=None, component_mask=None):
    if waveform.ndim != 3 or waveform.shape[1] != 3:
        raise ValueError("Expected [batch, ENZ, samples] waveform")
    device = waveform.device
    time = (
        torch.ones_like(waveform[:, 0], dtype=torch.bool)
        if time_mask is None
        else torch.as_tensor(time_mask, device=device, dtype=torch.bool)
    ).reshape(len(waveform), -1)
    component = (
        torch.ones_like(waveform[:, :, 0], dtype=torch.bool)
        if component_mask is None
        else torch.as_tensor(component_mask, device=device, dtype=torch.bool)
    ).reshape(len(waveform), -1)
    masked = waveform.masked_fill(~(component[:, :, None] & time[:, None]), 0)
    peak = masked.abs().amax(dim=(1, 2))
    if not (torch.isfinite(peak) & (peak > 0)).all():
        raise ValueError("Waveform has zero or invalid usable amplitude")
    return (masked / peak[:, None, None], time, component), dict(
        log_amplitude_scale=peak.log10()
    )

def peaks(logits, time_mask, thresholds):
    scores = logits.float().sigmoid().cpu().numpy()
    results = []
    config = dict(
        phase_thresholds=(0.0, 0.0), min_peak_distance_s=1.0, sampling_rate_hz=RATE
    )
    # Match the frozen PNW policy: pick before applying the validation threshold.
    for score, length in zip(scores, time_mask.sum(-1).tolist(), strict=True):
        positions = pick_phases(score[None, :, :length], config)[0]
        row = {}
        for i, (phase, position) in enumerate(zip("PS", positions, strict=True)):
            confidence = float(score[i, position]) if position >= 0 else 0.0
            row[phase] = dict(
                time_s=int(position) / RATE if position >= 0 else 0.0,
                confidence=confidence,
                emitted=bool(position >= 0 and confidence >= thresholds[phase]),
            )
        results.append(row)
    return results

def execute(seismic, encoded, args, amp, task, questions, thresholds, *, oracle_p=None):
    """Decode in the native units. An optional oracle P is used only by the scorer."""
    waveform, time, component = args
    if task == POLARITY:
        if oracle_p is None:
            picker = seismic.decode(encoded, (PICK,))[PICK]
            p_rows = [row["P"] for row in peaks(picker, time, thresholds)]
        else:
            p_rows = [
                dict(time_s=sample / RATE, confidence=1.0, emitted=True)
                for sample in oracle_p
            ]
        rows, valid, windows = [], [], []
        half = HALF_POLARITY_WINDOW
        for i, (p, length) in enumerate(
            zip(p_rows, time.sum(-1).tolist(), strict=True)
        ):
            center = round(p["time_s"] * RATE)
            if p["emitted"] and half <= center <= length - half:
                windows.append(waveform[i, :, center - half : center + half])
                valid.append(i)
            rows.append(dict(P=p, positive_probability=None))
        if windows:
            wave = torch.stack(windows)
            peak = wave.abs().amax(dim=(1, 2), keepdim=True)
            nonzero = peak.flatten().gt(0)
            if nonzero.any():
                filtered = [
                    i for i, okay in zip(valid, nonzero.tolist(), strict=True) if okay
                ]
                crop_args, crop_kwargs = raw_inputs(
                    wave[nonzero], component_mask=component[filtered]
                )
                logits = seismic(*crop_args, POLARITY, **crop_kwargs)
                for i, prob in zip(
                    filtered, logits.float().softmax(-1)[:, 1].tolist(), strict=True
                ):
                    rows[i].update(
                        positive_probability=prob, label="up" if prob >= 0.5 else "down"
                    )
        return rows
    output = seismic.decode(encoded, (task,), log_amplitude_scale=amp)[task].float()
    if not torch.isfinite(output).all():
        raise ValueError(f"Non-finite native {task} output")
    if task == PICK:
        return peaks(output, time, thresholds)
    if task in (DETECT, PHASE):
        probs = output.sigmoid() if task == DETECT else output.softmax(-1)[:, 1]
        cutoff = thresholds[DETECT] if task == DETECT else 0.5
        labels = ("noise", "earthquake") if task == DETECT else ("P", "S")
        return [
            dict(positive_probability=p, label=labels[int(p >= cutoff)])
            for p in probs.tolist()
        ]
    if task == AZIMUTH:
        return [
            dict(value=math.degrees(math.atan2(a, b)) % 360, unit="deg")
            for a, b in output.tolist()
        ]
    if task == DISTANCE:
        return [dict(value=v, unit="km") for v in output.tolist()]
    if task == MAG:
        result = []
        for values, question in zip(output.tolist(), questions, strict=True):
            scale = requested_scale(question)
            result.append(
                dict(value=values[SCALES.index(scale)], magnitude_type=scale)
                if scale
                else dict(value=None, failure="missing_or_ambiguous_magnitude_scale")
            )
        return result
    raise ValueError(f"Unexpected task: {task}")

TASK_TOKENS = {
    DETECT: "<TASK_DETECT>",
    PHASE: "<TASK_PHASE_PS>",
    PICK: "<TASK_PICK_PS>",
    POLARITY: "<TASK_POLARITY>",
    AZIMUTH: "<TASK_BACK_AZIMUTH>",
    DISTANCE: "<TASK_DISTANCE>",
    MAG: "<TASK_MAGNITUDE>",
}

VERBALIZERS = {
    DETECT: "地震检测 earthquake detection",
    PHASE: "震相识别 phase identification",
    PICK: "初至到时拾取 arrival picking",
    POLARITY: "初动极性 first motion polarity",
    AZIMUTH: "反方位角 back azimuth",
    DISTANCE: "震中距 epicentral distance",
    MAG: "震级 earthquake magnitude",
}

class SingleTaskGenerator(nn.Module):

    def __init__(self, seismic, tokenizer):
        super().__init__()
        self.seismic = seismic
        self.config = seismic.config
        self.tokenizer = tokenizer
        self.old_vocab_size = len(tokenizer)
        base_vocab = tokenizer.get_vocab()
        if set(base_vocab.values()) != set(range(self.old_vocab_size)):
            raise ValueError("Expected a contiguous original Qwen tokenizer vocabulary")
        backbone = seismic.encoder.backbone
        if (
            not backbone.config.tie_word_embeddings
            or self.old_vocab_size > self.embedding.num_embeddings
        ):
            raise ValueError("Expected Qwen's original tied vocabulary projection")
        self.eos = tokenizer.eos_token_id
        self.bos = tokenizer.bos_token_id
        if self.bos is None:
            self.bos = backbone.config.bos_token_id
        if self.bos is None:
            self.bos = self.eos
        self.pad = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos
        )
        if any(
            token is None or not 0 <= token < self.old_vocab_size
            for token in (self.bos, self.eos, self.pad)
        ):
            raise ValueError(
                "Original Qwen vocabulary must define valid sequence boundary IDs"
            )

        initial = []
        for task in TASKS:
            ids = tokenizer.encode(VERBALIZERS[task], add_special_tokens=False)
            initial.append(self.embedding.weight.detach()[ids].float().mean(0))
        tokens = [TASK_TOKENS[t] for t in TASKS]
        added = tokenizer.add_tokens(tokens, special_tokens=True)
        self.task_ids = dict(
            zip(TASKS, tokenizer.convert_tokens_to_ids(tokens), strict=True)
        )
        if (
            added != len(TASKS)
            or list(self.task_ids.values())
            != list(range(self.old_vocab_size, self.old_vocab_size + len(TASKS)))
            or any(
                tokenizer.encode(token, add_special_tokens=False)
                != [self.task_ids[task]]
                for task, token in zip(TASKS, tokens, strict=True)
            )
        ):
            raise ValueError("Each action must have its own appended tokenizer ID")
        self.task_rows = nn.Parameter(torch.stack(initial))
        self.id_to_task = {token: task for task, token in self.task_ids.items()}
        self.actions = (*self.task_ids.values(), self.eos)
        self.requires_grad_(False).eval()

    @property
    def embedding(self):
        return self.seismic.encoder.backbone.get_input_embeddings()

    def question_ids(self, questions):
        return [self.text_ids(question, 256) for question in questions]

    def text_ids(self, text, limit):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected a nonempty text block")
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not 0 < len(ids) <= limit or any(
            i >= self.old_vocab_size or i in (self.bos, self.eos) for i in ids
        ):
            raise ValueError(
                "Text block exceeded its limit or contained a control token"
            )
        return ids

    def sequence_states(self, args, kwargs, contexts, positions):
        ids, mask = padded_tokens(contexts, self.pad)
        ids, mask = ids.to(args[0].device), mask.to(args[0].device)
        special = ids >= self.old_vocab_size
        text = self.embedding(ids.masked_fill(special, self.pad))
        learned = F.embedding((ids - self.old_vocab_size).clamp_min(0), self.task_rows)
        text = torch.where(special[..., None], learned.to(text.dtype), text)
        _, states = self.seismic.encoder.encode_sequence(
            *args,
            **kwargs,
            suffix_ids=ids,
            suffix_mask=mask,
            suffix_embeddings=text,
            bos_token_id=self.bos,
        )
        positions = torch.as_tensor(positions, device=ids.device)
        return states[
            torch.arange(len(contexts), device=ids.device)[:, None], positions
        ]

    def execute_action(
        self, token, encoded, args, kwargs, questions, thresholds, *, oracle_p=None
    ):
        if token not in self.id_to_task:
            raise ValueError(f"Token {token} is not an executable task")
        task = self.id_to_task[token]
        amplitude = kwargs["log_amplitude_scale"]
        if task == MAG and amplitude is None:
            return [
                {"value": None, "failure": "missing_amplitude_scale"} for _ in questions
            ]
        return execute(
            self.seismic,
            encoded,
            args,
            amplitude,
            task,
            questions,
            thresholds,
            oracle_p=oracle_p,
        )

def set_logits(model, args, kwargs, questions):
    contexts = model.question_ids(questions)
    states = model.sequence_states(
        args, kwargs, contexts, [[len(c) - 1] for c in contexts]
    )
    return model.task_set_head(states[:, 0].float()).float(), [len(c) for c in contexts]

def calibrated_prediction(task, pred, thresholds):
    if pred is None:
        return None
    if task == DETECT:
        label = (
            "earthquake"
            if pred["positive_probability"] >= thresholds[DETECT]
            else "noise"
        )
        return dict(pred, label=label)
    if task == PICK:
        return {
            phase: dict(p, emitted=p["confidence"] >= thresholds[phase])
            for phase, p in pred.items()
        }
    if task == POLARITY:
        p = pred["P"]
        return dict(pred, P=dict(p, emitted=p["confidence"] >= thresholds["P"]))
    return pred

def closed_feedback(task, result, thresholds):
    result = calibrated_prediction(task, result, thresholds)
    if task == POLARITY and not result["P"]["emitted"]:
        return {"P": result["P"], "positive_probability": None}
    return result

