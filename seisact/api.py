import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from .runtime import SingleTaskGenerator, set_logits, raw_inputs, closed_feedback, POLARITY
from .seismic_qwen import SeismicMultiTaskModel, TASKS


class SeisAct:
    """Single-record inference using the trained instruction router and native heads."""

    def __init__(self, model, config):
        self.model = model
        self.config = config

    @classmethod
    def from_pretrained(cls, directory=None, device="cpu"):
        """Load a local model directory without contacting a model hub."""
        root = Path(directory or Path(__file__).resolve().parents[1] / "SeisAct-1.7B")
        spec = json.loads((root / "config.json").read_text())
        if spec["format_version"] != 1 or tuple(spec["tasks"]) != TASKS:
            raise ValueError("Incompatible model schema or task order")
        state = load_file(str(root / "model.safetensors"), device="cpu")
        seismic = SeismicMultiTaskModel(spec["model"])
        if spec["head_count"] != 3:
            raise ValueError("Expected the native three-head checkpoint")
        seismic.cnn_local_skip = spec["cnn_local_skip"]
        # Load before initializing the task vocabulary, which reads the embedding.
        seismic.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("seismic.")},
                                strict=True, assign=True)
        tokenizer = AutoTokenizer.from_pretrained(str(root / "tokenizer"), local_files_only=True)
        model = SingleTaskGenerator(seismic, tokenizer)
        model.task_set_head = torch.nn.Linear(seismic.encoder.hidden_size, len(TASKS))
        model.load_state_dict(state, strict=True, assign=True)
        if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
            raise RuntimeError("Uninitialized tensors")
        return cls(model.to(device).requires_grad_(False).eval(), spec)

    @torch.inference_mode()
    def predict(self, waveform, question, *, tasks=None, manual_p_sample=None,
                time_mask=None, component_mask=None, sample_rate_hz=100,
                thresholds=None, log_amplitude_scale="auto", return_raw=False):
        """ENZ waveform [3, samples]. Pass tasks to bypass natural-language routing."""
        m = self.model
        dev = m.task_rows.device
        if sample_rate_hz != self.config["sample_rate_hz"]:
            raise ValueError("Provide 100 Hz input")
        x = torch.as_tensor(waveform, dtype=torch.float32, device=dev)
        if x.ndim != 2 or x.shape[0] != 3 or not x.shape[1]:
            raise ValueError("Expected [3, samples] in ENZ order")
        args, cfg = raw_inputs(x.unsqueeze(0), time_mask, component_mask)
        if log_amplitude_scale != "auto":
            cfg["log_amplitude_scale"] = (None if log_amplitude_scale is None
                                          else x.new_tensor([float(log_amplitude_scale)]))
        if manual_p_sample is not None:
            if int(manual_p_sample) != manual_p_sample or not 0 <= manual_p_sample < x.shape[1]:
                raise ValueError("manual_p_sample must be an in-range sample index")
        cutoff = self.config["thresholds"] | (thresholds or {})
        logits = None
        fallback = False
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            if tasks is None:
                logits, _ = set_logits(m, args, cfg, [question])
                selected = [t for t, p in zip(TASKS, logits[0].sigmoid().tolist(), strict=True)
                            if p >= self.config["task_threshold"]]
                if not selected:
                    selected = [TASKS[int(logits[0].argmax())]]
                    fallback = True
            else:
                selected = [tasks] if isinstance(tasks, str) else list(tasks)
                if not selected or not set(selected) <= set(TASKS):
                    raise ValueError(f"Choose from {TASKS}")
            enc = m.seismic.encoder(*args, **cfg)
            results, raw = {}, {}
            for task in selected:
                if return_raw:
                    raw[task] = m.seismic.decode(enc, (task,), **cfg)[task].cpu().contiguous()
                manual = ([int(manual_p_sample)] if task == POLARITY
                          and manual_p_sample is not None else None)
                value = m.execute_action(m.task_ids[task], enc, args, cfg, [question],
                                         cutoff, oracle_p=manual)[0]
                results[task] = closed_feedback(task, value, cutoff)
        response = dict(selected_tasks=selected, fallback=fallback, measurements=results)
        if return_raw:
            response.update(raw=raw, logits=None if logits is None else logits.cpu())
        return response

    __call__ = predict
