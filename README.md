# SeisAct

[![arXiv](https://img.shields.io/badge/arXiv-2612.44155-b31b1b.svg)](https://arxiv.org/abs/2612.44155)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ScienceOne--AI%2FSeisAct-blue)](https://huggingface.co/ScienceOne-AI/SeisAct)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch 2.6.0](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Official inference repository for **SeisAct-1.7B**, accompanying the manuscript:

> **Unifying seismic measurements reveals computational plasticity in a large language model**  
> Zicheng Gai, Jiahao Zhao, Jingyi Wang, Jiale Tang, Nan Xu, and Daniel Dajun Zeng

## Overview

**SeisAct-1.7B** is a single unified model that performs **seven core single-station seismic measurement tasks** (eight scored outputs) from a three-component 100 Hz seismogram using a single set of weights. It couples a high-resolution multiscale convolutional waveform frontend with a LoRA-adapted `Qwen3-1.7B-Base` backbone through a dual-resolution architecture, CNN-skip local fusion, and three measurement heads, paired with an optional natural-language task router.

- **Paper (arXiv):** [arXiv:2612.44155](https://arxiv.org/abs/2612.44155)
- **Model Checkpoint (Hugging Face):** [`ScienceOne-AI/SeisAct`](https://huggingface.co/ScienceOne-AI/SeisAct)

---

## Architecture & Supported Tasks

- **Input:** Single-station three-component waveform in **ENZ** (East, North, Vertical) channel order with shape `(3, samples)`, `float32`, sampled at **100 Hz**.
- **Waveform Encoder & Backbone:** A 4-stage multiscale CNN frontend converts 100 Hz waveforms into 12.5 Hz, 96-dimensional frames. Eight consecutive frames are grouped into 768-dimensional vectors and projected to 2,048-dimensional tokens (stride 64 samples / 0.64 s) for a 28-block LoRA-adapted **`Qwen3-1.7B-Base`** causal Transformer backbone.
- **Skip Fusion & Three-Head Decoder:** Contextual LLM states are fused with local CNN skip features and decoded by three specialized heads:
  - `global_head`: Masked mean pooling over valid tokens for event detection, back azimuth, epicentral distance, and magnitude (with $\log_{10} A$ peak-amplitude restoration for magnitude).
  - `local_head`: Upsamples fused features from 12.5 Hz to 100 Hz for P/S phase identification and P-wave first-motion polarity classification.
  - `picking_head`: Upsamples fused features from 12.5 Hz to 100 Hz to produce per-sample P and S arrival curves at 0.01 s resolution.
- **Self-Contained Checkpoint:** ~1.76B total parameters (1,759,852,760 parameters across 824 tensors in a single ~3.35 GiB `model.safetensors`, bundled with `config.json` and Qwen3 `tokenizer/`). Loading is strictly local and offline—no separate base model or adapter download is required.

| Task ID (`seisact.TASKS`) | Head | Output |
| --- | --- | --- |
| `event_detection` | Global | Earthquake probability (`positive_probability`) and `label` (`earthquake` / `noise`) |
| `phase_identification` | Local classification | S-wave probability and P/S phase label |
| `arrival_picking` | Local picking | P and S arrival times (seconds from input start), confidence scores, and `emitted` flags |
| `polarity_classification` | Local classification | P-wave position (`P`), upward probability (`positive_probability`), and polarity label |
| `back_azimuth_estimation` | Global | Station-to-epicenter back azimuth in degrees |
| `epicentral_distance_estimation` | Global | Epicentral distance in kilometers |
| `magnitude_estimation` | Global | Estimated magnitude value and magnitude scale (`ML`, `MD`, or `MW`) |

---

## Installation & Checkpoint Download

### 1. Install Dependencies

From the root of this repository, use **Python 3.10** with a compatible PyTorch build. The pinned dependencies in [`requirements.txt`](requirements.txt) match the verified inference environment:

```bash
python -m pip install -r requirements.txt
```

### 2. Download the Checkpoint

Download the self-contained checkpoint (`config.json`, `model.safetensors`, and `tokenizer/`) from [`ScienceOne-AI/SeisAct`](https://huggingface.co/ScienceOne-AI/SeisAct) into `./SeisAct-1.7B` (the default directory expected by `SeisAct.from_pretrained()` and ignored by `.gitignore`):

```bash
python -m pip install -U huggingface_hub
hf download ScienceOne-AI/SeisAct --local-dir ./SeisAct-1.7B
```

*(If using an older `huggingface_hub` CLI, run `huggingface-cli download ScienceOne-AI/SeisAct --local-dir ./SeisAct-1.7B`.)*

You can also place the checkpoint in another directory and pass its path explicitly to `SeisAct.from_pretrained(directory=...)` or `--model-dir`. Model loading is completely local (`local_files_only=True`) and never contacts an external hub.

---

## Quickstart

Prepare a NumPy `.npy` array containing a single 100 Hz three-component `float32` waveform of shape `(3, samples)` in **ENZ** (East, North, Vertical) order. The examples below assume `wave.npy` is present in the working directory.

### Python API

```python
import numpy as np
from seisact import SeisAct

# Load local checkpoint (use device="cuda:0" on a GPU with BF16 support)
model = SeisAct.from_pretrained("./SeisAct-1.7B", device="cpu")
wave = np.load("wave.npy", allow_pickle=False)

# 1. Pick P and S arrival times
picks = model(wave, "Pick the P and S arrivals.", tasks=["arrival_picking"])
print(picks["measurements"]["arrival_picking"])

# 2. Run multiple tasks in a single forward pass
multi = model(
    wave,
    "Detect event and estimate distance and back azimuth.",
    tasks=["event_detection", "epicentral_distance_estimation", "back_azimuth_estimation"],
)
print(multi["measurements"])

# 3. Polarity classification with a manual 0-based P-wave sample index
pol = model(
    wave,
    "Estimate P-wave first-motion polarity.",
    tasks=["polarity_classification"],
    manual_p_sample=1200,
)
print(pol["measurements"]["polarity_classification"])

# 4. Local magnitude from a peak-normalized waveform (supply original log10 peak)
mag = model(
    wave,
    "Estimate local magnitude ML.",
    tasks=["magnitude_estimation"],
    log_amplitude_scale=3.2,
)
print(mag["measurements"]["magnitude_estimation"])

# 5. Diagnostic mode: include raw pre-postprocessing decoder tensors (CPU)
diag = model(
    wave,
    "Pick the P and S arrivals.",
    tasks=["arrival_picking"],
    return_raw=True,
)
print(diag["raw"]["arrival_picking"].shape)
```

### Command-Line Interface

```bash
# Single-task execution on CPU
python -m seisact wave.npy "Pick the P and S arrivals." \
  --model-dir ./SeisAct-1.7B \
  --task arrival_picking

# Multiple tasks on a BF16-capable GPU
python -m seisact wave.npy "Detect event and pick P/S arrivals." \
  --model-dir ./SeisAct-1.7B \
  --device cuda:0 \
  --task event_detection \
  --task arrival_picking

# Polarity with manual P index, or magnitude with explicit log10 peak amplitude
python -m seisact wave.npy "Estimate P polarity." --model-dir ./SeisAct-1.7B --task polarity_classification --manual-p-sample 1200
python -m seisact wave.npy "Estimate ML." --model-dir ./SeisAct-1.7B --task magnitude_estimation --log-amplitude-scale 3.2
```

---

## Testing with Public Datasets

For a zero-download synthetic smoke test, official sources and license notes for the public seismic archives, ENZ preprocessing checklists, and runnable end-to-end STEAD & PNW examples, see [**`TESTING.md`**](TESTING.md). The guide runs directly on raw public seismic archives, whereas the full evaluation reported in the manuscript uses standardized data preparation as described in the paper.

---

## Measurement Conventions

* **Input Format:** Waveforms must be `float32` arrays of shape `(3, samples)` at **100 Hz** in **ENZ** (East, North, Vertical) channel order. Optional `time_mask` and `component_mask` arguments are supported by `SeisAct.predict()`.
* **Task Selection:** Pass explicit `tasks` (a single task name or a list from `seisact.TASKS`) for deterministic task selection; the optional natural-language router (used when `tasks` is omitted) was trained primarily on Chinese prompts and applies a 0.5 sigmoid threshold with argmax fallback (`fallback=True`), returning `selected_tasks`, `fallback`, and `measurements`.
* **P-Wave Polarity & Phase Identification:** `manual_p_sample` is a 0-based sample index. Polarity classification requires **200 samples on each side of P** (4 s / 400 samples total around P). Without `manual_p_sample`, the model first picks P automatically; a missing P pick or insufficient context on either side can yield a null polarity (`positive_probability: None`). Supply a single-phase window for `phase_identification`.
* **Magnitude & Amplitude Preservation:** Request local magnitude explicitly with `ML` (the query parser recognizes `ML`, `MD`, and `MW`; benchmark evaluation scores catalog $M_L$). Preserve absolute recording amplitude when preparing the input (`log_amplitude_scale="auto"`). For already peak-normalized waveforms, pass `log_amplitude_scale` as the original $\log_{10}$ peak amplitude. Passing `log_amplitude_scale=None` marks missing amplitude. An unspecified or ambiguous magnitude scale in the query string returns a failure.
* **Thresholds & Arrival Emission:** Thresholds stored in `config.json` (`event_detection: 0.95`, `P: 0.45`, `S: 0.40`) are the default evaluation thresholds. Pass `thresholds` as a dictionary to `predict()` to override them for an alternative evaluation policy. P and S picks form one task (`arrival_picking`), arrival times are reported in seconds from the start of the input window, and each phase's `emitted` flag indicates whether its confidence meets the acceptance threshold.
* **Diagnostics (`return_raw=True`):** Adds CPU tensors in `raw` for each requested task's decoder output prior to postprocessing, plus `logits` from the task router when routing is used (`None` when `tasks` is passed explicitly). For `polarity_classification`, the raw decoder tensor reflects the supplied window, while the final measurement uses the P-centered crop.
* **Precision & Reproducibility:** The model runs in evaluation mode under BF16 autocast (`torch.autocast(..., dtype=torch.bfloat16)`). Use the same hardware backend and pinned software versions in `requirements.txt` for exact numerical comparisons.

---

## Repository Structure

```text
.
├── .gitignore
├── LICENSE                        # Apache License 2.0 (SeisAct code & model weights)
├── README.md
├── TESTING.md                     # Smoke test & public-dataset preparation/testing guide
├── requirements.txt               # Pinned inference dependencies
└── seisact/
    ├── __init__.py                # Public exports (SeisAct, TASKS)
    ├── __main__.py                # CLI entry point (python -m seisact)
    ├── api.py                     # SeisAct.from_pretrained() and predict()
    ├── local_global_decoder.py    # 3-head decoder (local_head, global_head, picking_head)
    ├── peaks.py                   # Peak detection utility
    ├── runtime.py                 # SingleTaskGenerator, preprocessing, routing & postprocessing
    ├── seismic_qwen.py            # SeismicEncoder (Qwen3 + LoRA) & SeismicMultiTaskModel
    └── waveform.py                # Multiscale CNN WaveformFrontend & ChannelNorm
```

---

## License & Third-Party Notices

- **SeisAct Code & Weights:** Released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
- **Backbone & Tokenizer (`Qwen3-1.7B-Base`):** Built upon `Qwen/Qwen3-1.7B-Base` (**Apache-2.0 License**); the bundled tokenizer retains its original Apache-2.0 license in `tokenizer/LICENSE` inside the [Hugging Face checkpoint repository](https://huggingface.co/ScienceOne-AI/SeisAct).
- **Upstream Dataset Terms:** No waveform datasets are redistributed here. Users obtaining upstream datasets separately must respect source licenses and access restrictions (e.g., STEAD and INSTANCE are CC BY 4.0; NIED KiK-net requires registration and prohibits redistribution, sale, or alteration without authorization).

---

## Citation

```bibtex
@misc{gai2026seisact,
  title         = {Unifying seismic measurements reveals computational plasticity in a large language model},
  author        = {Gai, Zicheng and Zhao, Jiahao and Wang, Jingyi and Tang, Jiale and Xu, Nan and Zeng, Daniel Dajun},
  year          = {2026},
  eprint        = {2612.44155},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.44155}
}
```
