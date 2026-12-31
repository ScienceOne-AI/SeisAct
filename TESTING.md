# Testing & Public Dataset Preparation Guide

This guide describes how to verify a local **SeisAct-1.7B** installation with a zero-download synthetic smoke test and how to prepare and run inference on public seismic waveforms. Download public seismic datasets directly from their official archives (or via [SeisBench](https://github.com/seisbench/seisbench)) under each provider's license. The steps below run directly on raw publicly available seismic datasets, while the evaluation reported in the manuscript follows the standardized data preparation described in the paper.

---

## 1. Zero-Download Smoke Test

Before downloading any seismic archive, verify end-to-end model loading, GPU/CPU inference, and CLI execution using a synthetic 60 s (`6000`-sample, 100 Hz) three-component `float32` waveform.

### Python API Smoke Test

```python
import numpy as np
from seisact import SeisAct, TASKS

# Create a deterministic 60 s synthetic waveform: shape (3, 6000), float32, 100 Hz ENZ
wave = np.random.default_rng(17).standard_normal((3, 6000)).astype("float32")
np.save("synth_wave.npy", wave)

# Load local checkpoint (use device="cpu" if no BF16-capable GPU is available)
model = SeisAct.from_pretrained("./SeisAct-1.7B", device="cuda:0")

# Run all 7 tasks deterministically (bypassing Pass-1 natural-language routing)
out = model(
    wave,
    "Measure all seismic parameters including local magnitude ML.",
    tasks=list(TASKS),
    return_raw=True,
)
assert out["selected_tasks"] == list(TASKS)
assert out["fallback"] is False
for task, tensor in out["raw"].items():
    assert tensor.device.type == "cpu" and tensor.isfinite().all()
print("Detection:", out["measurements"]["event_detection"])
print("Picking:", out["measurements"]["arrival_picking"])
print("Distance:", out["measurements"]["epicentral_distance_estimation"])
print("Back-azimuth:", out["measurements"]["back_azimuth_estimation"])
print("Magnitude:", out["measurements"]["magnitude_estimation"])

# Polarity with an explicit 0-based P-wave sample index (requires >=200 samples on each side)
pol = model(
    wave,
    "Estimate P-wave first-motion polarity.",
    tasks=["polarity_classification"],
    manual_p_sample=1000,
)
print("Polarity (manual P=1000):", pol["measurements"]["polarity_classification"])

# Magnitude invariance check: raw input ("auto") vs. peak-normalized + explicit log10 peak
peak = float(np.max(np.abs(wave)))
mag_norm = model(
    wave / peak,
    "Estimate local magnitude ML.",
    tasks=["magnitude_estimation"],
    log_amplitude_scale=float(np.log10(peak)),
)
assert np.isclose(
    out["measurements"]["magnitude_estimation"]["value"],
    mag_norm["measurements"]["magnitude_estimation"]["value"],
    atol=1e-5,
)
print("Smoke test PASSED.")
```

### CLI Smoke Test

```bash
# Multi-task deterministic inference (use --device cpu if no GPU is available)
python -m seisact synth_wave.npy "Detect event and pick P/S arrivals." \
  --model-dir ./SeisAct-1.7B \
  --device cuda:0 \
  --task event_detection \
  --task arrival_picking

# Polarity classification with manual P index
python -m seisact synth_wave.npy "Estimate P polarity." \
  --model-dir ./SeisAct-1.7B \
  --device cuda:0 \
  --task polarity_classification \
  --manual-p-sample 1000
```

*(Note: `*.npy` is ignored by `.gitignore`, so temporary test files such as `synth_wave.npy` will not pollute `git status`.)*

---

## 2. Public Benchmark Datasets & Licensing

Table 2 in the SeisAct manuscript evaluates models across **five public seismic datasets** (STEAD, INSTANCE, PNW-ML, CEED–NCEDC, and MLAAPDE). **INSTANCE** is excluded from training and used strictly for evaluation and source-geometry transfer. **KiK-net** was used only during training and is listed below for completeness.

| Dataset | Role in Paper | Official Source / Citation | SeisBench Class (if applicable) | Native Rate & Channel Order | License / Access Terms |
| --- | --- | --- | --- | --- | --- |
| **STEAD** | Train + Table 2 Eval | Mousavi et al. (2019), DOI: [`10.1109/ACCESS.2019.2947848`](https://doi.org/10.1109/ACCESS.2019.2947848) | `seisbench.data.STEAD` | **100 Hz**; SeisBench HDF5 is **`ZNE`** `(3, 6000)` *(reorder to `ENZ`)*; raw STEAD `merge.hdf5` is `(6000, 3)` `ENZ` *(transpose to `(3, 6000)`)* | **CC BY 4.0** |
| **INSTANCE** | Table 2 Eval + Transfer *(held out from training)* | Michelini et al. (2021), DOI: [`10.5194/essd-13-5509-2021`](https://doi.org/10.5194/essd-13-5509-2021); Data DOI: [`10.13127/instance`](https://doi.org/10.13127/instance) | `seisbench.data.InstanceCounts` | **100 Hz**; digital counts (v1) / event metadata (v3); check `component_order` (`ZNE` in SeisBench → reorder to `ENZ`) | **CC BY 4.0** |
| **PNW-ML** | Train + Table 2 Eval | Ni et al. (2023), DOI: [`10.26443/seismica.v2i1.368`](https://doi.org/10.26443/seismica.v2i1.368) | `seisbench.data.PNW` | **100 Hz**; native **`ENZ`** `(3, 15001)` (`float64` in HDF5 → cast to `float32`) | Public archive (see upstream PNW-ML terms) |
| **CEED–NCEDC** | Train + Table 2 Eval | Zhu et al. (2025), [`arXiv:2502.11500`](https://arxiv.org/abs/2502.11500); NCEDC DOI: [`10.7932/NCEDC`](https://doi.org/10.7932/NCEDC) | — | **100 Hz**; verify channel ordering (`ENZ`) and cast to `float32` | Public archive (see CEED / NCEDC terms) |
| **MLAAPDE** | Train + Table 2 Eval | Cole, Yeck & Benz (2023), DOI: [`10.1785/0220230021`](https://doi.org/10.1785/0220230021); USGS Data DOI: [`10.5066/P96FABIB`](https://doi.org/10.5066/P96FABIB) | — | **40 Hz native** — **must resample to 100 Hz** before inference; verify `ENZ` order | USGS public release (see upstream terms) |
| **KiK-net** *(training only)* | Train only *(not in Table 2)* | NIED, Japan (2019), DOI: [`10.17598/NIED.0004`](https://doi.org/10.17598/NIED.0004) | — | Surface & borehole strong-motion records (resampled to 100 Hz `ENZ` during training) | **Registration required.** NIED prohibits redistribution, sale, and alteration without separate authorization. |

---

## 3. Input Format & Preprocessing Checklist

Verify every item below before passing real waveforms into `SeisAct`:

1. **Sampling Rate (`100 Hz`):** `SeisAct.predict()` enforces `sample_rate_hz=100`. Resample non-100 Hz archives (such as 40 Hz MLAAPDE) to 100 Hz before calling the model (for example, `scipy.signal.resample_poly(wave, up=5, down=2, axis=-1)` for 40 Hz → 100 Hz).
2. **Shape & Dtype (`(3, samples)`, `float32`):** Pass a 2-D contiguous `float32` array of shape `(3, samples)`. Note that PNW HDF5 buckets store `float64`; always cast via `np.ascontiguousarray(wave, dtype=np.float32)`.
3. **Channel Order (`ENZ` = `[East, North, Vertical]`):**
   - **SeisBench STEAD HDF5** stores `data_format/component_order = b"ZNE"` → **reorder to ENZ via `wave[[2, 1, 0]]`**.
   - **SeisBench PNW HDF5** stores `data_format/component_order = b"ENZ"` → already in ENZ order.
   - **Original standalone STEAD `merge.hdf5`** stores `(6000, 3)` in `[E, N, Z]` columns → transpose via `wave.T`.
   - Always inspect `data_format/component_order` (or the stream channel codes `E/N/Z` or `1/2/Z`) rather than assuming order.
4. **Amplitude Preservation for Magnitude (`ML`):**
   - Keep waveforms in their unnormalized native recording units so `log_amplitude_scale="auto"` computes $\log_{10}(\max |x|)$ automatically.
   - If you already peak-normalized a waveform, supply `log_amplitude_scale=float(np.log10(original_peak_abs))`.
   - Always name the requested scale explicitly in the query string (e.g., `"Estimate local magnitude ML."`).
5. **Task-Specific Windowing:**
   - **Detection, Arrival Picking, Back Azimuth, Distance, Magnitude:** Standard 60 s (`6000`-sample) windows or full single-station records (e.g., 150 s / `15001` samples for PNW).
   - **First-Motion Polarity (`polarity_classification`):** Requires **200 samples (2 s) on each side of P**. Without `manual_p_sample`, SeisAct picks P first and crops `[p - 200 : p + 200]`; for benchmark evaluation against catalog picks, pass `manual_p_sample=<0-based P index>`.
   - **Phase Identification (`phase_identification`):** Pass a single-phase window (e.g., a 4 s / 400-sample or 8 s / 800-sample crop centered on a P or S arrival) rather than a full multi-phase record.
6. **Deterministic Benchmarking (`tasks=[...]`):** Pass explicit `tasks=[...]` (or `--task` on CLI) to bypass Pass-1 natural-language routing, matching the paper's Table 2 evaluation protocol.
7. **Back-Azimuth Convention:** SeisAct predicts the **station-to-epicenter back azimuth** (degrees clockwise from North, `[0, 360)`). Note that STEAD's `path_back_azimuth_deg` metadata column uses the 180°-opposite source-to-station azimuth (`(station_to_source + 180) % 360`); when comparing against STEAD metadata, compute the station→source azimuth from `(station_latitude_deg, station_longitude_deg)` to `(source_latitude_deg, source_longitude_deg)`.

---

## 4. Runnable End-to-End Test Snippets

### 4.1 Convert a SeisBench-Format HDF5 Record (STEAD or PNW) to ENZ `.npy`

If you have downloaded STEAD (`STEAD.hdf5` + `STEAD.csv`) or PNW (`waveforms.hdf5` + `metadata.csv`) in SeisBench HDF5 bucket format, the helper below extracts a record, checks `data_format/component_order`, reorders `ZNE → ENZ` automatically when needed, and writes a `(3, samples)` `float32` `.npy` file. *(Requires `h5py` and `pandas`, which are optional data-preparation tools outside `requirements.txt`.)*

```python
import h5py
import numpy as np
import pandas as pd


def load_seisbench_hdf5_enz(h5_path: str, trace_name: str) -> np.ndarray:
    """Load one record from a SeisBench bucket HDF5 file as (3, samples) float32 ENZ."""
    bucket, slice_spec = trace_name.split("$")
    idx_str, _, sample_slice = slice_spec.split(",")
    idx = int(idx_str)
    end_sample = int(sample_slice.split(":")[1]) if ":" in sample_slice else None

    with h5py.File(h5_path, "r") as f:
        order_raw = f["data_format"]["component_order"][()]
        order = order_raw.decode("utf-8") if isinstance(order_raw, bytes) else str(order_raw)
        wave = f["data"][bucket][idx, :3, :end_sample]

    if order == "ZNE":
        wave = wave[[2, 1, 0], :]
    elif order != "ENZ":
        raise ValueError(f"Unsupported component_order {order!r}; reorder manually to ENZ.")
    return np.ascontiguousarray(wave, dtype=np.float32)


# Example A — STEAD (test-split local earthquake; reorders ZNE -> ENZ)
stead_meta = pd.read_csv("STEAD.csv", low_memory=False)
stead_row = stead_meta[
    (stead_meta["split"] == "test") & (stead_meta["trace_category"] == "earthquake_local")
].iloc[0]
stead_wave = load_seisbench_hdf5_enz("STEAD.hdf5", stead_row["trace_name"])
np.save("stead_sample_enz.npy", stead_wave)
print(
    f"Saved STEAD {stead_row['trace_name']}: shape={stead_wave.shape}, "
    f"P={stead_row['trace_p_arrival_sample']/100:.2f}s, "
    f"S={stead_row['trace_s_arrival_sample']/100:.2f}s, "
    f"ML={stead_row['source_magnitude']}"
)

# Example B — PNW-ML (native ENZ, 15001 samples -> optional 60 s crop around P)
pnw_meta = pd.read_csv("metadata.csv", low_memory=False)
pnw_row = pnw_meta[
    pnw_meta["trace_P_arrival_sample"].notna()
    & pnw_meta["trace_S_arrival_sample"].notna()
    & pnw_meta["trace_P_polarity"].isin(["positive", "negative"])
].iloc[0]
pnw_wave = load_seisbench_hdf5_enz("waveforms.hdf5", pnw_row["trace_name"])
np.save("pnw_sample_enz.npy", pnw_wave)
print(
    f"Saved PNW {pnw_row['event_id']}: shape={pnw_wave.shape}, "
    f"P={pnw_row['trace_P_arrival_sample']/100:.2f}s, "
    f"S={pnw_row['trace_S_arrival_sample']/100:.2f}s, "
    f"polarity={pnw_row['trace_P_polarity']}, "
    f"ML={pnw_row['source_local_magnitude']}"
)
```

*(Alternative via the `seisbench` Python package: `pip install seisbench`, then load `ds = seisbench.data.STEAD(component_order="ENZ")` or `seisbench.data.PNW(component_order="ENZ")` and call `wave = np.ascontiguousarray(ds.get_waveforms(idx), dtype=np.float32)`.)*

### 4.2 Run SeisAct on Prepared Real Waveforms (Python API)

Once you have a `(3, samples)` `float32` ENZ `.npy` file (such as `stead_sample_enz.npy` or `pnw_sample_enz.npy`), run all 7 tasks—including single-phase crops for `phase_identification` and manual P-sample polarity—using only the core `seisact` dependencies:

```python
import numpy as np
from seisact import SeisAct, TASKS

model = SeisAct.from_pretrained("./SeisAct-1.7B", device="cuda:0")
wave = np.load("stead_sample_enz.npy", allow_pickle=False)
assert wave.ndim == 2 and wave.shape[0] == 3 and wave.dtype == np.float32

# 1. Full-window multi-task inference (all 7 tasks, explicit task IDs)
res = model(
    wave,
    "Measure all seismic parameters including local magnitude ML.",
    tasks=list(TASKS),
)
m = res["measurements"]
print("Event detection:", m["event_detection"])
print("Arrival picking:", m["arrival_picking"])
print("Distance (km):", m["epicentral_distance_estimation"])
print("Back-azimuth (deg, station->source):", m["back_azimuth_estimation"])
print("Local magnitude (ML):", m["magnitude_estimation"])
print("Polarity (auto-picked P):", m["polarity_classification"])

# 2. Single-phase 4 s crops for phase_identification (using picked or catalog P/S indices)
p_idx = round(m["arrival_picking"]["P"]["time_s"] * 100)
s_idx = round(m["arrival_picking"]["S"]["time_s"] * 100)
for name, center in [("P-crop", p_idx), ("S-crop", s_idx)]:
    if 200 <= center <= wave.shape[1] - 200:
        crop = np.ascontiguousarray(wave[:, center - 200 : center + 200], dtype=np.float32)
        phase_out = model(crop, "Identify phase P or S.", tasks=["phase_identification"])
        print(f"Phase ID ({name}):", phase_out["measurements"]["phase_identification"])

# 3. Polarity with explicit 0-based P sample index (e.g., catalog P pick)
if 200 <= p_idx <= wave.shape[1] - 200:
    pol_manual = model(
        wave,
        "Estimate P-wave first-motion polarity.",
        tasks=["polarity_classification"],
        manual_p_sample=p_idx,
    )
    print("Polarity (manual P):", pol_manual["measurements"]["polarity_classification"])
```

### 4.3 Run SeisAct on Prepared Real Waveforms (CLI)

```bash
# Deterministic multi-task inference on GPU
python -m seisact stead_sample_enz.npy "Detect event, pick P/S, estimate distance, back azimuth, and ML." \
  --model-dir ./SeisAct-1.7B \
  --device cuda:0 \
  --task event_detection \
  --task arrival_picking \
  --task epicentral_distance_estimation \
  --task back_azimuth_estimation \
  --task magnitude_estimation

# Polarity classification with an explicit 0-based P sample index
python -m seisact stead_sample_enz.npy "Estimate P-wave first-motion polarity." \
  --model-dir ./SeisAct-1.7B \
  --device cuda:0 \
  --task polarity_classification \
  --manual-p-sample 700
```
