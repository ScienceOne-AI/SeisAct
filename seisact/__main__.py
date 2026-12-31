"""Run one observation from a local NumPy file."""
import argparse
import json
import numpy as np
from . import SeisAct, TASKS


def main():
    parser = argparse.ArgumentParser(description="Native SeisAct-1.7B inference for ENZ waveforms at 100 Hz")
    parser.add_argument("waveform", help="NumPy .npy file with shape [3, samples]")
    parser.add_argument("question", help="Natural-language measurement request")
    parser.add_argument("--model-dir", help="Local SeisAct-1.7B checkpoint directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--manual-p-sample", type=int)
    parser.add_argument("--task", choices=TASKS, action="append", help="Bypass routing. Repeat for multiple tasks.")
    parser.add_argument("--log-amplitude-scale", type=float, help="Original log10 peak for normalized input")
    args = parser.parse_args()
    x = np.load(args.waveform, allow_pickle=False)
    model = SeisAct.from_pretrained(args.model_dir, device=args.device)
    scale = "auto" if args.log_amplitude_scale is None else args.log_amplitude_scale
    result = model(x, args.question, manual_p_sample=args.manual_p_sample, tasks=args.task,
                   log_amplitude_scale=scale)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
