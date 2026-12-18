"""Frozen PaPaGei-S embeddings for every window (representation E1 in PROTOCOL.md).

Preprocessing follows the PaPaGei repository (Pillai et al., ICLR 2025):
  1. Chebyshev II band-pass 0.5-12 Hz, order 4, 20 dB, zero-phase (same as pyPPG Preprocess;
     at 64 Hz pyPPG applies no extra smoothing, so this is identical without the pyPPG dependency)
  2. split the 60 s window into six 10 s segments
  3. z-score each segment
  4. resample 64 Hz -> 125 Hz (polyphase, as resample_batch_signal)
  5. PaPaGei-S forward pass, first output = 512-d embedding per segment
  6. mean over the six segments -> one 512-d vector per window
Each window uses only its own samples. No label is used.

Usage (Colab, GPU):
  git clone https://github.com/nokia-bell-labs/papagei-foundation-model papagei
  # download papagei_s.pt from https://zenodo.org/records/13983110
  python src/embed_papagei.py --papagei-dir papagei --weights weights/papagei_s.pt \
      --windows data/processed/wesad_binary_w60_s30.csv --wesad-root data/raw/WESAD \
      --out data/processed/emb_papagei_binary_w60_s30.csv
  # Wearable Device Dataset (PhysioNet): --dataset physionet --root data/raw/physionet_wearable
  # exported encoder (e.g. int8, from export_onnx.py): --onnx models/papagei_s_window_int8.onnx
"""
from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physionet_wearable  # noqa: E402
import wesad  # noqa: E402
from windows import slice_signal  # noqa: E402

FS_TARGET = 125
SEG_S = 10
MODEL_CONFIG = {"base_filters": 32, "kernel_size": 3, "stride": 2, "groups": 1, "n_block": 18,
                "n_classes": 512, "n_experts": 3}


def bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    b, a = sps.cheby2(4, 20, [0.5, 12], "bandpass", fs=fs)
    return sps.filtfilt(b, a, x)


def resample(x: np.ndarray, fs: float, fs_target: float) -> np.ndarray:
    fo, ft = Fraction(fs).limit_denominator(), Fraction(fs_target).limit_denominator()
    lcm = np.lcm(fo.denominator, ft.denominator)
    a, b = (fo * lcm).numerator, (ft * lcm).numerator
    g = gcd(a, b)
    return sps.resample_poly(x, b // g, a // g, axis=-1)


def window_segments(bvp: np.ndarray, fs: int) -> np.ndarray:
    """(n_segments, 1250) model input for one window."""
    x = bandpass(bvp, fs)
    seg = fs * SEG_S
    n = len(x) // seg
    segs = x[: n * seg].reshape(n, seg)
    segs = (segs - segs.mean(axis=1, keepdims=True)) / (segs.std(axis=1, keepdims=True) + 1e-8)
    return resample(segs, fs, FS_TARGET)


def load_model(papagei_dir: str, weights: str | None, device: str):
    import torch
    sys.path.insert(0, str(Path(papagei_dir).resolve()))
    from models.resnet import ResNet1DMoE
    model = ResNet1DMoE(in_channels=1, **MODEL_CONFIG)
    if weights:
        state = torch.load(weights, map_location="cpu")
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(state)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papagei-dir", help="clone of the PaPaGei repo (not needed with --onnx)")
    ap.add_argument("--weights", help="papagei_s.pt; omit only for shape tests (random weights)")
    ap.add_argument("--windows", required=True, help="feature cache CSV from run_experiments.py")
    ap.add_argument("--dataset", choices=["wesad", "physionet"], default="wesad")
    ap.add_argument("--root", help="dataset folder (same as --wesad-root for WESAD)")
    ap.add_argument("--wesad-root", help="kept for older commands; same as --root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--onnx", help="window encoder from export_onnx.py (e.g. the int8 copy) instead of torch")
    args = ap.parse_args()

    if args.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        device = f"onnx:{Path(args.onnx).name}"
    else:
        if not args.papagei_dir:
            ap.error("--papagei-dir is required without --onnx")
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_model(args.papagei_dir, args.weights, device)
    root = args.root or args.wesad_root
    if not root:
        ap.error("--root is required")
    win = pd.read_csv(args.windows, usecols=["subject", "t_start", "t_end"])
    rows = []
    t0 = time.time()
    for subject, g in win.groupby("subject", sort=False):
        rec = (wesad.load_subject(root, int(subject[1:])) if args.dataset == "wesad"
               else physionet_wearable.load_subject(root, subject))
        fs = rec.rates["BVP"]
        segs = [window_segments(slice_signal(rec, "BVP", r.t_start, r.t_end), fs)
                for r in g.itertuples()]
        if args.onnx:                     # the exported encoder already averages the six segments
            for r, sg in zip(g.itertuples(), segs):
                e = sess.run(None, {"segments": sg.astype(np.float32)[:, None, :]})[0]
                rows.append([r.subject, r.t_start, *e])
            print(f"{subject}: {len(g)} windows, {time.time() - t0:.0f} s", flush=True)
            continue
        n_per = [len(s) for s in segs]
        X = torch.tensor(np.concatenate(segs), dtype=torch.float32).unsqueeze(1)
        embs = []
        with torch.inference_mode():
            for i in range(0, len(X), args.batch):
                embs.append(model(X[i:i + args.batch].to(device))[0].cpu().numpy())
        embs = np.concatenate(embs)
        start = np.r_[0, np.cumsum(n_per)[:-1]]
        for (r, s, n) in zip(g.itertuples(), start, n_per):
            rows.append([r.subject, r.t_start, *embs[s:s + n].mean(axis=0)])
        print(f"{subject}: {len(g)} windows, {time.time() - t0:.0f} s", flush=True)
    cols = ["subject", "t_start"] + [f"papagei_{i}" for i in range(MODEL_CONFIG["n_classes"])]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=cols)
    emb_cols = cols[2:]
    df[emb_cols] = df[emb_cols].astype(np.float32)
    # no global float_format: t_start must keep full precision, it is the join key
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} windows, device={device}, "
          f"weights={'random' if not (args.weights or args.onnx) else args.onnx or args.weights})")


if __name__ == "__main__":
    main()
