"""Mobile prototype, step 1: export models to ONNX and measure them on a CPU (PROTOCOL.md, Mobile).

Two candidates are exported:
  classic : F3 classic features -> Pipeline(imputer, scaler, logistic regression or SVM), the best
            light models in the WESAD binary LOSO results. Fitted on all WESAD binary windows with
            the usual tuning (GroupKFold(5) over subjects), exported with skl2onnx.
  papagei : the PaPaGei-S encoder (one 60 s window = six 10 s segments in, 512-d embedding out),
            exported with torch.onnx, plus an int8 copy (ONNX Runtime static QDQ quantisation, calibrated on unlabelled BVP windows).
For each file: size, median latency per window (batch 1, ONNX Runtime, this machine's CPU), and
agreement with the original model. LOSO MCC with the ONNX classic model is recomputed fold by fold,
so the number reported for the phone model comes from the exported model itself.
Phone numbers (latency, peak memory on Android) are measured separately on the device.

  python src/export_onnx.py --wesad-cache <Drive>/processed/wesad_binary_w60_s30.csv \
      --papagei-dir papagei --weights weights/papagei_s.pt --out-dir models --results results \
      --calibration-cache data/processed/physionet_binary_w60_s30.csv \
      --calibration-root data/raw/physionet_wearable
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_SETS, select  # noqa: E402
from models import PARAM_GRIDS, build_models  # noqa: E402


def latency_ms(sess, x, n=300):
    name = sess.get_inputs()[0].name
    for _ in range(20):
        sess.run(None, {name: x})
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t)), float(np.percentile(t, 90))


def to_onnx_sklearn(pipe, n_features):
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType
    return to_onnx(pipe, initial_types=[("features", FloatTensorType([None, n_features]))],
                   target_opset={"": 17, "ai.onnx.ml": 3},
                   options={id(pipe.steps[-1][1]): {"zipmap": False}})


def ort_session(model_bytes):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1            # one thread, closer to a phone's single-core budget
    return ort.InferenceSession(model_bytes, so, providers=["CPUExecutionProvider"])


def ort_scores(sess, X):
    out = sess.run(None, {"features": X.astype(np.float32)})
    pred, second = out[0].astype(int), out[1]
    return pred, (second[:, 1] if second.ndim == 2 else second)


def classic(args, out_dir: Path) -> dict:
    table = pd.read_csv(args.wesad_cache)
    X = select(table, FEATURE_SETS["F3_classic_all"]).to_numpy(float)
    y, g = table["y"].to_numpy(), table["subject"].to_numpy()
    res = {"feature_set": "F3_classic_all", "n_features": int(X.shape[1]),
           "feature_names": list(select(table, FEATURE_SETS["F3_classic_all"]).columns)}
    for m in ("LogisticRegression", "SVM"):
        gs = GridSearchCV(build_models(seed=0, n_jobs=1)[m], PARAM_GRIDS[m], scoring="matthews_corrcoef",
                          cv=GroupKFold(5), n_jobs=-1).fit(X, y, groups=g)
        onx = to_onnx_sklearn(gs.best_estimator_, X.shape[1]).SerializeToString()
        path = out_dir / f"stress_F3_{m}.onnx"
        path.write_bytes(onx)
        sess = ort_session(onx)
        pred, _ = ort_scores(sess, X)
        agree = float(np.mean(pred == gs.best_estimator_.predict(X)))
        # LOSO with the exported model: tune and fit per fold as in run_experiments, predict with ONNX
        lo_pred, lo_sk = np.empty_like(y), np.empty_like(y)
        for tr, te in LeaveOneGroupOut().split(X, y, g):
            f = GridSearchCV(clone(build_models(seed=0, n_jobs=1)[m]), PARAM_GRIDS[m],
                             scoring="matthews_corrcoef", cv=GroupKFold(5), n_jobs=-1).fit(X[tr], y[tr], groups=g[tr])
            lo_pred[te] = ort_scores(ort_session(to_onnx_sklearn(f.best_estimator_, X.shape[1])
                                                 .SerializeToString()), X[te])[0]
            lo_sk[te] = f.predict(X[te])
        med, p90 = latency_ms(sess, X[:1].astype(np.float32))
        res[m] = {"file": path.name, "bytes": len(onx), "best_params": gs.best_params_,
                  "agreement_with_sklearn_all_windows": agree,
                  "loso_mcc_onnx_float32": float(matthews_corrcoef(y, lo_pred)),
                  "loso_mcc_sklearn_float64": float(matthews_corrcoef(y, lo_sk)),
                  "loso_windows_changed_by_onnx": int(np.sum(lo_pred != lo_sk)),
                  "latency_ms_median": med, "latency_ms_p90": p90}
        print(m, {k: v for k, v in res[m].items() if k != "best_params"}, flush=True)
    return res


def calibration_segments(cache: str, root: str, n: int, seed: int = 0) -> np.ndarray:
    """(n, 6, 1, 1250) model input of n windows drawn at random from a PhysioNet window table.
    Labels are not used. Sorted by subject, so the calibration half and the test half of
    papagei() come from different people."""
    import physionet_wearable as pw
    from embed_papagei import window_segments
    from windows import slice_signal
    win = pd.read_csv(cache, usecols=["subject", "t_start", "t_end"])
    pick = win.sample(n=n, random_state=seed).sort_values(["subject", "t_start"])
    segs = []
    for subject, g in pick.groupby("subject", sort=True):
        rec = pw.load_subject(root, subject)
        fs = rec.rates["BVP"]
        segs += [window_segments(slice_signal(rec, "BVP", r.t_start, r.t_end), fs) for r in g.itertuples()]
    return np.stack(segs).astype(np.float32)[:, :, None, :]


def papagei(args, out_dir: Path) -> dict:
    import torch
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    from embed_papagei import load_model
    ours = sys.modules.pop("models")     # the PaPaGei repo has its own `models` package
    try:
        model = load_model(args.papagei_dir, args.weights, "cpu")
    finally:
        sys.modules["models"] = ours

    class Encoder(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):                     # (segments, 1, 1250) -> (512,) window embedding
            return self.m(x)[0].mean(dim=0)

    # PaPaGei pads with zeros (F.pad) before max pooling. ONNX Runtime's graph optimiser folds a
    # Pad followed by MaxPool into the MaxPool, whose own padding is -inf, which changes the output.
    # For export the zeros are added with Concat instead: same result, and nothing is folded.
    pool_cls = type(model.basicblock_list[1].max_pool)

    def pool_concat(self, x):
        p = self.kernel_size - 1                       # SAME padding with stride 1, as in PaPaGei
        left, right = p // 2, p - p // 2
        parts = [x.new_zeros(x.shape[:-1] + (left,))] if left else []
        parts += [x] + ([x.new_zeros(x.shape[:-1] + (right,))] if right else [])
        return self.max_pool(torch.cat(parts, dim=-1))

    enc = Encoder(model).eval()
    x = torch.randn(6, 1, 1250)
    f32 = out_dir / "papagei_s_window.onnx"
    original = pool_cls.forward
    pool_cls.forward = pool_concat
    try:
        with torch.no_grad():
            torch.onnx.export(enc, (x,), str(f32), input_names=["segments"], output_names=["embedding"],
                              opset_version=17, dynamo=False)
    finally:
        pool_cls.forward = original
    rng = np.random.default_rng(0)
    if args.calibration_cache:              # real BVP windows (no labels) from the Wearable Device Dataset
        segs = calibration_segments(args.calibration_cache, args.calibration_root, args.calibration_n)
    elif args.calibration_windows:
        segs = np.load(args.calibration_windows)["segments"].astype(np.float32)
    else:
        segs = rng.standard_normal((20, 6, 1, 1250)).astype(np.float32)

    class Reader(CalibrationDataReader):
        def __init__(self, data):
            self.it = iter({"segments": s} for s in data)

        def get_next(self):
            return next(self.it, None)

    # int8: static quantisation (QDQ, per-channel weights), calibrated on half of the windows,
    # compared with the float model on the other half
    calib, test = segs[: len(segs) // 2], segs[len(segs) // 2:]
    pre = out_dir / "papagei_s_window_pre.onnx"
    quant_pre_process(str(f32), str(pre))
    i8 = out_dir / "papagei_s_window_int8.onnx"
    quantize_static(str(pre), str(i8), Reader(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink()
    segs = test
    with torch.inference_mode():
        ref = np.stack([enc(torch.from_numpy(s)).numpy() for s in segs])
    res = {"input": "6 x 1 x 1250 (six 10 s segments at 125 Hz)", "output": "512-d embedding",
           "int8_calibration": {"source": ("PhysioNet windows, seed 0" if args.calibration_cache
                                           else args.calibration_windows or "random noise"),
                                "n_calibration": len(calib), "n_test": len(test)}}
    # the plain export (F.pad + MaxPool), to show what ONNX Runtime's Pad->MaxPool folding does
    naive = out_dir / "papagei_s_window_naive.onnx"
    with torch.no_grad():
        torch.onnx.export(enc, (x,), str(naive), input_names=["segments"], output_names=["embedding"],
                          opset_version=17, dynamo=False)
    sess = ort_session(naive.read_bytes())
    emb = np.stack([sess.run(None, {"segments": s})[0] for s in segs])
    cos = np.sum(emb * ref, 1) / (np.linalg.norm(emb, axis=1) * np.linalg.norm(ref, axis=1))
    res["plain_export_with_ort_optimisations"] = {"cosine_to_torch_min": float(cos.min()),
                                                  "cosine_to_torch_mean": float(cos.mean())}
    naive.unlink()
    for name, path in (("float32", f32), ("int8_static_qdq", i8)):
        sess = ort_session(path.read_bytes())
        emb = np.stack([sess.run(None, {"segments": s})[0] for s in segs])
        cos = np.sum(emb * ref, 1) / (np.linalg.norm(emb, axis=1) * np.linalg.norm(ref, axis=1))
        med, p90 = latency_ms(sess, segs[0], n=100)
        res[name] = {"file": path.name, "bytes": path.stat().st_size,
                     "cosine_to_torch_min": float(cos.min()), "cosine_to_torch_mean": float(cos.mean()),
                     "latency_ms_median": med, "latency_ms_p90": p90}
        print(name, res[name], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wesad-cache", required=True)
    ap.add_argument("--papagei-dir")
    ap.add_argument("--weights")
    ap.add_argument("--calibration-windows", help=".npz with 'segments' (n, 6, 1, 1250) of real BVP")
    ap.add_argument("--calibration-cache", help="PhysioNet window table; n windows are drawn from it (seed 0)")
    ap.add_argument("--calibration-root", default="data/raw/physionet_wearable")
    ap.add_argument("--calibration-n", type=int, default=60)
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import onnxruntime
    import skl2onnx
    summary = {"classic": classic(args, out_dir)}
    if args.papagei_dir and args.weights:
        summary["papagei"] = papagei(args, out_dir)
    summary["meta"] = {"machine": platform.processor() or platform.machine(), "python": platform.python_version(),
                       "onnxruntime": onnxruntime.__version__, "skl2onnx": skl2onnx.__version__,
                       "threads": 1, "note": "CPU of the machine that ran this script, not a phone",
                       "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(args.results).mkdir(parents=True, exist_ok=True)
    with open(Path(args.results) / "exp3_onnx_export.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print("wrote", Path(args.results) / "exp3_onnx_export.json")


if __name__ == "__main__":
    main()
