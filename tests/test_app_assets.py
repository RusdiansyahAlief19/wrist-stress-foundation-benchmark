"""The Android app's assets (written by src/app_assets.py) match their manifest and each other."""
import json
from pathlib import Path

import numpy as np
import pytest

ASSETS = Path(__file__).resolve().parents[1] / "android" / "app" / "src" / "main" / "assets"
pytestmark = pytest.mark.skipif(not (ASSETS / "manifest.json").exists(), reason="app assets not generated")


def _floats(name):
    return np.fromfile(ASSETS / name, dtype="<f4")


def test_binary_files_match_manifest():
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    for name in ("classic_features.bin", "papagei_segments.bin", "papagei_reference.bin"):
        assert _floats(name).size == np.prod(manifest[name]["shape"]), name


def test_classic_reference_covers_every_window():
    ref = json.loads((ASSETS / "classic_reference.json").read_text())
    X = _floats("classic_features.bin").reshape(ref["n_windows"], ref["n_features"])
    assert len(ref["feature_names"]) == X.shape[1] == 50
    for model in ("stress_F3_LogisticRegression.onnx", "stress_F3_SVM.onnx"):
        assert (ASSETS / model).exists()
        out = ref["models"][model]
        assert len(out["label"]) == len(out["p_stress"]) == X.shape[0]
        assert set(out["label"]) <= {0, 1}


def test_papagei_inputs_are_normalised_segments():
    segs = _floats("papagei_segments.bin").reshape(-1, 6, 1, 1250)
    assert np.allclose(segs.mean(axis=-1), 0, atol=0.1)          # z-scored before resampling
    emb = _floats("papagei_reference.bin").reshape(2, len(segs), 512)
    cos = np.sum(emb[0] * emb[1], 1) / (np.linalg.norm(emb[0], axis=1) * np.linalg.norm(emb[1], axis=1))
    assert cos.min() > 0.5                                          # int8 stays close to float32


def test_demo_session():
    demo = json.loads((ASSETS / "demo.json").read_text())
    w = demo["windows"]
    assert len(w) > 20 and {x["phase"] for x in w} >= {"Baseline", "Stress"}
    assert all(len(x["features"]) == 50 and len(x["bvp"]) == 320 and len(x["eda"]) == 120 for x in w)
    assert [x["t_start"] for x in w] == sorted(x["t_start"] for x in w)
    assert all(x["y"] == (x["phase"] == "Stress") for x in w)
