"""Hand-crafted features per window from wrist signals, plus the position-only control.

Feature groups (fixed column sets, so every window has the same columns; failures give NaN,
which the model Pipeline imputes with training-fold statistics):
- POS  : position-only control (Tao et al. 2026): elapsed time since recording start
- HRV  : from BVP 64 Hz. Time domain, Poincare SD1/SD2, HF power (0.15-0.40 Hz).
         LF is NOT computed: 60 s windows are too short for LF (Task Force 1996 asks >= 2 min).
- EDA  : 4 Hz. Level statistics, tonic/phasic decomposition (cvxEDA when cvxopt is installed),
         skin conductance responses.
- TEMP : 4 Hz. Level statistics and slope.
- ACC  : 32 Hz. Per-axis and magnitude statistics.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import signal as sps

from windows import slice_signal

HRV_COLS = ["HR_mean", "NN_mean", "NN_median", "SDNN", "RMSSD", "SDSD", "pNN50", "pNN20",
            "NN_iqr", "NN_mad", "CVNN", "CVSD", "NN_min", "NN_max", "SD1", "SD2", "SD1_SD2",
            "HF_power", "HF_log", "n_beats"]
EDA_COLS = ["eda_mean", "eda_std", "eda_min", "eda_max", "eda_range", "eda_slope",
            "tonic_mean", "tonic_std", "tonic_slope", "phasic_mean", "phasic_std", "phasic_max",
            "scr_count", "scr_amp_mean", "scr_amp_sum"]
TEMP_COLS = ["temp_mean", "temp_std", "temp_min", "temp_max", "temp_slope"]
ACC_COLS = [f"acc_{a}_{s}" for a in ("x", "y", "z") for s in ("mean", "std")] + \
           ["acc_mag_mean", "acc_mag_std", "acc_mag_max", "acc_mag_energy"]
POS_COLS = ["elapsed_s", "elapsed_frac"]

GROUPS = {"POS": POS_COLS, "HRV": HRV_COLS, "EDA": EDA_COLS, "TEMP": TEMP_COLS, "ACC": ACC_COLS}


def _slope(x: np.ndarray, fs: float) -> float:
    if len(x) < 2:
        return np.nan
    t = np.arange(len(x)) / fs
    return float(np.polyfit(t, x, 1)[0])


# ---------------------------------------------------------------- HRV
def rr_from_bvp(bvp: np.ndarray, fs: int = 64) -> np.ndarray:
    """Inter-beat intervals in ms from a BVP segment (NeuroKit2 Elgendi peaks)."""
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = nk.ppg_clean(bvp, sampling_rate=fs)
        _, info = nk.ppg_peaks(clean, sampling_rate=fs, correct_artifacts=True)
    peaks = np.asarray(info["PPG_Peaks"])
    rr = np.diff(peaks) / fs * 1000.0
    # physiologically plausible range: 300-2000 ms (30-200 bpm)
    return rr[(rr >= 300) & (rr <= 2000)]


def hrv_features(rr: np.ndarray) -> dict:
    out = dict.fromkeys(HRV_COLS, np.nan)
    out["n_beats"] = float(len(rr))
    if len(rr) < 10:
        return out
    d = np.diff(rr)
    out.update({
        "HR_mean": float(np.mean(60000.0 / rr)), "NN_mean": float(np.mean(rr)),
        "NN_median": float(np.median(rr)), "SDNN": float(np.std(rr, ddof=1)),
        "RMSSD": float(np.sqrt(np.mean(d ** 2))), "SDSD": float(np.std(d, ddof=1)),
        "pNN50": float(np.mean(np.abs(d) > 50) * 100), "pNN20": float(np.mean(np.abs(d) > 20) * 100),
        "NN_iqr": float(np.subtract(*np.percentile(rr, [75, 25]))),
        "NN_mad": float(np.median(np.abs(rr - np.median(rr)))),
        "NN_min": float(rr.min()), "NN_max": float(rr.max()),
    })
    out["CVNN"] = out["SDNN"] / out["NN_mean"]
    out["CVSD"] = out["RMSSD"] / out["NN_mean"]
    sd1 = np.sqrt(0.5) * np.std(d, ddof=1)
    sd2 = np.sqrt(max(2 * np.var(rr, ddof=1) - 0.5 * np.var(d, ddof=1), 0.0))
    out.update({"SD1": float(sd1), "SD2": float(sd2),
                "SD1_SD2": float(sd1 / sd2) if sd2 > 0 else np.nan})
    # HF power from the RR series resampled at 4 Hz
    t = np.cumsum(rr) / 1000.0
    if t[-1] - t[0] >= 30:
        grid = np.arange(t[0], t[-1], 0.25)
        rr_i = np.interp(grid, t, rr) - np.mean(rr)
        f, p = sps.welch(rr_i, fs=4.0, nperseg=min(len(rr_i), 128))
        band = (f >= 0.15) & (f <= 0.40)
        hf = float(np.trapezoid(p[band], f[band])) if band.sum() > 1 else np.nan
        out["HF_power"] = hf
        out["HF_log"] = float(np.log(hf)) if hf and hf > 0 else np.nan
    return out


# ---------------------------------------------------------------- EDA
def eda_features(eda: np.ndarray, fs: int = 4, method: str = "cvxeda") -> dict:
    out = dict.fromkeys(EDA_COLS, np.nan)
    if len(eda) < fs * 10:
        return out
    out.update({"eda_mean": float(np.mean(eda)), "eda_std": float(np.std(eda)),
                "eda_min": float(np.min(eda)), "eda_max": float(np.max(eda)),
                "eda_range": float(np.ptp(eda)), "eda_slope": _slope(eda, fs)})
    try:
        import neurokit2 as nk
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comp = nk.eda_phasic(eda, sampling_rate=fs, method=method)
            tonic, phasic = comp["EDA_Tonic"].to_numpy(), comp["EDA_Phasic"].to_numpy()
            _, info = nk.eda_peaks(phasic, sampling_rate=fs)
        amps = np.asarray(info.get("SCR_Amplitude", []), float)
        amps = amps[~np.isnan(amps)]
        out.update({"tonic_mean": float(np.mean(tonic)), "tonic_std": float(np.std(tonic)),
                    "tonic_slope": _slope(tonic, fs), "phasic_mean": float(np.mean(phasic)),
                    "phasic_std": float(np.std(phasic)), "phasic_max": float(np.max(phasic)),
                    "scr_count": float(len(amps)),
                    "scr_amp_mean": float(np.mean(amps)) if len(amps) else 0.0,
                    "scr_amp_sum": float(np.sum(amps)) if len(amps) else 0.0})
    except Exception:  # decomposition can fail on flat or very short signals
        pass
    return out


# ---------------------------------------------------------------- TEMP, ACC
def temp_features(temp: np.ndarray, fs: int = 4) -> dict:
    if len(temp) == 0:
        return dict.fromkeys(TEMP_COLS, np.nan)
    return {"temp_mean": float(np.mean(temp)), "temp_std": float(np.std(temp)),
            "temp_min": float(np.min(temp)), "temp_max": float(np.max(temp)),
            "temp_slope": _slope(temp, fs)}


def acc_features(acc: np.ndarray) -> dict:
    out = dict.fromkeys(ACC_COLS, np.nan)
    if len(acc) == 0:
        return out
    acc = np.asarray(acc, float).reshape(len(acc), -1)
    for i, a in enumerate(("x", "y", "z")):
        out[f"acc_{a}_mean"] = float(np.mean(acc[:, i]))
        out[f"acc_{a}_std"] = float(np.std(acc[:, i]))
    mag = np.linalg.norm(acc, axis=1)
    out.update({"acc_mag_mean": float(np.mean(mag)), "acc_mag_std": float(np.std(mag)),
                "acc_mag_max": float(np.max(mag)), "acc_mag_energy": float(np.mean(mag ** 2))})
    return out


# ---------------------------------------------------------------- per window
def position_features(windows: pd.DataFrame) -> pd.DataFrame:
    """Position-only control: where the window sits in the session schedule, no signal at all."""
    return pd.DataFrame({"elapsed_s": windows["t_start"].to_numpy(),
                         "elapsed_frac": (windows["t_start"] / windows["session_duration_s"]).to_numpy()},
                        index=windows.index)


def signal_features(recordings, windows: pd.DataFrame, eda_method: str = "cvxeda") -> pd.DataFrame:
    """HRV + EDA + TEMP + ACC for every window. Each window uses only its own samples."""
    by_subject = {r.subject: r for r in recordings}
    rows = []
    for _, w in windows.iterrows():
        rec = by_subject[w["subject"]]
        bvp = slice_signal(rec, "BVP", w["t_start"], w["t_end"])
        eda = slice_signal(rec, "EDA", w["t_start"], w["t_end"])
        temp = slice_signal(rec, "TEMP", w["t_start"], w["t_end"])
        acc = slice_signal(rec, "ACC", w["t_start"], w["t_end"])
        try:
            rr = rr_from_bvp(bvp, rec.rates["BVP"])
        except Exception:
            rr = np.array([])
        row = {}
        row.update(hrv_features(rr))
        row.update(eda_features(eda, rec.rates["EDA"], eda_method))
        row.update(temp_features(temp, rec.rates["TEMP"]))
        row.update(acc_features(acc))
        rows.append(row)
    return pd.DataFrame(rows, index=windows.index)


FEATURE_SETS = {
    # code -> list of groups (see PROTOCOL.md)
    "P0_position": ["POS"],
    "F1_hrv": ["HRV"],
    "F2_eda_temp_acc": ["EDA", "TEMP", "ACC"],
    "F3_classic_all": ["HRV", "EDA", "TEMP", "ACC"],
}


def select(features: pd.DataFrame, groups) -> pd.DataFrame:
    cols = [c for g in groups for c in GROUPS[g]]
    return features[cols]
