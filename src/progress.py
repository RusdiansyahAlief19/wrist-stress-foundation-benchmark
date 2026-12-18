"""Progress of scripts/run_all.sh, read from the checkpoint files on Drive.

  python src/progress.py --drive-dir /content/drive/MyDrive/stress-research
  python src/progress.py --drive-dir ... --watch 60      # refresh every 60 s (Colab cell)

Counts finished (scheme, feature set, model, seed) runs per stage. The time estimate weights runs
by their typical cost on a free Colab CPU (measured from earlier logs), so it is approximate.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

SCHEMES = ["loso", "random"]
MODELS = {"LogisticRegression": 1, "SVM": 1, "RandomForest": 1, "XGBoost": 1}   # seeds per model (Deviation 1)
LR_SVM = ["LogisticRegression", "SVM"]                                              # Deviation 2
# approximate minutes per run on a free Colab CPU
COST = {("loso", "LogisticRegression"): 0.2, ("loso", "SVM"): 0.5, ("loso", "RandomForest"): 7,
        ("loso", "XGBoost"): 3, ("random", "LogisticRegression"): 0.05, ("random", "SVM"): 0.1,
        ("random", "RandomForest"): 1.5, ("random", "XGBoost"): 0.5}
CLASSIC = ["P0_position", "F1_hrv", "F2_eda_temp_acc", "F3_classic_all"]
EMBED = [r"E1_papagei-[0-9a-f]{8}", r"C_E1_papagei\+F3-[0-9a-f]{8}"]

STAGES = [  # (label, checkpoint folder, feature-set patterns, cost factor, result file, models)
    ("1 Binary, classic + position", "exp1_binary_w60_s30", CLASSIC, 1.0, "exp1_binary_w60_s30.json", None),
    ("2 Three-class, classic + position", "exp1_three_class_w60_s30", CLASSIC, 1.3,
     "exp1_three_class_w60_s30.json", None),
    ("3 Binary, PaPaGei", "exp1_binary_w60_s30", EMBED, 8.0, "exp1_binary_w60_s30_papagei_v2.json", None),
    ("4 Three-class, PaPaGei (LR, SVM)", "exp1_three_class_w60_s30", EMBED, 1.5,
     "exp1_three_class_w60_s30_papagei_v2.json", LR_SVM),
    ("5 Binary, no overlap", "exp1_binary_w60_s60", CLASSIC, 0.5, "exp1_binary_w60_s60.json", None),
]


def expected(sets, models=None):
    for scheme in SCHEMES:
        for fs in sets:
            for model, n_seeds in MODELS.items():
                if models and model not in models:
                    continue
                for seed in range(n_seeds):
                    yield scheme, fs, model, seed


def stage_status(results: Path, folder: str, sets, factor: float, result_file: str, models=None):
    files = {p.name for p in (results / "checkpoints" / folder).glob("*.csv.gz")}
    done_n = total_n = 0
    done_cost = total_cost = 0.0
    for scheme, fs, model, seed in expected(sets, models):
        cost = COST[(scheme, model)] * factor
        pat = re.compile(rf"^{scheme}__{fs}__{model}__seed{seed}\.csv\.gz$")
        hit = any(pat.match(f) for f in files)
        total_n += 1
        total_cost += cost
        if hit:
            done_n += 1
            done_cost += cost
    finished = (results / result_file).exists()
    if finished:
        done_n, done_cost = total_n, total_cost
    return done_n, total_n, done_cost, total_cost, finished


def bar(frac: float, width: int = 30) -> str:
    full = int(round(frac * width))
    return "#" * full + "-" * (width - full)


class DriveDisconnected(RuntimeError):
    """The Drive mount dropped (typically after a network change)."""


def report(drive_dir: str) -> bool:
    try:
        return _report(drive_dir)
    except OSError as err:   # e.g. [Errno 107] Transport endpoint is not connected
        raise DriveDisconnected(str(err)) from err


def _report(drive_dir: str) -> bool:
    results = Path(drive_dir) / "results"
    lines, all_done, rem, tot_c, done_c = [], True, 0.0, 0.0, 0.0
    for label, folder, sets, factor, rf, models in STAGES:
        d, t, dc, tc, fin = stage_status(results, folder, sets, factor, rf, models)
        all_done &= fin
        rem += tc - dc
        tot_c += tc
        done_c += dc
        state = "done" if fin else f"{d}/{t} runs"
        lines.append(f"{label:36s} [{bar(dc / tc)}] {100 * dc / tc:5.1f}%  {state}")
    frac = done_c / tot_c
    lines.append("")
    lines.append(f"{'OVERALL':36s} [{bar(frac)}] {100 * frac:5.1f}%  "
                 f"about {rem / 60:.1f} h of compute left (rough estimate)")
    log = Path(drive_dir) / "logs" / "run_all.log"
    if log.exists():
        text = [l for l in log.read_text(errors="ignore").splitlines() if l.strip()]
        if text:
            lines.append(f"last log line: {text[-1][:110]}")
        for stem, err in last_run_failures(text):
            lines.append(f"FAILED in the last run: {stem}  <-  {err[:120]}")
    print("\n".join(lines))
    return all_done


_START = re.compile(r"^=== \S+ \S+ START run_all$")
_CYCLE = re.compile(r"^=== \S+ \S+ (skip exp1_binary_w60_s30 \(done\)|run exp1_binary_w60_s30)$")  # logs before START
_FAILED = re.compile(r"^=== \S+ \S+ FAILED (.+)$")


def last_run_failures(lines):
    """(stage, error line) for every FAILED stage in the most recent start of run_all.sh."""
    start = max((i for i, l in enumerate(lines) if _START.match(l)), default=-1)
    if start < 0:
        start = max((i for i, l in enumerate(lines) if _CYCLE.match(l)), default=0)
    out = []
    for i in range(start, len(lines)):
        m = _FAILED.match(lines[i])
        if m:
            prev = [l for l in lines[start:i] if not l.startswith("=== ")]
            out.append((m.group(1), prev[-1].strip() if prev else "(no message)"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-dir", required=True)
    ap.add_argument("--watch", type=int, default=0, help="refresh every N seconds")
    args = ap.parse_args()
    if not args.watch:
        report(args.drive_dir)
        return
    try:
        from IPython.display import clear_output
    except ImportError:
        clear_output = None
    while True:
        if clear_output:
            clear_output(wait=True)
        print(time.strftime("%H:%M:%S"), "(stop this cell any time; the run keeps going)\n")
        if report(args.drive_dir):
            print("\nALL DONE")
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
