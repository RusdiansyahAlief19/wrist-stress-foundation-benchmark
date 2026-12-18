"""Phase labels of the Wearable Device Dataset reader (PROTOCOL.md, Deviation 3) on fake files."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import physionet_wearable as pw  # noqa: E402
from windows import build_window_table  # noqa: E402

START = pd.Timestamp("2013-02-20 17:55:19")


def _write_subject(folder: Path, duration_s: int, presses_s, start=START):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name, fs in pw.WRIST_HZ.items():
        n = duration_s * fs
        cols = 3 if name == "ACC" else 1
        head = ",".join([str(start)] * cols) + "\n" + ",".join([f"{float(fs)}"] * cols) + "\n"
        body = "\n".join(",".join(f"{v:.3f}" for v in row) for row in rng.normal(size=(n, cols)))
        (folder / f"{name}.csv").write_text(head + body + "\n")
    (folder / "tags.csv").write_text("".join(f"{start + pd.Timedelta(seconds=s)}\n" for s in presses_s))


def test_phase_segments_v1_and_v2():
    v1 = np.array([100, 400, 450, 570, 900, 1080, 1400, 1430, 1440, 1470, 1480, 1510, 1520.])
    segs = pw.phase_segments(v1, "v1")
    assert segs[0] == (100, 400, pw.BASELINE)
    assert (450, 570, pw.STRESS) in segs and (570, 900, pw.REST) in segs and (900, 1080, pw.STRESS) in segs
    v2 = np.array([1000, 1100, 1400, 2200, 2240, 2260, 2300, 3100, 3140.])
    segs = pw.phase_segments(v2, "v2")
    assert segs[0] == (820, 1000, pw.BASELINE)          # last 180 s before press 1
    assert (1100, 1400, pw.STRESS) in segs and (1400, 2200, pw.REST) in segs and (2300, 3100, pw.REST) in segs


def test_reader_windows_and_exclusions(tmp_path):
    stress = tmp_path / "Wearable_Dataset" / "STRESS"
    _write_subject(stress / "S01", 1600, [100, 400, 450, 570, 900, 1080, 1400, 1430, 1440, 1470,
                                         1480, 1510, 1520])
    _write_subject(stress / "f01", 3200, [1000, 1100, 1400, 2200, 2240, 2260, 2300, 3100, 3140])
    _write_subject(stress / "f07", 3200, [1000, 1100, 1400, 2200, 2240, 2260, 2300, 3100, 3140])
    assert pw.subjects(tmp_path) == ["S01", "f01"]        # f07 excluded
    recs = pw.load_all(tmp_path)
    w = build_window_table(recs, "physionet_binary", 60, 30)
    for _, r in w.iterrows():                              # every window inside one labelled segment
        rec = recs[0] if r.subject == "S01" else recs[1]
        lab = rec.label[int(r.t_start * 4):int(r.t_end * 4)]
        assert len(set(lab)) == 1 and lab[0] == r.condition
    s01 = w[w.subject == "S01"]
    # baseline 100-400 s: windows start 100, 130, ..., 340 -> 9
    assert (s01.condition == pw.BASELINE).sum() == 9
    # stress: Stroop 450-570 (3 windows) + TMCT 900-1080 (5); 30 s tasks give none
    assert (s01.y == 1).sum() == 8
    f01 = w[w.subject == "f01"]
    assert (f01.condition == pw.BASELINE).sum() == 5     # 820-1000 s
    assert set(w["order"]) == {"physionet_v1", "physionet_v2"}
