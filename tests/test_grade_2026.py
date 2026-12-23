"""Dry run of grade_2026.py on invented outcomes, so that it is known to work before the official figures exist. The
grade is written to a temporary folder: the locked forecast folder is never touched."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "results" / "forecast_2026"


def run(actual: pd.Series, tmp: Path) -> tuple[int, dict[str, object], str]:
    fdir = tmp / "forecast"
    shutil.rmtree(fdir, ignore_errors=True)
    shutil.copytree(LOCKED, fdir)
    actual.rename("pending_2026").rename_axis("state").to_csv(tmp / "actual.csv")
    p = subprocess.run([sys.executable, str(ROOT / "grade_2026.py"), "--actual", str(tmp / "actual.csv"),
                        "--forecast-dir", str(fdir)], capture_output=True, text=True)
    out = fdir / "grade_2026.json"
    return p.returncode, json.loads(out.read_text()) if p.returncode == 0 else {}, p.stderr


def test_dry_run() -> None:
    fc = pd.read_csv(LOCKED / "forecast_states_2026.csv", index_col="state")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _, g, err = run(fc["q50"], tmp)                       # the forecast exactly right
        assert not err and g["primary_case_weighted_mae_model"] < 1e-9 and g["national_inside_range"]
        assert g["state_interval_coverage_q10_q90"] == 1 and g["beats_no_change"]
        _, g, _ = run(fc["pending_2025"], tmp)                # nothing changed: the simple forecast wins
        assert g["case_weighted_mae_no_change"] == 0 and not g["beats_no_change"]
        _, g, _ = run((fc["pending_2025"] * 2).astype(int), tmp)      # far outside the range: must be reported as a miss
        assert not g["national_inside_range"] and g["national_error_pct"] < -0.3
        code, _, err = run(fc["q50"].iloc[1:], tmp)           # a state left out: refuse, do not grade
        assert code != 0 and "missing states" in err


def test_bad_figures_are_refused() -> None:
    fc = pd.read_csv(LOCKED / "forecast_states_2026.csv", index_col="state")
    with tempfile.TemporaryDirectory() as t:
        blank = fc["q50"].astype(float).copy()
        blank.iloc[0] = float("nan")                          # a blank cell in the transcribed table
        assert run(blank, Path(t))[0] != 0
        assert run(pd.concat([fc["q50"], fc["q50"].iloc[:1]]), Path(t))[0] != 0       # the same state twice


if __name__ == "__main__":
    test_dry_run()
    test_bad_figures_are_refused()
    print("grader dry run passed")
