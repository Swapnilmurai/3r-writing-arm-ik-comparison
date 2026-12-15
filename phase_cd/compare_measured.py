"""Sim-vs-measured statistics from a filled sim_vs_measured_<method>.csv.

Usage:  python -m phase_cd.compare_measured results/phase_cd/hardware_experiment/sim_vs_measured_Analytic.csv [--out summary.json]

Only rows with BOTH MEASURED_x_mm and MEASURED_y_mm are used.  The simulated columns are COMPUTATIONAL / SIMULATED predictions;
the MEASURED columns are whatever the experimenter entered.  With no measured rows the script reports that and exits with status 2.
No value is ever imputed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def stats(v: np.ndarray) -> dict:
    v = np.asarray(v, float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "rms_mm": float(np.sqrt(np.mean(v ** 2))), "mean_mm": float(np.mean(v)), "max_mm": float(np.max(v))}


def compare(df: pd.DataFrame) -> dict:
    m = df.dropna(subset=["MEASURED_x_mm", "MEASURED_y_mm"]).copy()
    out = {"n_rows": int(len(df)), "n_measured": int(len(m))}
    if m.empty:
        return out
    mx, my = m["MEASURED_x_mm"].to_numpy(float), m["MEASURED_y_mm"].to_numpy(float)

    def dist(prefix: str) -> np.ndarray:
        return np.hypot(mx - m[f"{prefix}_x_mm"].to_numpy(float), my - m[f"{prefix}_y_mm"].to_numpy(float))

    out["measured_minus_desired"] = stats(dist("desired"))
    out["measured_minus_mujoco"] = stats(dist("mujoco"))
    out["measured_minus_stepmodel"] = stats(dist("stepmodel"))
    out["simulated_mujoco_minus_desired_same_points"] = stats(np.hypot(m["mujoco_x_mm"] - m["desired_x_mm"], m["mujoco_y_mm"] - m["desired_y_mm"]).to_numpy(float))
    out["simulated_stepmodel_minus_desired_same_points"] = stats(np.hypot(m["stepmodel_x_mm"] - m["desired_x_mm"], m["stepmodel_y_mm"] - m["desired_y_mm"]).to_numpy(float))
    for t, g in m.groupby("point_type"):
        gx, gy = g["MEASURED_x_mm"].to_numpy(float), g["MEASURED_y_mm"].to_numpy(float)
        out[f"measured_minus_desired[{t}]"] = stats(np.hypot(gx - g["desired_x_mm"].to_numpy(float), gy - g["desired_y_mm"].to_numpy(float)))
    out["note"] = ("measured rows only; simulated columns are predictions. Agreement or disagreement is evidence about the MODEL; "
                   "it is not hardware validation of any IK method unless the experiment itself is designed and repeated for that purpose.")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.csv)
    res = compare(df)
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        a.out.write_text(txt)
    return 0 if res["n_measured"] > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
