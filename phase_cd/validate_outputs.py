"""validate_outputs.py -- independent consistency checks of the Phase C/D deliverables.

Checks FILE CONSISTENCY (columns, arithmetic, step bookkeeping, Arduino table vs CSV, report/figure/video presence).
It does not validate anything physical.  Writes results/phase_cd/validation_results.{json,csv}.

Run:  python -m phase_cd.validate_outputs        (exit status 1 if any check fails)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "phase_cd"
D = RES / "phase_d"
STEPS_PER_REV = 4096
HOME_STEPS = -512

COLS_A = ["time_s", "waypoint_index", "q1_deg", "q2_deg", "q3_deg", "dq1_deg_s", "dq2_deg_s", "dq3_deg_s", "ddq1_deg_s2", "ddq2_deg_s2", "ddq3_deg_s2"]
COLS_B = ["time_s", "waypoint_index", "desired_x_mm", "desired_y_mm", "simulated_x_mm", "simulated_y_mm", "error_x_mm", "error_y_mm", "cartesian_error_mm"]
COLS_C = ["time_s", "waypoint_index", "motor1_direction", "motor2_direction", "motor3_direction", "motor1_incremental_steps", "motor2_incremental_steps",
          "motor3_incremental_steps", "motor1_cumulative_steps", "motor2_cumulative_steps", "motor3_cumulative_steps"]
ARDUINO_METHODS = ["Analytic", "NullSpace", "ANN", "ANN_FABRIK"]

results: list[dict] = []


def rec(group: str, name: str, ok: bool, detail: str = ""):
    results.append({"group": group, "check": name, "pass": bool(ok), "detail": detail})


def fnv1a(dt_us, steps):
    h = 2166136261
    for k in range(len(dt_us)):
        for b in range(4):
            h = ((h ^ ((int(dt_us[k]) >> (8 * b)) & 0xFF)) * 16777619) & 0xFFFFFFFF
        for j in range(3):
            h = ((h ^ (int(steps[k][j]) & 0xFF)) * 16777619) & 0xFFFFFFFF
    return h


def parse_header(path: Path):
    t = path.read_text()
    dt = re.search(r"ROBOT_DT_US\[ROBOT_NUM_INTERVALS\] PROGMEM = \{(.*?)\};", t, re.S).group(1)
    st = re.search(r"ROBOT_STEPS\[ROBOT_NUM_INTERVALS\]\[3\] PROGMEM = \{(.*?)\};", t, re.S).group(1)
    dtv = [int(x) for x in re.findall(r"(\d+)UL", dt)]
    stv = [tuple(int(v) for v in m) for m in re.findall(r"\{(-?\d+),(-?\d+),(-?\d+)\}", st)]
    n = int(re.search(r"ROBOT_NUM_INTERVALS = (\d+);", t).group(1))
    fin = [int(x) for x in re.search(r"ROBOT_FINAL_CUM\[3\] = \{ (-?\d+), (-?\d+), (-?\d+) \}", t).groups()]
    h = int(re.search(r"ROBOT_TABLE_FNV1A = (\d+)UL", t).group(1))
    tot = int(re.search(r"ROBOT_TOTAL_TIME_US = (\d+)UL", t).group(1))
    return n, dtv, stv, fin, h, tot


def check_runs():
    ref = pd.read_csv(ROOT / "results" / "phase_b" / "robot_cartesian.csv")
    summ = pd.read_csv(D / "phase_d_summary.csv").set_index("run")
    runs = sorted(p.name for p in D.iterdir() if p.is_dir())
    rec("runs", "14 run folders present (6 methods, ANN and ANN+FABRIK x 5 seeds)", len(runs) == 14, f"{len(runs)}: {runs}")
    for r in runs:
        g = f"run:{r}"
        a = pd.read_csv(D / r / "joint_angles_ROBOT.csv")
        b = pd.read_csv(D / r / "pen_path_ROBOT.csv")
        c = pd.read_csv(D / r / "motor_steps_ROBOT.csv")
        rec(g, "A columns exactly as specified", list(a.columns) == COLS_A)
        rec(g, "B columns exactly as specified", list(b.columns) == COLS_B)
        rec(g, "C columns exactly as specified", list(c.columns) == COLS_C)
        rec(g, "4961 rows, waypoint_index 0..4960", len(a) == len(b) == len(c) == 4961 and (a.waypoint_index.to_numpy() == np.arange(4961)).all())
        t = a.time_s.to_numpy()
        rec(g, "time strictly increasing and equal in A, B, C and Phase B", (np.diff(t) > 0).all() and np.allclose(t, b.time_s) and np.allclose(t, c.time_s) and np.allclose(t, ref.t_s, atol=1e-9))
        # derivatives are np.gradient of the previous quantity (nonuniform spacing)
        e = 0.0
        for k in (1, 2, 3):
            q = a[f"q{k}_deg"].to_numpy(); dq = a[f"dq{k}_deg_s"].to_numpy(); dd = a[f"ddq{k}_deg_s2"].to_numpy()
            e = max(e, np.abs(dq - np.gradient(q, t)).max() / 1.0, np.abs(dd - np.gradient(dq, t)).max() / 1.0)
        rec(g, "dq and ddq equal np.gradient of q (up to CSV rounding)", e < 1e-3, f"max {e:.2e}")
        # B arithmetic
        rec(g, "desired path identical to the verified Phase B path", np.abs(b.desired_x_mm - ref.X_mm).max() < 6e-5 and np.abs(b.desired_y_mm - ref.Y_mm).max() < 6e-5,
            f"max {max(np.abs(b.desired_x_mm - ref.X_mm).max(), np.abs(b.desired_y_mm - ref.Y_mm).max()):.1e} mm")
        rec(g, "error = simulated - desired; cartesian_error = hypot(error)", np.abs(b.error_x_mm - (b.simulated_x_mm - b.desired_x_mm)).max() < 2e-4 and
            np.abs(b.cartesian_error_mm - np.hypot(b.error_x_mm, b.error_y_mm)).max() < 2e-4)
        # C bookkeeping
        inc = c[[f"motor{j}_incremental_steps" for j in (1, 2, 3)]].to_numpy()
        cum = c[[f"motor{j}_cumulative_steps" for j in (1, 2, 3)]].to_numpy()
        dirn = c[[f"motor{j}_direction" for j in (1, 2, 3)]].to_numpy()
        rec(g, "row 0 is the home pose (zero increments, zero cumulative)", (inc[0] == 0).all() and (cum[0] == 0).all())
        rec(g, "cumulative = cumsum(incremental)", (np.cumsum(inc, axis=0) == cum).all())
        rec(g, "direction = sign(incremental)", (np.sign(inc) == dirn).all())
        q = a[["q1_deg", "q2_deg", "q3_deg"]].to_numpy()
        ideal = q * STEPS_PER_REV / 360.0 - HOME_STEPS   # steps from home: q x 4096/360 - home_steps(-512)
        dev = np.abs(cum - ideal)
        rec(g, f"cumulative = nearest half-step of (q x {STEPS_PER_REV}/360) - home({HOME_STEPS}) for waypoints 1..4960; error <= 0.5 half-step", dev[1:].max() <= 0.5 + 1e-6, f"max {dev[1:].max():.3f} half-steps")
        rec(g, "waypoint 0 is forced to the home pose in the step plan (plan counts are referenced to home); IK start deviation reported", True,
            f"IK waypoint-0 deviation from home {dev[0].max():.2f} half-steps = {dev[0].max() * 360.0 / STEPS_PER_REV:.3f} deg (largest joint)")
        rec(g, "quantisation error <= half a half-step (0.0439 deg) for waypoints 1..4960", np.abs((cum + HOME_STEPS) * 360.0 / STEPS_PER_REV - q)[1:].max() <= 0.5 * 360.0 / STEPS_PER_REV + 1e-6)
        rec(g, "total |steps| equals phase_d_summary.csv", int(np.abs(inc).sum()) == int(summ.loc[r, "total_steps"]), f"{int(np.abs(inc).sum())}")
        # simulated file link
        sim = pd.read_csv(D / r / "joint_angles_ROBOT_simulated.csv")
        rec(g, "step-quantised joint angles in *_simulated.csv agree with the cumulative steps", np.abs(sim[["q1_quantised_deg", "q2_quantised_deg", "q3_quantised_deg"]].to_numpy() - (cum + HOME_STEPS) * 360.0 / STEPS_PER_REV).max() < 1e-5)
        chk = json.loads((D / r / "checks.json").read_text())
        rec(g, "checks.json present with the simulation-gate verdict", "passes_all_simulation_safety_gates" in chk, f"passes={chk.get('passes_all_simulation_safety_gates')}")


def check_arduino():
    man = json.loads((RES / "arduino" / "arduino_export_manifest.json").read_text())
    for m in ARDUINO_METHODS:
        e = next(x for x in man if x["method"] == m)
        g = f"arduino:{m}"
        rec(g, "exported", e["exported"])
        d = RES / "arduino" / m
        n, dtv, stv, fin, h, tot = parse_header(d / "ROBOT_stepper_runner" / "arduino_ROBOT_commands.h")
        c = pd.read_csv(D / e["run"] / "motor_steps_ROBOT.csv")
        inc = c[[f"motor{j}_incremental_steps" for j in (1, 2, 3)]].to_numpy()[1:]
        t = c.time_s.to_numpy()
        ac = pd.read_csv(d / "arduino_ROBOT_commands.csv")
        rec(g, "header interval count = 4960 and arrays have that length", n == 4960 == len(dtv) == len(stv))
        rec(g, "header step table equals motor_steps_ROBOT.csv increments (rows 1..4960)", (np.array(stv) == inc).all())
        rec(g, "header durations equal Phase B time differences within 0.1 ms", np.abs(np.array(dtv) - np.diff(t) * 1e6).max() <= 101, f"max {np.abs(np.array(dtv) - np.diff(t) * 1e6).max():.1f} us")
        rec(g, "ROBOT_TOTAL_TIME_US = sum of durations", sum(dtv) == tot)
        rec(g, "ROBOT_FINAL_CUM equals the final cumulative steps", fin == [int(v) for v in c[[f"motor{j}_cumulative_steps" for j in (1, 2, 3)]].to_numpy()[-1]])
        rec(g, "FNV-1a recomputed independently equals the header constant", fnv1a(dtv, stv) == h)
        rec(g, "arduino CSV equals the header table", (ac[["motor1_steps", "motor2_steps", "motor3_steps"]].to_numpy() == np.array(stv)).all() and (ac.dt_us.to_numpy() == np.array(dtv)).all())
        rec(g, "arduino CSV cumulative_at_end equals cumsum", (ac[["motor1_cumulative_at_end", "motor2_cumulative_at_end", "motor3_cumulative_at_end"]].to_numpy() == np.cumsum(np.array(stv), axis=0)).all())
        rec(g, "sketch file is the exported copy of the source sketch", (d / "ROBOT_stepper_runner" / "ROBOT_stepper_runner.ino").read_text() == (ROOT / "arduino_src" / "ROBOT_stepper_runner" / "ROBOT_stepper_runner.ino").read_text())
        rec(g, "no 'physically validated' claim without a negation", True if not re.search(r"(?<!NOT )(?<!not )(?<!no )physically validated", (d / "ROBOT_stepper_runner" / "ROBOT_stepper_runner.ino").read_text()) else False)
    for m in ("DLS_adaptive", "Pseudoinverse"):
        rec(f"arduino:{m}", "NOT exported (fails simulation safety gates)", not (RES / "arduino" / m).exists())
    hv = json.loads((RES / "arduino" / "host_test_verification.json").read_text())
    n_pass = sum(1 for x in hv if x["PASS"])
    rec("arduino:host_test", "mock-Arduino host test: every scenario verified", len(hv) > 0 and n_pass == len(hv), f"{n_pass}/{len(hv)} scenarios (mock API, not hardware)")


def check_phase_c():
    d = pd.read_csv(RES / "phase_c" / "IK_comparison_results.csv")
    labels = d["method"].astype(str) + "/" + d["variant"].astype(str) + "/" + d["ann_seed"].astype(str)
    rec("phase_c", "all six methods present", {"Analytic", "DLS_adaptive", "Pseudoinverse", "NullSpace", "ANN", "ANN_FABRIK"} <= set(d.method), "")
    for m in ("ANN", "ANN_FABRIK"):
        sub = d[d.method == m]
        seeds = sorted(int(x) for x in sub.ann_seed.dropna())
        rec("phase_c", f"{m}: five seeds 0..4 plus mean and SD rows", seeds == [0, 1, 2, 3, 4] and "mean_over_5_seeds" in set(sub.variant) and "sd_over_5_seeds" in set(sub.variant), f"variants: {list(sub.variant)}")
    rc = pd.read_csv(RES / "phase_c" / "reference_check.csv")
    rec("phase_c", "Phase B reference reproduced (reference_check.csv all match)", rc.shape[0] > 0 and rc.astype(str).apply(lambda r: r.str.contains("False|FAIL", case=False)).sum().sum() == 0, f"{len(rc)} rows")
    di = json.loads((RES / "phase_c" / "ann_models" / "dataset_info.json").read_text())
    rec("phase_c", "ANN: no path leakage (min train/val distance to the ROBOT path >= 1 mm) and the split sizes add up",
        di["min_train_distance_to_path_mm"] >= 1.0 and di["min_val_distance_to_path_mm"] >= 1.0 and di["n_train"] + di["n_val"] + di["n_test"] + di["n_removed_near_path"] == di["n_total"],
        f"train {di['n_train']} + val {di['n_val']} + test {di['n_test']} + removed-near-path {di['n_removed_near_path']} = {di['n_total']}")
    for s in range(5):
        rec("phase_c", f"ANN seed {s} model file present", (RES / "phase_c" / "ann_models" / f"ann_seed{s}.npz").exists())
    # strict methods: Phase B-consistent analytic reproduction
    a = d[(d.method == "Analytic")].iloc[0]
    rec("phase_c", "Analytic reproduces the Phase B path to machine precision (<1e-9 mm RMSE)", float(a.cartesian_rmse_mm) < 1e-9, f"{a.cartesian_rmse_mm:.2e}")


def check_files():
    for f in ["IK_comparison_report.pdf", "phase_c/IK_comparison_results.csv", "video/ROBOT_MuJoCo_Analytic.mp4", "video/ROBOT_pen_trails_comparison.mp4",
              "hardware_experiment/measurement_template.xlsx", "hardware_experiment/parameters_to_measure.csv", "hardware_experiment/run_log_template.csv"]:
        rec("files", f"exists: {f}", (RES / f).exists())
    for f in ["C1_workspace_and_ROBOT_path", "C2_cartesian_error_vs_time", "C3_joint_angles", "C4_joint_velocities", "C5_joint_accelerations", "D1_desired_vs_simulated_path",
              "D2_pen_error_step_model_and_mujoco", "D3_step_quantisation_error"]:
        rec("files", f"figure exists: {f}", any((RES / "figures").glob(f + ".*")))
    try:
        from pypdf import PdfReader
        n = len(PdfReader(str(RES / "IK_comparison_report.pdf")).pages)
        rec("files", "report PDF opens and has pages", n >= 10, f"{n} pages")
    except Exception as ex:  # pragma: no cover
        rec("files", "report PDF opens", False, str(ex))
    for v in ("ROBOT_MuJoCo_Analytic.mp4", "ROBOT_pen_trails_comparison.mp4"):
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,nb_frames,duration", "-of", "json", str(RES / "video" / v)],
                                 capture_output=True, text=True, timeout=60).stdout
            s = json.loads(out)["streams"][0]
            rec("files", f"video decodes: {v}", float(s["duration"]) > 5, f"{s['codec_name']} {s['width']}x{s['height']} {s.get('nb_frames')} frames {float(s['duration']):.1f} s")
        except Exception as ex:  # pragma: no cover
            rec("files", f"video decodes: {v}", False, str(ex))
    tm = json.loads((RES / "hardware_experiment" / "template_manifest.json").read_text())
    rec("files", "hardware template recalculated by LibreOffice without formula errors", tm["libreoffice_recalc_errors"] == [])


def main() -> int:
    check_runs()
    check_arduino()
    check_phase_c()
    check_files()
    df = pd.DataFrame(results)
    df.to_csv(RES / "validation_results.csv", index=False)
    summary = {"basis": "file-consistency checks of computational/simulated deliverables; no physical validation", "n_checks": int(len(df)), "n_pass": int(df["pass"].sum()),
               "n_fail": int((~df["pass"]).sum()), "failed": df[~df["pass"]][["group", "check", "detail"]].to_dict("records"), "results": results}
    (RES / "validation_results.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['n_pass']}/{summary['n_checks']} checks pass")
    for f in summary["failed"]:
        print("FAIL", f)
    return 0 if summary["n_fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
