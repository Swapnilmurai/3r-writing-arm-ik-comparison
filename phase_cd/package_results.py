"""package_results.py -- assemble 3R_ROBOT_PhaseC_PhaseD_Results.zip from the Phase C/D outputs.

Layout of the package (deliverables at the top level, a re-runnable copy of the project under project/):
  README.md  IK_comparison_results.csv  IK_comparison_report.pdf
  trajectories/<run>/{joint_angles_ROBOT.csv, pen_path_ROBOT.csv, motor_steps_ROBOT.csv, ...}     one folder per IK method / ANN seed
  mujoco_logs/<run>/...   arduino/<method>/...   plots/   video/   hardware_experiment/
  phase_c_details/  phase_d_details/  ann_models/  reference_phase_b/  config/  metadata/  logs/
  project/   re-runnable copy (code, config, CAD meshes, Phase B reference data); results regenerate into project/results/

Run:  python -m phase_cd.package_results            (after validate_outputs)
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "phase_cd"
NAME = "3R_ROBOT_PhaseC_PhaseD_Results"
DIST = ROOT / "dist"
STAGE = DIST / NAME
ZIP = DIST / f"{NAME}.zip"
IGNORE = shutil.ignore_patterns("__pycache__", "*.bak", "*.pyc", "build", ".pytest_cache")


def cp(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=IGNORE, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def run_out(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    except Exception:
        return "not available"


def versions():
    import importlib.metadata as md
    pk = {}
    for n in ["numpy", "scipy", "matplotlib", "mujoco", "pandas", "PyYAML", "reportlab", "openpyxl", "pypdf", "shapely", "mpmath"]:
        try:
            pk[n] = md.version(n)
        except Exception:
            pk[n] = "not installed"
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": pk,
            "ffmpeg": run_out(["ffmpeg", "-version"]), "libreoffice": run_out(["soffice", "--version"]), "g++ (host tests only)": run_out(["g++", "--version"]),
            "AVR toolchain / Arduino IDE": "NOT AVAILABLE in the study environment: the sketch was not compiled for the Mega 2560",
            "date_of_packaging": str(date.today())}


def basis_of(rel: str) -> str:
    r = rel.replace("\\", "/")
    if r.startswith(("project/", "config/")) or r.endswith((".py", ".yaml", ".ino", ".cpp", ".h", ".sh")) and "arduino/" not in r:
        return "SOURCE / CONFIGURATION"
    if r.startswith("hardware_experiment/"):
        return "TEMPLATE (grey columns SIMULATED, measured columns EMPTY)"
    if r.startswith("arduino/"):
        return "GENERATED FROM SIMULATED PLAN; not hardware-validated" if "host_test" not in r else "MOCK-ARDUINO HOST TEST (not hardware)"
    if r.startswith(("mujoco_logs/", "video/")) or "mujoco" in r.lower():
        return "SIMULATED (MuJoCo, assumed surrogate servo)"
    if r.startswith(("trajectories/", "phase_d_details/")):
        return "SIMULATED (step model + MuJoCo)" if any(k in r for k in ("pen_path", "motor_steps", "simulated", "checks", "phase_d")) else "COMPUTATIONAL (IK joint trajectory)"
    if r.startswith(("phase_c_details/", "ann_models/")) or r.startswith("IK_comparison"):
        return "COMPUTATIONAL"
    if r.startswith("plots/"):
        return "COMPUTATIONAL or SIMULATED (basis note printed on each figure)"
    if r.startswith("reference_phase_b/"):
        return "COMPUTATIONAL (Phase B verified reference, unchanged)"
    return "DOCUMENTATION / METADATA"


def build_readme(d: pd.DataFrame, ph: pd.DataFrame, man: list, cand: dict, val: dict) -> str:
    def row(m, v=None):
        s = d[(d.method == m) & ((d.variant.isna()) if v is None else (d.variant == v))].iloc[0]
        return s
    A, DLS, PI, NS = row("Analytic"), row("DLS_adaptive"), row("Pseudoinverse"), row("NullSpace")
    AM, AS = row("ANN", "mean_over_5_seeds"), row("ANN", "sd_over_5_seeds")
    FM, FS = row("ANN_FABRIK", "mean_over_5_seeds"), row("ANN_FABRIK", "sd_over_5_seeds")
    p = ph.set_index("run")

    def pd_(run, c):
        return p.loc[run, c]
    mf = {x["method"]: x for x in man}
    txt = f"""# 3R ROBOT drawing arm - Phase C (six-method IK comparison) and Phase D (stepper layer + MuJoCo)

Package built {date.today()}.  **Every number in this package is COMPUTATIONAL or SIMULATED.  No physical experiment has been performed and nothing here is hardware validation.**
Each file is labelled in `metadata/file_manifest.csv` as COMPUTATIONAL (IK maths, nominal kinematics), SIMULATED (step-command model, MuJoCo with an *assumed* surrogate servo),
MOCK-ARDUINO TEST (host PC, not hardware), TEMPLATE (empty measurement sheets), or SOURCE.

Task: planar 3R stepper arm (Arduino Mega 2560, 3 x 28BYJ-48 + ULN2003, open loop, no pen lift) writes the word ROBOT on the verified Phase B path (4961 waypoints, 81.7 s).
L1 = 120 mm, L2 = 100 mm, pen-tip offset 57.5 mm (provisional).  Joint angles are relative, clockwise-positive, (0,0,0) = arm straight along +Y, home (-45,-45,-45) deg.
Operating limits q1 +-90, q2 +-125, q3 +-90 deg (planning margin 5 deg).  The pen stays in quadrants I-II with Y >= 20 mm.  No method is declared the winner.

## 1. What is where

| Path | Content |
|---|---|
| `IK_comparison_report.pdf` | 15-page report: fixed conditions, how each method resolves the missing orientation, the full table (ANN and ANN+FABRIK as mean +- SD over 5 seeds), Phase D, sensitivity, limitations, candidates, parameters to measure |
| `IK_comparison_results.csv` | Phase C metrics, one row per method, per ANN seed, plus mean / SD rows (`metric_basis` column says what is mathematical and what is simulated) |
| `trajectories/<run>/` | **A** `joint_angles_ROBOT.csv`, **B** `pen_path_ROBOT.csv`, **C** `motor_steps_ROBOT.csv` for each of the 14 runs (Analytic, DLS_adaptive, Pseudoinverse, NullSpace, ANN_seed0-4, ANN_FABRIK_seed0-4), plus the step-quantised joints, the step-model pen path and `checks.json` (simulation safety gates). No run is promoted to a top-level copy, on purpose. |
| `mujoco_logs/<run>/` | MuJoCo logs: 100 Hz CSV for every run; 1 kHz NPZ for the four hardware-candidate runs (Analytic, NullSpace, ANN_seed4, ANN_FABRIK_seed4) |
| `arduino/<method>/` | **E** `arduino_ROBOT_commands.csv`, and `ROBOT_stepper_runner/` = sketch + `arduino_ROBOT_commands.h`. Only Analytic, NullSpace, ANN (seed 4, the median seed) and ANN_FABRIK (seed 4) are exported: the other runs fail a simulation safety gate. `arduino/host_test/` = mock-Arduino test logs. |
| `plots/` | 16 figures C1-C9, D1-D7 (workspace + path, error, joints, velocities, accelerations, sigma2, desired-vs-simulated, step quantisation, ...). A basis note is printed on each figure. |
| `video/` | `ROBOT_MuJoCo_Analytic.mp4` (MuJoCo replay, 4x speed), `ROBOT_pen_trails_comparison.mp4` (pen trails of four methods). Qualitative only. |
| `hardware_experiment/` | Measurement template (xlsx + CSV): parameters to measure, run log, one sim-vs-measured sheet per candidate method, `compare_measured.py` usage. Measured columns are EMPTY. |
| `ann_models/` | Saved ANN weights (`ann_seed0-4.npz`), training histories and logs, `dataset_info.json` (split sizes, seeds, exclusion radius) |
| `phase_c_details/`, `phase_d_details/` | Supplementary tables, per-method joint solutions, stress test, Phase D summary and sensitivity tables |
| `reference_phase_b/` | The verified Phase B path and placement (unchanged inputs) |
| `config/` | `robot_config.yaml` (single source of truth; assumed / measured status tags on every value), `arm3r.xml` |
| `metadata/` | `software_versions.json`, `seeds_and_simulation_parameters.json`, `validation_results.{{json,csv}}`, `file_manifest.csv` (sha256) |
| `project/` | Re-runnable copy of the code (Python, Arduino sketch, host-test driver, CAD meshes, Phase B reference data) |

## 2. Results at a glance (computational / simulated; copied from the CSVs, not a ranking)

Phase C (mathematical, nominal kinematics):

| Method | Cartesian RMSE [mm] | Outside operating limits [waypoints] | Completion | Notes |
|---|---|---|---|---|
| Analytic (pose-based, Phase B phi3 plan) | {A.cartesian_rmse_mm:.2e} | {int(A.joint_limit_violations)} | {A.trajectory_completion_pct:.1f} % | min sigma2 {A.min_sigma2_mm_per_rad:.1f} mm/rad |
| DLS, adaptive damping | {DLS.cartesian_rmse_mm:.2e} | {int(DLS.joint_limit_violations)} | {DLS.trajectory_completion_pct:.1f} % | identical to the pseudoinverse here: the damping never engages because sigma2 stays above its threshold |
| Jacobian pseudoinverse | {PI.cartesian_rmse_mm:.2e} | {int(PI.joint_limit_violations)} | {PI.trajectory_completion_pct:.1f} % | position-only task: drifts to q3 outside the limits |
| Null-space | {NS.cartesian_rmse_mm:.2e} | {int(NS.joint_limit_violations)} | {NS.trajectory_completion_pct:.1f} % | min distance to an operating limit {NS.min_joint_limit_margin_deg:.2f} deg (planning margin 5 deg respected); phi3 deviates up to {NS.max_phi3_deviation_from_phaseB_deg:.1f} deg from the Phase B plan |
| ANN (5 seeds, mean +- SD) | {AM.cartesian_rmse_mm:.2f} +- {AS.cartesian_rmse_mm:.2f} | {AM.joint_limit_violations:.0f} | {AM.trajectory_completion_pct:.1f} % | completion 0 % is by the strict 1e-3 mm definition (the regressor never reaches it); {AM.within_practical_tolerance_pct:.1f} % of waypoints are within the assumed 0.5 mm practical tolerance; max error {AM.cartesian_max_error_mm:.2f} +- {AS.cartesian_max_error_mm:.2f} mm; 10 803 parameters |
| ANN + FABRIK (5 seeds, mean +- SD) | {FM.cartesian_rmse_mm:.1e} +- {FS.cartesian_rmse_mm:.1e} | {FM.joint_limit_violations:.0f} | {FM.trajectory_completion_pct:.1f} % | {FM.iterations_mean:.2f} FABRIK sweeps per waypoint on average |

Phase D (SIMULATED: step-command model + MuJoCo, assumed surrogate servo, backlash 0):

| Run | Total half-steps | Step-model pen RMS [mm] | MuJoCo pen RMS / max at waypoints [mm] | Simulation gates | Exported to Arduino |
|---|---|---|---|---|---|
"""
    for run in ["Analytic", "DLS_adaptive", "Pseudoinverse", "NullSpace", "ANN_seed4", "ANN_FABRIK_seed4"]:
        ok = bool(p.loc[run, "passes_all_simulation_safety_gates"]) if "passes_all_simulation_safety_gates" in p.columns else None
        txt += f"| {run} | {int(pd_(run, 'total_steps'))} | {pd_(run, 'step_model_rms_error_mm'):.3f} | {pd_(run, 'mujoco_waypoint_rms_error_mm'):.3f} / {pd_(run, 'mujoco_waypoint_max_error_mm'):.3f} | {'PASS' if ok else 'FAIL'} | {'yes' if run in cand.values() else 'no'} |\n"
    txt += f"""
Other ANN seeds: seeds 1 and 3 exceed the *assumed* step-acceleration limit and fail the gate; seeds 0, 2, 4 pass (see `phase_d_details/phase_d_summary.csv`).

## 3. Failed tests and unresolved issues (read before using the Arduino files)

1. DLS (adaptive) and Pseudoinverse leave the joint limits on {int(DLS.joint_limit_violations)} of 4961 waypoints (and the planning margin on {int(DLS.planning_margin_violations)}); in MuJoCo the pen error reaches {pd_('DLS_adaptive', 'mujoco_waypoint_max_error_mm'):.1f} mm. They are **not** exported to the Arduino. This is a result for *this* 2 x 3 position-only formulation with no limit handling, not a statement about those methods in general.
2. The plain ANN is a regressor: {AM.cartesian_rmse_mm:.2f} +- {AS.cartesian_rmse_mm:.2f} mm RMSE. Seeds 1 and 3 fail the assumed step-acceleration gate. Its waypoint-0 solution is up to 1.59 deg (seed 1) from the home pose; the step plan forces waypoint 0 to home, so the first 80 ms interval contains a catch-up burst of up to 18 half-steps (seed 4: 3 half-steps).
3. Class-A methods (Analytic, ANN, ANN+FABRIK) use the offline Phase B phi3 (pen-link angle) plan; Class-B methods (DLS, pseudoinverse, null-space) choose their own redundancy resolution online. The comparison is fair in task, geometry, limits and metrics, but the two classes are not the same optimisation problem (report, section 2).
4. `joint_angles_ROBOT.csv` dq/ddq columns are central differences (numpy.gradient); the metrics in `IK_comparison_results.csv` use the Phase B definition (segment velocity, interior-waypoint acceleration). They agree within a few percent for smooth trajectories but differ for the rippled ANN solutions.
5. **The Arduino sketch was never compiled for the AVR target** (no AVR toolchain in the study environment) and never run on the robot. It was compiled with g++ against a mock of the Arduino API and exercised in 4 scenarios x 4 methods (run, run backwards, E-stop at 30 s, corrupted counter): {val['host_pass']} of {val['host_total']} scenario checks pass. This tests the logic and timing bookkeeping, not the hardware.
6. 4096 half-steps per output revolution is the config value, recorded as measured on **one** motor only; the 10-turn check on all three joints with the links attached is still to do. Step-rate / acceleration limits (341.33 Hz, 1500 Hz/s), backlash (0 in the baseline), the MuJoCo surrogate servo (natural frequency 300 rad/s, damping ratio 1), the pen-tip offset (57.5 mm, provisional) and the zero offsets (0) are **assumptions or provisional values**, not measurements.
7. Illustrative backlash sensitivity (Analytic, max pen error at waypoints): 0 deg 0.24 mm, 0.25 deg 0.91 mm, 0.5 deg 1.63 mm, 1 deg 3.06 mm. These are illustrative sizes, not measurements or datasheet claims.
8. Compute times and memory are Python / NumPy numbers measured on the simulation PC; they do not predict Arduino performance.
9. Validation of the deliverables: `metadata/validation_results.csv` ({val['n_pass']} of {val['n_checks']} file-consistency checks pass). These check columns, arithmetic, step bookkeeping, Arduino tables against the CSVs and hash, not physics.

## 4. Candidate methods for the physical test (not a ranking, not hardware validation)

| Method (run exported) | Evidence (computational / simulated) | Limitations |
|---|---|---|
| Analytic (`Analytic`) | Machine-precision Cartesian error, 0 limit violations, simulation gates pass; MuJoCo waypoint RMS {pd_('Analytic', 'mujoco_waypoint_rms_error_mm'):.2f} mm | Depends on the offline Phase B phi3 plan; backlash and unmeasured parameters can dominate the physical error |
| Null-space (`NullSpace`) | 0 limit violations, gates pass, MuJoCo RMS {pd_('NullSpace', 'mujoco_waypoint_rms_error_mm'):.2f} mm; chooses its own redundancy online | Closest approach to an operating limit {NS.min_joint_limit_margin_deg:.2f} deg, i.e. only about {NS.min_joint_limit_margin_deg - 5:.1f} deg inside the 5 deg planning margin; slowest of the six (about 0.27 ms per waypoint in Python); gain fixed a priori, not tuned |
| ANN (`ANN_seed4`, median seed) | Gates pass for seeds 0, 2, 4; MuJoCo RMS {pd_('ANN_seed4', 'mujoco_waypoint_rms_error_mm'):.2f} mm (the 1.6 mm is the ANN's own regression error) | Seed-dependent: seeds 1 and 3 fail the acceleration gate; start-pose catch-up burst |
| ANN + FABRIK (`ANN_FABRIK_seed4`) | ANN initial guess + FABRIK refinement to 1e-3 mm; step plan identical to Analytic; gates pass | FABRIK uses the same Phase B phi3 plan, so it inherits the Analytic limitations; it adds nothing over Analytic on this path except demonstrating the hybrid |

Because three of the four candidates produce (almost) the same joint path, a hardware comparison between them mainly tests the open-loop mechanics, not the IK. The report (section 12) explains why.

## 5. Exact instructions: re-run the simulation

Environment used: Python {platform.python_version()}, see `metadata/software_versions.json` (versions) and `metadata/requirements.txt`.
No GPU is needed; MuJoCo rendering for the video uses EGL (`MUJOCO_GL=egl`; software rendering also works but is slow).

```bash
cd project
python -m venv .venv && source .venv/bin/activate          # optional
pip install -r ../metadata/requirements.txt
# all seeds are fixed in robot_config.yaml (phase_cd.master_seed = 20261129, ANN seeds 0-4, split seed 42)
python test_step1_consistency.py                  # MuJoCo model vs Python kinematics (must print PASS)
python test_cert_regression.py                    # Phase A certificate regression (must print PASS)
python -m phase_cd.train_ann                      # about 5 min: trains the 5 ANN seeds (or copy ../ann_models/* to results/phase_cd/phase_c/ann_models/ to skip)
python -m phase_cd.run_phase_c                    # about 3 min: six-method comparison  -> results/phase_cd/phase_c/
MUJOCO_GL=egl python -m phase_cd.run_phase_d      # about 2 min: step layer + MuJoCo for every run -> results/phase_cd/phase_d/
python -m phase_cd.arduino_export                 # Arduino tables for the runs that pass every simulation gate
bash arduino_src/host_test/run_host_tests.sh      # needs g++; mock-Arduino test of the sketch
python -m phase_cd.verify_arduino_host_test
MUJOCO_GL=egl python -m phase_cd.make_figures
MUJOCO_GL=egl python -m phase_cd.make_video all   # needs ffmpeg
python -m phase_cd.make_templates                 # hardware measurement templates (needs LibreOffice for the formula check)
python -m phase_cd.make_report                    # IK_comparison_report.pdf
python -m phase_cd.validate_outputs               # 300+ file-consistency checks
```
Re-running reproduces every number bit for bit except wall-clock timings and Python memory figures (checked: Phase C and Phase D re-run in place; ANN seed 0 retrained from scratch gave identical weights; and a re-run of Phase C, Phase D and the Arduino export from a clean extraction of this package reproduced all 70 trajectory CSVs and all 8 Arduino files byte for byte; only the timing and Python-memory columns of `IK_comparison_results.csv` differed).

## 6. Exact instructions: transfer the commands to the Arduino Mega 2560

Do this only after reading section 3.  **The first run is an experiment.**
1. Wiring (change `MOTOR_PINS` in the sketch to match yours): motor 1 -> pins 22-25, motor 2 -> 26-29, motor 3 -> 30-33 (ULN2003 IN1..IN4); E-stop button between pin 2 and GND (normally open, INPUT_PULLUP, external interrupt INT4); optional start button between pin 3 and GND. Power the ULN2003 boards from a separate 5 V supply with common ground.
2. Choose ONE method folder, e.g. `arduino/Analytic/ROBOT_stepper_runner/`. It holds `ROBOT_stepper_runner.ino` and `arduino_ROBOT_commands.h`, which must stay in the same sketch folder. Open the `.ino` in the Arduino IDE (the folder name must equal the sketch name), select board *Arduino Mega or Mega 2560*, the right port, **compile first** (this has never been done for the AVR target) and upload.
3. Serial monitor at 115200 baud. The sketch prints `ROBOT_stepper_runner (NOT physically validated)`. Check every joint with the jog commands `1+ 1- 2+ 2- 3+ 3-` (64 half-steps each): `+` must turn the joint **clockwise** seen from above. If not, flip `DIR_SIGN` for that motor and re-check.
4. Put the arm by hand into the home pose (-45, -45, -45) deg, pen **lifted** (there is no pen-lift mechanism in the plan, so lift or remove the pen for the first dry runs), send `Z` (declares the counters 0), then `S` to check status.
5. In the sketch set `TIME_SCALE = 3.0` (3x slower) for the first runs, send `G`. The sketch runs a pre-flight check (table checksum, step-rate warnings) and refuses to start unless the counters are 0. During the run it prints progress each second and the end counters; compare them with the expected end counters in the final line (`DONE counters ... (expected ...)`) and in `hardware_experiment/Run_log`.
6. `X` (serial) or the E-stop button releases the coils immediately. `R` retraces the table backwards to home. Lower `TIME_SCALE` step by step towards 1.0 only after the slow runs agree with expectation; the planned timing at 1.0 is the Phase B time law.
7. Command-file integrity: each method's table has an FNV-1a hash (`ROBOT_TABLE_FNV1A`, listed in `arduino/arduino_export_manifest.json` and in the Run_log sheet); the sketch recomputes it and refuses a corrupted table.

## 7. Parameters to measure or calibrate before trusting any simulation-versus-hardware comparison

Full table with how-to in `hardware_experiment/parameters_to_measure.csv` (33 rows).  Most important: half-steps per output revolution of each of the three motors with links attached (10-turn count); direction of positive steps per joint; backlash of each joint; zero offsets at home; home repeatability; maximum reliable step rate and start-up acceleration; link lengths L1, L2 and the pen-tip offset with the real pen seated; pen height / seating play / pen-paper friction; paper registration (base origin and rotation on the paper); supply voltage under load; Arduino step lateness (printed by the sketch).  After measuring, put the values into `robot_config.yaml` and re-run `run_phase_d`, `arduino_export` and `make_templates`.

## 8. Reproducibility

Seeds: master 20261129, ANN dataset seed 20261129, split seed 42, ANN seeds 0-4 (`metadata/seeds_and_simulation_parameters.json`).  Hyper-parameters: 3-100-100-3 ReLU MLP, Adam 1e-3, 150 epochs, batch 1024, min-max scaling, 400 000 sampled poses (318 269 kept after Y >= 20), train 201 856 / val 50 464 / test 63 654 after removing training samples within 1 mm of the ROBOT path (no test leakage).  The ANN is retrained for the new geometry; no earlier ANN parameters were reused.
`project/robot_config.yaml` is the single source of truth.  Earlier-phase scripts at the project root are included unchanged; `project/README_earlier_phases.md` is a historical README (its +-45 deg limits are superseded by the config).
"""
    return txt


def main():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    D = RES / "phase_d"
    runs = sorted(p.name for p in D.iterdir() if p.is_dir())
    # --- deliverables A-D
    cp(RES / "phase_c" / "IK_comparison_results.csv", STAGE / "IK_comparison_results.csv")
    cp(RES / "IK_comparison_report.pdf", STAGE / "IK_comparison_report.pdf")
    for r in runs:
        for f in ["joint_angles_ROBOT.csv", "pen_path_ROBOT.csv", "motor_steps_ROBOT.csv", "joint_angles_ROBOT_simulated.csv", "pen_path_ROBOT_stepmodel.csv", "checks.json"]:
            cp(D / r / f, STAGE / "trajectories" / r / f)
        for f in ["mujoco_log_100Hz.csv", "mujoco_log_1kHz.npz"]:      # the 1 kHz log is stored for the four hardware-candidate runs only
            if (D / r / f).exists():
                cp(D / r / f, STAGE / "mujoco_logs" / r / f)
    # --- arduino, plots, video, hardware experiment
    cp(RES / "arduino", STAGE / "arduino")
    cp(RES / "figures", STAGE / "plots")
    cp(RES / "video", STAGE / "video")
    cp(RES / "hardware_experiment", STAGE / "hardware_experiment")
    # --- details
    pc = RES / "phase_c"
    for f in pc.iterdir():
        if f.name in ("IK_comparison_results.csv", "ann_models"):
            continue
        cp(f, STAGE / "phase_c_details" / f.name)
    cp(pc / "ann_models", STAGE / "ann_models")
    for f in ["phase_d_summary.csv", "phase_d_sensitivity.csv", "hardware_candidate_runs.json"]:
        cp(D / f, STAGE / "phase_d_details" / f)
    for f in ["robot_cartesian.csv", "robot_joints.csv", "placement.json", "verification.json", "verification.md"]:
        cp(ROOT / "results" / "phase_b" / f, STAGE / "reference_phase_b" / f)
    cp(ROOT / "robot_config.yaml", STAGE / "config" / "robot_config.yaml")
    cp(ROOT / "arm3r.xml", STAGE / "config" / "arm3r.xml")
    # --- logs
    cp(RES / "train_ann_all.log", STAGE / "logs" / "train_ann_all.log")
    for f in (Path("/tmp/pre_rerun")).glob("*.log"):
        cp(f, STAGE / "logs" / f"rerun_{f.name}")
    # --- re-runnable project copy
    P = STAGE / "project"
    for f in ROOT.glob("*.py"):
        cp(f, P / f.name)
    for f in ["robot_config.yaml", "arm3r.xml"]:
        cp(ROOT / f, P / f)
    cp(ROOT / "meshes", P / "meshes")
    cp(ROOT / "phase_cd", P / "phase_cd")
    cp(ROOT / "arduino_src", P / "arduino_src")
    for f in ["robot_cartesian.csv", "robot_joints.csv", "placement.json", "verification.json", "verification.md"]:
        cp(ROOT / "results" / "phase_b" / f, P / "results" / "phase_b" / f)
    cp(ROOT / "results" / "workspace_v4" / "summary.json", P / "results" / "workspace_v4" / "summary.json")      # Phase A summary read by phase_cd.common
    cp(ROOT / "results" / "trajectory" / "robot_word_task_units.csv", P / "results" / "trajectory" / "robot_word_task_units.csv")
    cp(ROOT / "README.md", P / "README_earlier_phases.md")
    t = (P / "README_earlier_phases.md").read_text()
    (P / "README_earlier_phases.md").write_text("> HISTORICAL README from an earlier phase (+-45 deg joint limits). The current limits and all parameters are in robot_config.yaml; the Phase C/D instructions are in ../README.md.\n\n" + t)
    # --- metadata
    M = STAGE / "metadata"
    M.mkdir()
    ver = versions()
    (M / "software_versions.json").write_text(json.dumps(ver, indent=1))
    pk = ver["packages"]
    (M / "requirements.txt").write_text("\n".join(f"{k}=={v}" for k, v in pk.items() if v != "not installed" and k in ("numpy", "scipy", "matplotlib", "mujoco", "pandas", "PyYAML", "reportlab", "openpyxl", "pypdf", "shapely", "mpmath")) + "\n")
    cfg = yaml.safe_load((ROOT / "robot_config.yaml").read_text())
    seeds = {"master_seed": cfg["phase_cd"]["master_seed"], "ann_seeds": [0, 1, 2, 3, 4], "ann_dataset_seed": json.loads((pc / "ann_models" / "dataset_info.json").read_text())["data_seed"],
             "ann_split_seed": 42, "note": "every random draw derives from master_seed and the ANN seed list; reruns are bit-identical except wall-clock timing"}
    sim = {k: cfg[k] for k in ("robot", "assembly", "stepper", "mujoco", "phase_cd", "ik_comparison", "stepper_sim", "arduino") if k in cfg}
    (M / "seeds_and_simulation_parameters.json").write_text(json.dumps({"seeds": seeds, "parameters_from_robot_config_yaml": sim,
        "status_note": "values tagged ASSUMED / PROVISIONAL / CAD / measured-on-one-motor in robot_config.yaml; nothing here has been validated on the arm"}, indent=1, default=str))
    for f in ["validation_results.json", "validation_results.csv"]:
        cp(RES / f, M / f)
    val = json.loads((RES / "validation_results.json").read_text())
    hv = json.loads((RES / "arduino" / "host_test_verification.json").read_text())
    d = pd.read_csv(pc / "IK_comparison_results.csv")
    ph = pd.read_csv(D / "phase_d_summary.csv")
    man = json.loads((RES / "arduino" / "arduino_export_manifest.json").read_text())
    cand = json.loads((D / "hardware_candidate_runs.json").read_text())["runs"]
    if "passes_all_simulation_safety_gates" not in ph.columns:
        ph["passes_all_simulation_safety_gates"] = ph["gates_pass"] if "gates_pass" in ph.columns else False
    v = {"n_pass": val["n_pass"], "n_checks": val["n_checks"], "host_pass": sum(1 for x in hv if x["PASS"]), "host_total": len(hv)}
    (STAGE / "README.md").write_text(build_readme(d, ph, man, cand, v))
    # --- manifest
    rows = []
    for f in sorted(STAGE.rglob("*")):
        if f.is_file() and f.name != "file_manifest.csv":
            rel = str(f.relative_to(STAGE))
            rows.append({"file": rel, "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "basis": basis_of(rel)})
    with open(M / "file_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "bytes", "sha256", "basis"])
        w.writeheader(); w.writerows(rows)
    # --- zip
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(STAGE.rglob("*")):
            if f.is_file():
                z.write(f, Path(NAME) / f.relative_to(STAGE))
    print(f"{ZIP}  {ZIP.stat().st_size / 1e6:.1f} MB, {len(rows) + 1} files")


if __name__ == "__main__":
    sys.exit(main())
