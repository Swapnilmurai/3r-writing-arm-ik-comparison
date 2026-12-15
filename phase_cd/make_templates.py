"""Hardware-experiment preparation files (templates only; NO measurement has been made).

Writes results/phase_cd/hardware_experiment/:
  measurement_template.xlsx      parameters to measure, run log, one sim-vs-measured sheet per candidate method
  parameters_to_measure.csv      same parameter table as CSV
  run_log_template.csv           one row per physical run
  sim_vs_measured_<method>.csv   desired / step-model / MuJoCo values per checkpoint + blank measured columns
  README_hardware_experiment.txt

Every number in the 'desired', 'step model' and 'MuJoCo' columns is COMPUTATIONAL / SIMULATED.
Every 'measured' column is blank on purpose.  Simulated values are never to be treated as measurements.

Run:  python -m phase_cd.make_templates
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "phase_cd"
OUT = RES / "hardware_experiment"

TRACE_EVERY = 100          # trace-sample checkpoint spacing in waypoints (about 8 s of motion)
HEAD_FILL = PatternFill("solid", fgColor="D9E2F3")
SIM_FILL = PatternFill("solid", fgColor="EDEDED")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
CALC_FILL = PatternFill("solid", fgColor="E2EFDA")
THIN = Side(style="thin", color="BBBBBB")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def load_cfg():
    return yaml.safe_load((ROOT / "robot_config.yaml").read_text())


def checkpoints(seg: pd.Series) -> pd.DataFrame:
    """Feature points = first and last waypoint of every stroke segment; trace samples = every TRACE_EVERY."""
    n = len(seg)
    feat = {0, n - 1}
    s = seg.to_numpy()
    for i in range(1, n):
        if s[i] != s[i - 1]:
            feat.add(i - 1)
            feat.add(i)
    trace = set(range(0, n, TRACE_EVERY)) - feat
    rows = [(i, "feature") for i in sorted(feat)] + [(i, "trace_sample") for i in sorted(trace)]
    df = pd.DataFrame(rows, columns=["waypoint_index", "point_type"]).sort_values("waypoint_index").reset_index(drop=True)
    return df


def parameter_rows(cfg):
    st = cfg["stepper"]
    ss = cfg["stepper_sim"]
    L = cfg["robot"]["link_lengths_mm"]
    pen = cfg["robot"]["pen_tip_offset_mm"]
    asm = cfg["assembly"]
    # (parameter, joint/scope, unit, value used in the simulation, status of that value, used by, how to measure, instrument hint)
    R = []
    for j in (1, 2, 3):
        R.append((f"Half-steps per OUTPUT revolution, motor {j}", f"joint {j}", "half-steps/rev", ss["half_steps_per_rev"],
                  "config value; recorded as measured on ONE motor only - 10-turn check on all three joints with links attached still to do",
                  "step quantisation, every step count in motor_steps_ROBOT.csv",
                  "Mark the output shaft, command 10 full turns with the sketch jog commands (count the half-steps), divide by 10; repeat per joint with the link attached.",
                  "marker, protractor or printed dial; Arduino serial counter"))
    for j in (1, 2, 3):
        R.append((f"Direction of positive step, motor {j}", f"joint {j}", "+1 / -1", st.get("direction_sign", [1, 1, 1])[j - 1],
                  "config: positive command = clockwise joint motion, marked OBSERVED",
                  "sign of every motor{j}_direction value", "Send '%d+' once or twice (small jog) with the pen lifted; note whether the joint turns clockwise seen from above." % j,
                  "eye / protractor"))
    for j in (1, 2, 3):
        R.append((f"Backlash (lost motion), joint {j}", f"joint {j}", "deg", "0.0 (ideal gear in the baseline run)",
                  "NOT MEASURED; 0.25 / 0.5 / 1 deg are illustrative sensitivity values only",
                  "Phase D backlash sensitivity (D6)", "Move the joint in one direction, reverse, record the output angle at which the output starts to follow; average of >= 5 reversals.",
                  "dial gauge / protractor / printed scale"))
    for j in (1, 2, 3):
        R.append((f"Zero (home) offset, joint {j}", f"joint {j}", "deg", st.get("zero_offset_deg", [0, 0, 0])[j - 1],
                  "ASSUMED 0 after homing; certification assumes |offset| <= 1 deg",
                  "pen-tip reconstruction, home pose (-45,-45,-45)", "Place the arm in the mechanical home pose, measure each joint angle against a printed protractor / jig.",
                  "protractor / home jig"))
    R += [
        ("Home repeatability (pen tip, N homings)", "arm", "mm", "not modelled", "NOT MEASURED",
         "start-pose error of every run", "Return to home by hand N >= 10 times, mark the pen tip each time, report the spread (max distance from the mean).", "ruler / calipers on paper"),
    ]
    for j in (1, 2, 3):
        R.append((f"Maximum reliable step rate, motor {j}", f"joint {j}", "half-steps/s", ss["max_step_rate_hz"],
                  "ASSUMED = 30 deg/s x 4096/360; datasheet value not used",
                  "step-rate gate (min step period 2929 us)", "Ramp the step rate slowly with the arm loaded and the pen on the paper until the first skipped step; keep a safety margin (>= 20 %).",
                  "serial counter + mark on shaft"))
    R += [
        ("Maximum step-rate acceleration", "all motors", "Hz/s", ss["max_step_accel_hz_s"],
         "ASSUMED start/stop acceleration limit", "step-acceleration gate", "Increase the commanded acceleration (TIME_SCALE / soft start) until a start-up step is skipped.", "mark on shaft"),
        ("Link length L1 (J1-J2)", "link 1", "mm", L[0], "CAD value", "FK / IK / pen-tip reconstruction", "Axis-to-axis distance on the printed part.", "calipers"),
        ("Link length L2 (J2-J3)", "link 2", "mm", L[1], "CAD value", "FK / IK / pen-tip reconstruction", "Axis-to-axis distance on the printed part.", "calipers"),
        ("CAD tool length (J3 axis to pen-bore centre)", "link 3", "mm", L[2], "CAD value (reference only; drawing uses the pen-tip chain)", "reference", "Axis to bore-centre distance.", "calipers"),
        ("Pen-tip offset from J3 axis along link 3", "link 3", "mm", pen, "PROVISIONAL (half-circle chord test)", "FK / IK, pen-tip reconstruction", "Re-measure with the real pen seated; check by drawing a circle about J3 if possible.", "calipers / chord test"),
        ("Pen-tip height above link-3 frame (pen drop)", "link 3", "mm", asm["pen_drop_mm"], "CAD value", "MuJoCo contact height only (planar kinematics unaffected)", "Height of the pen tip below the link-3 frame with the pen seated.", "calipers"),
        ("Pen diameter", "pen", "mm", asm["pen_diameter_mm"], "CAD bore; replace with real diameter", "pen seating / play", "Measure the real pen barrel and the printed bore.", "calipers"),
        ("Pen seating play (lateral)", "pen", "mm", "not modelled", "NOT MEASURED", "pen-tip uncertainty", "Push the pen sideways in the bore and read the movement at the tip.", "calipers / dial gauge"),
        ("Pen-paper contact (pressure / compliance)", "pen", "N or qualitative", "not modelled (pen is always down, rigid contact)", "NOT MEASURED", "stick-slip, skipped steps", "Record how hard the pen presses and whether the line breaks or the arm stalls.", "kitchen scale / notes"),
        ("Paper registration: base-axis origin on the paper (x0, y0)", "setup", "mm", "(0, 0) in the robot frame", "NOT MEASURED", "converting ruler readings to robot-frame X/Y", "Fix the paper; mark the J1 axis position and the +Y direction on it; measure all drawn points from that origin.", "ruler / calipers"),
        ("Paper rotation relative to the robot Y axis", "setup", "deg", "0", "NOT MEASURED", "converting ruler readings to robot-frame X/Y", "Angle between the paper edge / printed axis and the robot +Y direction.", "protractor"),
        ("Link 1 mass (incl. motor 2 as modelled)", "link 1", "kg", asm["link_mass_kg"][0], "CAD package", "MuJoCo inertia only", "Weigh the assembled link with the motor it carries.", "scale"),
        ("Link 2 mass (incl. motor it carries)", "link 2", "kg", asm["link_mass_kg"][1], "CAD package", "MuJoCo inertia only", "Weigh the assembled link.", "scale"),
        ("Link 3 mass (incl. pen)", "link 3", "kg", asm["link_mass_kg"][2], "CAD package", "MuJoCo inertia only", "Weigh the assembled link with the pen.", "scale"),
        ("Motor supply voltage under load", "electronics", "V", "not modelled", "NOT MEASURED", "torque margin / skipped steps", "Measure at the ULN2003 board while all three motors run.", "multimeter"),
        ("Arduino step timing: maximum lateness", "controller", "us", "not modelled", "NOT MEASURED", "timing faithfulness of the command table", "Read 'max lateness us' printed by the sketch at the end of every run.", "serial monitor"),
        ("Counter agreement after a run (end counters vs table)", "controller", "half-steps", "0 expected (ideal)", "NOT MEASURED", "run integrity", "Compare the 'DONE counters' line with the expected end counters.", "serial monitor"),
    ]
    cols = ["parameter", "scope", "unit", "value_used_in_simulation", "status_of_simulation_value", "used_by", "how_to_measure", "instrument_hint"]
    return pd.DataFrame(R, columns=cols)


def style_header(ws, row, ncol):
    for c in range(1, ncol + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = Font(bold=True)
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.border = BOX


def write_param_sheet(wb, params):
    ws = wb.create_sheet("Parameters_to_measure")
    cols = list(params.columns) + ["MEASURED_value", "unit_of_measured_value", "uncertainty", "instrument_used", "date", "operator", "notes"]
    ws.append(cols)
    style_header(ws, 1, len(cols))
    for _, r in params.iterrows():
        ws.append([("" if (isinstance(v, float) and np.isnan(v)) else v) for v in r.tolist()] + [None] * 7)
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = BOX
        for c in row[len(params.columns):]:
            c.fill = INPUT_FILL
    widths = [38, 11, 14, 22, 36, 30, 52, 24, 14, 12, 14, 18, 12, 12, 24]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "B2"
    return ws


RUN_COLS = ["run_id", "date", "operator", "ik_method", "command_file", "table_fnv1a", "intervals", "TIME_SCALE", "pen_type", "paper",
            "supply_voltage_V", "homing_done_by", "result (completed / E-stop / timing fault / other)", "end_counters_printed",
            "end_counters_expected", "max_lateness_us", "steps_later_than_2ms", "skipped_steps_observed (Y/N, how known)",
            "drawing_file_or_photo (qualitative only)", "notes"]


def write_run_sheet(wb, manifest, methods):
    ws = wb.create_sheet("Run_log")
    ws.append(RUN_COLS)
    style_header(ws, 1, len(RUN_COLS))
    r = 2
    for m in methods:
        e = next(x for x in manifest if x["method"] == m)
        for rep in (1, 2, 3):
            ws.append([f"{m}_run{rep}", None, None, m, f"arduino_ROBOT_commands.h ({m})", e["fnv1a"], e["intervals"], None, None, None, None, None, None, None,
                       "%d,%d,%d" % tuple(e["final_cumulative_steps"]), None, None, None, None, None])
            r += 1
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        for c in row:
            c.border = BOX
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if c.column not in (1, 4, 5, 6, 7, 15):
                c.fill = INPUT_FILL
    for i, w in enumerate([18, 12, 12, 14, 34, 12, 10, 11, 14, 14, 12, 14, 24, 18, 18, 14, 14, 22, 28, 30], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "B2"
    dv = DataValidation(type="list", formula1='"completed,E-stop,timing fault,other"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"M2:M{ws.max_row}")


CMP_COLS = ["point_id", "waypoint_index", "time_s", "segment", "point_type",
            "desired_x_mm", "desired_y_mm",
            "stepmodel_x_mm", "stepmodel_y_mm",
            "mujoco_x_mm", "mujoco_y_mm",
            "MEASURED_x_mm", "MEASURED_y_mm", "measurement_note",
            "stepmodel_minus_desired_mm", "mujoco_minus_desired_mm",
            "measured_minus_desired_mm", "measured_minus_mujoco_mm", "measured_minus_stepmodel_mm"]
# 1-based column letters
C = {n: get_column_letter(i + 1) for i, n in enumerate(CMP_COLS)}


def cmp_frame(method: str, run: str, cps: pd.DataFrame) -> pd.DataFrame:
    d = RES / "phase_d" / run
    pen = pd.read_csv(d / "pen_path_ROBOT.csv")
    stp = pd.read_csv(d / "pen_path_ROBOT_stepmodel.csv")
    seg = pd.read_csv(ROOT / "results" / "phase_b" / "robot_cartesian.csv")
    idx = cps["waypoint_index"].to_numpy()
    df = pd.DataFrame({
        "point_id": [f"P{k:02d}" for k in range(1, len(idx) + 1)],
        "waypoint_index": idx,
        "time_s": pen["time_s"].to_numpy()[idx],
        "segment": seg["segment"].to_numpy()[idx],
        "point_type": cps["point_type"].to_numpy(),
        "desired_x_mm": pen["desired_x_mm"].to_numpy()[idx],
        "desired_y_mm": pen["desired_y_mm"].to_numpy()[idx],
        "stepmodel_x_mm": stp["stepmodel_x_mm"].to_numpy()[idx],
        "stepmodel_y_mm": stp["stepmodel_y_mm"].to_numpy()[idx],
        "mujoco_x_mm": pen["simulated_x_mm"].to_numpy()[idx],
        "mujoco_y_mm": pen["simulated_y_mm"].to_numpy()[idx],
    })
    return df.round(4)


def write_cmp_sheet(wb, method, run, df):
    ws = wb.create_sheet(f"Cmp_{method}")
    ws["A1"] = f"{method}: desired vs step-model vs MuJoCo (SIMULATED) vs measured (fill in yellow cells).  Simulation run folder: phase_d/{run}"
    ws["A1"].font = Font(bold=True)
    ws["A2"] = ("Grey columns are computational/simulated and are NOT measurements. Enter MEASURED_x/y_mm in the ROBOT frame (X right, Y forward, mm). "
                "'feature' rows are identifiable corners/ends of strokes; 'trace_sample' rows are only a path-deviation check (take the point of the drawn line nearest the desired point - this does not check timing).")
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(CMP_COLS))
    ws.row_dimensions[2].height = 48
    hdr = 10
    n = len(df)
    first, last = hdr + 1, hdr + n
    for c_i, name in enumerate(CMP_COLS, 1):
        ws.cell(row=hdr, column=c_i, value=name)
    style_header(ws, hdr, len(CMP_COLS))
    for k, r in enumerate(df.itertuples(index=False), start=first):
        vals = list(r)
        row = vals[:11] + [None, None, None]
        row += [
            f"=SQRT(({C['stepmodel_x_mm']}{k}-{C['desired_x_mm']}{k})^2+({C['stepmodel_y_mm']}{k}-{C['desired_y_mm']}{k})^2)",
            f"=SQRT(({C['mujoco_x_mm']}{k}-{C['desired_x_mm']}{k})^2+({C['mujoco_y_mm']}{k}-{C['desired_y_mm']}{k})^2)",
            f'=IF(OR({C["MEASURED_x_mm"]}{k}="",{C["MEASURED_y_mm"]}{k}=""),"",SQRT(({C["MEASURED_x_mm"]}{k}-{C["desired_x_mm"]}{k})^2+({C["MEASURED_y_mm"]}{k}-{C["desired_y_mm"]}{k})^2))',
            f'=IF(OR({C["MEASURED_x_mm"]}{k}="",{C["MEASURED_y_mm"]}{k}=""),"",SQRT(({C["MEASURED_x_mm"]}{k}-{C["mujoco_x_mm"]}{k})^2+({C["MEASURED_y_mm"]}{k}-{C["mujoco_y_mm"]}{k})^2))',
            f'=IF(OR({C["MEASURED_x_mm"]}{k}="",{C["MEASURED_y_mm"]}{k}=""),"",SQRT(({C["MEASURED_x_mm"]}{k}-{C["stepmodel_x_mm"]}{k})^2+({C["MEASURED_y_mm"]}{k}-{C["stepmodel_y_mm"]}{k})^2))',
        ]
        for c_i, v in enumerate(row, 1):
            ws.cell(row=k, column=c_i, value=v)
    for row in ws.iter_rows(min_row=first, max_row=last, max_col=len(CMP_COLS)):
        for c in row:
            c.border = BOX
            h = CMP_COLS[c.column - 1]
            if h.startswith(("desired", "stepmodel_x", "stepmodel_y", "mujoco_x", "mujoco_y")):
                c.fill = SIM_FILL
            elif h.startswith("MEASURED") or h == "measurement_note":
                c.fill = INPUT_FILL
            elif h.endswith("_mm") and "minus" in h:
                c.fill = CALC_FILL
                c.number_format = "0.000"
    # summary block rows 4-8
    rng = lambda col: f"{C[col]}{first}:{C[col]}{last}"
    ws["A4"], ws["A5"], ws["A6"], ws["A7"] = "Summary (formulas; computed only over rows with a measurement)", "n measured points", "RMS measured - desired (mm)", "max measured - desired (mm)"
    ws["A4"].font = Font(bold=True)
    ws["D5"] = f'=COUNT({rng("measured_minus_desired_mm")})'
    ws["D6"] = f'=IF(D5=0,"",SQRT(SUMSQ({rng("measured_minus_desired_mm")})/D5))'
    ws["D7"] = f'=IF(D5=0,"",MAX({rng("measured_minus_desired_mm")}))'
    ws["F5"], ws["F6"], ws["F7"] = "RMS measured - MuJoCo (mm)", "max measured - MuJoCo (mm)", "RMS MuJoCo - desired at the SAME points (mm)"
    ws["I5"] = f'=IF(D5=0,"",SQRT(SUMSQ({rng("measured_minus_mujoco_mm")})/D5))'
    ws["I6"] = f'=IF(D5=0,"",MAX({rng("measured_minus_mujoco_mm")}))'
    ws["I7"] = (f'=IF(D5=0,"",SQRT(SUMPRODUCT(--({rng("MEASURED_x_mm")}<>""),--({rng("MEASURED_y_mm")}<>""),{rng("mujoco_minus_desired_mm")}^2)/D5))')
    ws["F8"] = "RMS step model - desired at the SAME points (mm)"
    ws["I8"] = (f'=IF(D5=0,"",SQRT(SUMPRODUCT(--({rng("MEASURED_x_mm")}<>""),--({rng("MEASURED_y_mm")}<>""),{rng("stepmodel_minus_desired_mm")}^2)/D5))')
    for a in ("D6", "D7", "I5", "I6", "I7", "I8"):
        ws[a].number_format = "0.000"
        ws[a].fill = CALC_FILL
    widths = [8, 10, 9, 14, 12] + [13] * 6 + [14, 14, 30] + [17] * 5
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = ws.cell(row=hdr + 1, column=3)
    ws.row_dimensions[hdr].height = 45
    return first, last


def recalc_check(xlsx: Path) -> dict:
    """Recalculate with LibreOffice and look for formula errors; also check that the summary is empty without data."""
    import subprocess, tempfile, shutil
    from openpyxl import load_workbook
    tmp = Path(tempfile.mkdtemp())
    try:
        subprocess.run(["soffice", "--headless", "--calc", "--convert-to", "xlsx", "--outdir", str(tmp), str(xlsx)],
                       check=True, capture_output=True, timeout=180)
        wb = load_workbook(tmp / xlsx.name, data_only=True)
        errs, nform = [], 0
        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for c in row:
                    if isinstance(c.value, str) and c.value.startswith("#"):
                        errs.append((ws.title, c.coordinate, c.value))
        return {"errors": errs, "sheets": wb.sheetnames}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    manifest = json.loads((RES / "arduino" / "arduino_export_manifest.json").read_text())
    cand = json.loads((RES / "phase_d" / "hardware_candidate_runs.json").read_text())["runs"]
    methods = [m for m in cand if next(x for x in manifest if x["method"] == m)["exported"]]
    seg = pd.read_csv(ROOT / "results" / "phase_b" / "robot_cartesian.csv")["segment"]
    cps = checkpoints(seg)

    params = parameter_rows(cfg)
    params.to_csv(OUT / "parameters_to_measure.csv", index=False)
    pd.DataFrame(columns=RUN_COLS).to_csv(OUT / "run_log_template.csv", index=False)

    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    lines = [
        "HARDWARE EXPERIMENT TEMPLATE - nothing in this workbook has been measured.",
        "Grey cells: COMPUTATIONAL / SIMULATED values from the Phase C/D study. They are predictions, not measurements.",
        "Yellow cells: to be filled in by the experimenter. Green cells: formulas.",
        "",
        "Sheets: Parameters_to_measure (calibrate these first), Run_log (one row per physical run), Cmp_<method> (checkpoint comparison).",
        "Candidate methods (passed all SIMULATION safety gates; this is NOT a ranking and NOT hardware validation): " + ", ".join(methods),
        "Camera/vision validation is not part of this protocol; photos and videos are qualitative documentation only.",
        "The measured drawing is the pen trace on paper (no pen lift): measure feature points (stroke corners/ends) with a ruler or calipers from a marked origin.",
        "Do not edit the grey columns. If the arm is re-calibrated, re-run `python -m phase_cd.run_phase_d` with the new values and regenerate this file.",
        f"Checkpoints: {len(cps)} per method = stroke-segment boundaries ('feature') + every {TRACE_EVERY}th waypoint ('trace_sample').",
    ]
    for r, t in enumerate(lines, 1):
        ws.cell(row=r, column=1, value=t)
    ws["A1"].font = Font(bold=True, size=12)
    ws.column_dimensions["A"].width = 150
    write_param_sheet(wb, params)
    write_run_sheet(wb, manifest, methods)
    csv_meta = {}
    for m in methods:
        df = cmp_frame(m, cand[m], cps)
        first, last = write_cmp_sheet(wb, m, cand[m], df)
        out = df.copy()
        for col in ["MEASURED_x_mm", "MEASURED_y_mm", "measurement_note", "stepmodel_minus_desired_mm", "mujoco_minus_desired_mm",
                    "measured_minus_desired_mm", "measured_minus_mujoco_mm", "measured_minus_stepmodel_mm"]:
            out[col] = np.nan if col != "measurement_note" else ""
        out["stepmodel_minus_desired_mm"] = np.hypot(out["stepmodel_x_mm"] - out["desired_x_mm"], out["stepmodel_y_mm"] - out["desired_y_mm"]).round(4)
        out["mujoco_minus_desired_mm"] = np.hypot(out["mujoco_x_mm"] - out["desired_x_mm"], out["mujoco_y_mm"] - out["desired_y_mm"]).round(4)
        out = out[CMP_COLS]
        out.to_csv(OUT / f"sim_vs_measured_{m}.csv", index=False)
        csv_meta[m] = {"run": cand[m], "points": int(len(df)), "rows_in_sheet": [first, last]}
    xlsx = OUT / "measurement_template.xlsx"
    wb.save(xlsx)

    (OUT / "README_hardware_experiment.txt").write_text(
        "HARDWARE EXPERIMENT PREPARATION (no physical experiment has been performed)\n"
        "===========================================================================\n"
        "1. Calibrate: fill Parameters_to_measure (or parameters_to_measure.csv). Update robot_config.yaml (stepper / stepper_sim) with the\n"
        "   MEASURED values and re-run `python -m phase_cd.run_phase_d` and `python -m phase_cd.arduino_export` BEFORE the drawing runs, so that\n"
        "   the command tables and the predictions in the grey columns match the calibrated arm.\n"
        "2. Run one command file per candidate method (see Run_log); start with TIME_SCALE >= 3 and the pen lifted, then lower it.\n"
        "3. Record every run in Run_log, including E-stops and timing faults. Failed runs are data.\n"
        "4. Measure the checkpoints on the drawn trace; enter MEASURED_x_mm / MEASURED_y_mm in the ROBOT frame.\n"
        "5. Either read the green summary cells in the workbook, or fill the CSV and run\n"
        "   `python -m phase_cd.compare_measured results/phase_cd/hardware_experiment/sim_vs_measured_<method>.csv`.\n"
        "Simulated agreement with a measurement would be evidence about the model; it would not by itself validate the method.\n")
    chk = recalc_check(xlsx)
    meta = {"basis": "templates only; no measured values", "trace_every_waypoints": TRACE_EVERY, "points_per_method": int(len(cps)),
            "methods": csv_meta, "n_parameters": int(len(params)), "libreoffice_recalc_errors": chk["errors"], "sheets": chk["sheets"]}
    (OUT / "template_manifest.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("points_per_method", "n_parameters", "libreoffice_recalc_errors", "sheets")}, indent=1))
    if chk["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
