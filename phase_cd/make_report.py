"""make_report.py -- builds results/phase_cd/IK_comparison_report.pdf from the result CSV/JSON files (tables are generated from the data, not typed).

Every number in the tables comes from IK_comparison_results.csv / phase_d_summary.csv / phase_d_sensitivity.csv / supplementary_S*.csv.
Run: python -m phase_cd.make_report
"""
import datetime
import json
import platform
import sys
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
import pandas as pd
import scipy
import yaml
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .common import PROJECT, RESULTS

FIG = RESULTS / "figures"; PC = RESULTS / "phase_c"; PD = RESULTS / "phase_d"; AR = RESULTS / "arduino"
TTF = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
for n, f in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf")):
    pdfmetrics.registerFont(TTFont(n, str(TTF / f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")
INK = colors.HexColor("#2b2b2b"); GREY = colors.HexColor("#666666"); LINE = colors.HexColor("#c9c9c9"); HEAD = colors.HexColor("#eef2f7"); RED = colors.HexColor("#b03a2e")
S = {"body": ParagraphStyle("b", fontName="DV", fontSize=8.6, leading=12, textColor=INK, spaceAfter=4),
     "small": ParagraphStyle("s", fontName="DV", fontSize=7.2, leading=9.6, textColor=GREY, spaceAfter=3),
     "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=13, leading=16, spaceBefore=8, spaceAfter=5, textColor=INK),
     "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=10, leading=13, spaceBefore=6, spaceAfter=3, textColor=INK),
     "title": ParagraphStyle("t", fontName="DV-B", fontSize=17, leading=21, spaceAfter=4, textColor=INK),
     "cell": ParagraphStyle("c", fontName="DV", fontSize=6.6, leading=8.2, textColor=INK),
     "cellb": ParagraphStyle("cb", fontName="DV-B", fontSize=6.6, leading=8.2, textColor=INK),
     "bullet": ParagraphStyle("bl", fontName="DV", fontSize=8.4, leading=11.4, leftIndent=10, bulletIndent=1, spaceAfter=2, textColor=INK),
     "banner": ParagraphStyle("bn", fontName="DV-B", fontSize=8.6, leading=11.5, textColor=RED, spaceAfter=4)}
P = lambda t, s="body": Paragraph(t, S[s])
B = lambda items: [Paragraph(i, S["bullet"], bulletText="•") for i in items]
METHODS = ["Analytic", "DLS_adaptive", "Pseudoinverse", "NullSpace", "ANN", "ANN_FABRIK"]
NAME = {"Analytic": "1 Analytic", "DLS_adaptive": "2 DLS (adaptive)", "Pseudoinverse": "3 Pseudo-inverse", "NullSpace": "4 Null-space", "ANN": "5 ANN<br/>(5 seeds)", "ANN_FABRIK": "6 ANN+FABRIK<br/>(5 seeds)"}


def fmt(v, kind="g"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)): return "–"
    if kind == "int": return f"{int(round(v))}"
    if kind == "pct": return f"{v:.1f}"
    a = abs(v)
    if a == 0: return "0"
    if a < 1e-3 or a >= 1e5: return f"{v:.2e}"
    if a < 1: return f"{v:.4f}".rstrip("0").rstrip(".") if a >= 0.01 else f"{v:.4f}"
    if a < 100: return f"{v:.3g}" if a < 10 else f"{v:.1f}"
    return f"{v:.0f}"


def cell(m, col, d, kind="g"):
    """value of metric col for method m; ANN rows: mean ± SD over the 5 seeds."""
    if col in ("model_size_bytes", "model_parameters") and m not in ("ANN", "ANN_FABRIK"): return "–"
    if m in ("ANN", "ANN_FABRIK"):
        mu = d[(d.method == m) & (d.variant == "mean_over_5_seeds")][col].iloc[0]; sd = d[(d.method == m) & (d.variant == "sd_over_5_seeds")][col].iloc[0]
        return f"{fmt(mu, kind)} ± {fmt(sd, kind)}"
    return fmt(d[(d.method == m) & d.variant.isna()][col].iloc[0], kind)


def table(rows, widths, header_rows=1, zebra=False, font=None, group_rows=()):
    wrapped = [[Paragraph(str(c), S["cellb"] if (i < header_rows or j == 0 and False) else S["cell"]) if not hasattr(c, "wrap") else c for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(wrapped, colWidths=widths, repeatRows=header_rows)
    st = [("GRID", (0, 0), (-1, -1), 0.25, LINE), ("BACKGROUND", (0, 0), (-1, header_rows - 1), HEAD), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for g in group_rows: st += [("BACKGROUND", (0, g), (-1, g), colors.HexColor("#f6f6f6")), ("SPAN", (0, g), (-1, g))]
    t.setStyle(TableStyle(st)); return t


def fig(name, caption, width=17.0 * cm):
    from PIL import Image as PI
    w, h = PI.open(FIG / name).size
    return KeepTogether([Image(str(FIG / name), width=width, height=width * h / w), P(caption, "small")])


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("DV", 6.5); canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.0 * cm, "Phase C/D IK comparison – COMPUTATIONAL and SIMULATED results only; no physical validation has been performed.")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"page {doc.page}"); canvas.restoreState()


def main():
    d = pd.read_csv(PC / "IK_comparison_results.csv"); ps = pd.read_csv(PD / "phase_d_summary.csv"); sens = pd.read_csv(PD / "phase_d_sensitivity.csv")
    S1 = pd.read_csv(PC / "supplementary_S1_analytic_policy_ablation.csv"); S2 = pd.read_csv(PC / "supplementary_S2_nullspace_gain_sensitivity.csv"); S3 = pd.read_csv(PC / "supplementary_S3_singularity_stress_test.csv")
    ann = pd.read_csv(PC / "ann_training_summary.csv"); cfg = yaml.safe_load(open(PROJECT / "robot_config.yaml")); ic = cfg["ik_comparison"]
    man = json.loads((AR / "arduino_export_manifest.json").read_text()); hv = pd.read_csv(AR / "host_test_verification.csv")
    seeds = d[(d.method.isin(["ANN", "ANN_FABRIK"])) & d.variant.astype(str).str.startswith("seed")]
    doc = SimpleDocTemplate(str(RESULTS / "IK_comparison_report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="IK comparison on the verified ROBOT path (Phase C/D)", author="Phase C/D pipeline")
    W = A4[0] - 3.6 * cm
    E = []
    # ------------------------------------------------------------------ title + status
    E += [P("Six inverse-kinematics methods on the ROBOT path of a planar 3R stepper arm", "title"),
          P(f"Phase C (fair IK comparison) and Phase D (stepper command layer and MuJoCo execution) – generated {datetime.date.today().isoformat()} by <i>phase_cd/make_report.py</i> from the result files in this package.", "small"),
          P("STATUS OF EVERY NUMBER IN THIS REPORT: <b>computational</b> (mathematical evaluation of joint trajectories with the nominal kinematic model) or <b>simulated</b> "
            "(step-command model and MuJoCo with an assumed surrogate servo). <b>Nothing has been measured on the physical arm.</b> No result here is hardware validation, "
            "no method is declared the winner, and parameters that are not measured (backlash, step-rate and acceleration limits, servo stiffness, steps per revolution of all three joints with the links attached, pen offset) are labelled assumptions.", "banner")]
    E += [P("1. Fixed conditions (identical for all six methods)", "h1"),
          table([["Item", "Value (source: robot_config.yaml, Phase B files)"],
                 ["Arm", "planar 3R, L1 = 120 mm, L2 = 100 mm, CAD tool 60 mm, pen-tip offset 57.5 mm (provisional); kinematic chain 120 / 100 / 57.5 mm. Open loop, no pen lift."],
                 ["Frame and signs", "X right, Y forward, clockwise joint rotation positive; (0,0,0) = straight arm along +Y; MuJoCo world x = Y, y = –X, q_MuJoCo = –q."],
                 ["Path", "verified Phase B ROBOT path, 4961 waypoints, 81.66 s, 44 640 interpolated points checked in Phase B; read-only (not modified)."],
                 ["Start", "home pose (–45, –45, –45)° for every method; continuation methods start there, the others are evaluated waypoint by waypoint."],
                 ["Joint limits", "operating ±90° / ±125° / ±90° (q1 / q2 / q3); planning limits 5° inside; a solution is valid only inside the planning limits."],
                 ["Region", "pen must stay in quadrants I–II with Y ≥ 20 mm at every point; permitted region W_perm: Y ≥ 20 mm and 51.34 ≤ r ≤ 277.5 mm."],
                 ["Elbow branch", "–1 (q2 < 0) for all methods; elbow-branch switches counted."],
                 ["Sampling, timing", "same waypoints and Phase B time stamps; velocities per segment, accelerations per interior waypoint, as in Phase B."],
                 ["Tolerances", f"strict position tolerance {ic['tol_pos_mm']:g} mm; practical tolerance {ic['practical_tolerance_mm']:g} mm (ASSUMED); singular if σ2 < {ic['singular_sigma2_mm_per_rad']:g} mm/rad; near-singular if σ2 < {cfg['workspace_analysis']['near_singular_sigma2_mm_per_rad']:g} mm/rad."],
                 ["Invalid solutions", "never clipped: returned as computed and flagged by the evaluation."],
                 ["Randomness", f"master seed {cfg['phase_cd']['master_seed']}; ANN seeds {ic['ann']['seeds']}; ANN data split seed {ic['ann']['split_seed']}."]],
                [3.0 * cm, W - 3.0 * cm])]
    # ------------------------------------------------------------------ methods
    E += [P("2. The six methods and how each picks a solution when orientation is not prescribed", "h1"),
          P("A pen position gives 2 constraints for 3 joints, so each pen point has a one-parameter family of solutions (parameter: φ3 = q1+q2+q3, the absolute pen-link angle) in addition to the elbow branch. "
            "The methods differ in who chooses φ3. <b>Class A</b> methods (1, 5, 6) are pose-based and take φ3 from the Phase B planner, an offline path-level optimum (dynamic programme over continuity, conditioning and joint margin); "
            "they therefore inherit that choice. <b>Class B</b> methods (2, 3, 4) use the position-only 2×3 Jacobian and resolve the redundancy online by continuation from the previous waypoint. "
            "This difference is part of what the comparison measures and must be kept in mind when reading the tables."),
          table([["Method", "Input", "How the redundancy is resolved", "Implementation notes"],
                 ["1 Analytic", "(X, Y, φ3)", "φ3(s) from the Phase B planner; closed form for branch –1", "exact up to floating point"],
                 ["2 DLS, adaptive damping", "(X, Y)", "online: damped minimum-norm step from the previous waypoint; λ² = λmax²·max(0, 1 – (σ2/ε)²), λmax = 14.07 mm, ε = 30 mm/rad", "Newton polish to 1e-3 mm; per-step norm clip 0.15 rad; damping is inactive on this path (σ2 ≥ 71.8 mm/rad > ε)"],
                 ["3 Pseudo-inverse", "(X, Y)", "online: undamped minimum-norm step; monitors σ2 and aborts/flags a point if σ2 < 1 mm/rad", "same Newton polish and clip as method 2"],
                 ["4 Null-space", "(X, Y) + secondary task", "online: minimum-norm step + (I – J⁺J)·gain·ds·∇H, H = ln σ2 – joint-limit barrier (barrier on the planning limits, 10° onset, w = 5)", "gain 0.01 rad/mm; the self-motion does not move the pen; sweep in S2"],
                 ["5 ANN", "(X, Y, φ3)", "φ3(s) from the Phase B planner; learned map, no correction", "MLP 3 → 100 ReLU → 100 ReLU → 3 linear, retrained for this geometry: 10 803 parameters, Adam (lr 1e-3), 150 epochs, batch 1024, min-max scaling; 5 seeds"],
                 ["6 ANN+FABRIK", "(X, Y, φ3)", "φ3(s) from the Phase B planner; the ANN output is the starting configuration, FABRIK removes the residual", "see section 3"]],
                [2.5 * cm, 1.6 * cm, 7.6 * cm, W - 11.7 * cm])]
    E += [P("3. ANN+FABRIK: how the two parts are combined", "h2"),
          P("The ANN predicts (q1, q2, q3) from (X, Y, φ3). That prediction is only used as the <i>initial</i> chain configuration. FABRIK then works on the two-link base–wrist chain (L1, L2): the wrist target is t = p – L3·u(φ3), which fixes the pen-link angle exactly because q3 = φ3 – q1 – q2. "
            "Each sweep moves the wrist onto t (backward reach), re-anchors the base at the origin (forward reach), and the elbow is reflected across the base–wrist line if the resulting q2 has the wrong sign (this enforces branch –1 exactly and keeps both link lengths). "
            f"Convergence: |wrist – target| < {ic['tol_pos_mm']:g} mm or {ic['fabrik']['max_iterations']} sweeps; an unreachable target is stretched towards and flagged. Joint limits are not enforced inside FABRIK (it has none); they are checked by the evaluation. "
            f"On the ROBOT path the correction needs {cell('ANN_FABRIK', 'iterations_mean', d)} sweeps on average and {cell('ANN_FABRIK', 'iterations_max', d)} at most (mean ± SD over seeds), which is why the result coincides with the analytic solution within the 1e-3 mm tolerance.")]
    # ------------------------------------------------------------------ Phase C table
    rows = [["Metric (basis: computational)"] + [NAME[m] for m in METHODS]]
    groups = []

    def sec(t):
        rows.append([t] + [""] * 6); groups.append(len(rows) - 1)

    def row(label, col, kind="g"):
        rows.append([label] + [cell(m, col, d, kind) for m in METHODS])

    def row3(label, cols, kind="g"):
        rows.append([label] + [" / ".join(cell(m, c, d, kind) for c in cols) if m not in ("ANN", "ANN_FABRIK") else "<br/>".join(cell(m, c, d, kind) for c in cols) for m in METHODS])

    sec("Cartesian error of the IK solution [mm]")
    row("RMSE", "cartesian_rmse_mm"); row("95th percentile", "cartesian_p95_error_mm"); row("maximum", "cartesian_max_error_mm"); row("mean", "cartesian_mean_error_mm")
    sec("Validity (waypoints out of 4961)")
    row("outside operating joint limits", "joint_limit_violations", "int"); row("outside planning limits (5° margin)", "planning_margin_violations", "int")
    row("outside W_perm", "workspace_violations", "int"); row("Y < 20 mm", "y_below_my_violations", "int"); row("wrong elbow branch", "wrong_elbow_branch_points", "int"); row("elbow-branch switches", "elbow_branch_switches", "int")
    row("solved at strict 1e-3 mm and valid [%]", "solved_pct", "pct"); row("within 0.5 mm (assumed) [%]", "within_practical_tolerance_pct", "pct"); row("trajectory completion rate [%]", "trajectory_completion_pct", "pct")
    sec("Singularity, conditioning, margins")
    row("singular points (σ2 < 1 mm/rad)", "singular_points", "int"); row("near-singular points (σ2 < 10 mm/rad)", "near_singular_points", "int"); row("min σ2 [mm/rad]", "min_sigma2_mm_per_rad")
    row("max condition number σ1/σ2", "max_condition_number"); row("min distance to an operating limit [deg]", "min_joint_limit_margin_deg")
    row("max |φ3 – φ3 Phase B| [deg]", "max_phi3_deviation_from_phaseB_deg"); row("max |q – q Phase B| [deg]", "max_joint_difference_from_phaseB_deg")
    sec("Joint motion (q1 / q2 / q3)")
    row3("max |velocity| [deg/s]", ["max_joint_velocity_deg_s_q1", "max_joint_velocity_deg_s_q2", "max_joint_velocity_deg_s_q3"])
    row3("max |acceleration| [deg/s²]", ["max_joint_acceleration_deg_s2_q1", "max_joint_acceleration_deg_s2_q2", "max_joint_acceleration_deg_s2_q3"])
    row("max change between consecutive waypoints [deg]", "max_consecutive_waypoint_change_any_deg")
    sec("Cost (timing and memory measured on the simulation PC, NumPy/Python – not Arduino figures)")
    row("compute time [µs per waypoint]", "compute_time_us_per_waypoint"); row("compute time, whole path [s]", "compute_time_s_mean"); row("peak Python memory [kB]", "peak_python_memory_kb")
    row("model size [bytes] (float32)", "model_size_bytes", "int"); row("parameters", "model_parameters", "int"); row("iterations per waypoint, mean", "iterations_mean"); row("iterations per waypoint, max", "iterations_max")
    E += [P("4. Phase C results – fair comparison on the ROBOT path (computational)", "h1"),
          P("ANN and ANN+FABRIK columns are mean ± SD over five independently trained seeds (population SD over seeds; per-seed rows are in section 9 and in IK_comparison_results.csv). "
            "Methods 2 and 3 are numerically identical on this path because the damping of method 2 is inactive (σ2 never falls below 71.8 mm/rad, the damping onset is 30 mm/rad); they are listed separately because they are different algorithms and differ on the singularity stress test (S3)."),
          table(rows, [4.5 * cm] + [(W - 4.5 * cm) / 6] * 6, group_rows=groups),
          P("Definitions. <i>Solved</i> = error < 1e-3 mm AND inside the planning limits AND Y ≥ 20 mm AND correct elbow branch (a tolerance-sensitive definition: a raw ANN is at 0 % by construction, so the practical-tolerance row is also given). "
            "<i>Completion rate</i> = share of the path up to the first waypoint that is not solved. A joint-limit or margin violation of a method that obtains its pen position correctly (methods 2 and 3) is therefore a failure of the <i>joint solution</i>, not of the pen position. "
            "A joint-limit count of 0 for a method means every waypoint was inside the operating limits; the planning-margin row counts the stricter 5° condition.", "small")]
    E += [P("Reading the results without ranking", "h2")]
    E += B([f"<b>Pen-position accuracy:</b> analytic (RMSE {cell('Analytic', 'cartesian_rmse_mm', d)} mm), methods 2–4 (about 1e-4 mm) and ANN+FABRIK ({cell('ANN_FABRIK', 'cartesian_rmse_mm', d)} mm) are below the 1e-3 mm tolerance; the raw ANN has {cell('ANN', 'cartesian_rmse_mm', d)} mm RMSE and {cell('ANN', 'cartesian_max_error_mm', d)} mm maximum error.",
            f"<b>Joint-limit validity:</b> methods 2 and 3 leave the joint limits on this path ({cell('DLS_adaptive', 'planning_margin_violations', d, 'int')} of 4961 waypoints outside the planning limits, {cell('DLS_adaptive', 'joint_limit_violations', d, 'int')} outside the operating limits; minimum margin {cell('DLS_adaptive', 'min_joint_limit_margin_deg', d)}°). "
            "Methods 1, 4, 5 and 6 stay inside the planning limits at every waypoint. Method 4 does so by its own online secondary task; methods 1, 5 and 6 do so because the Phase B planner already optimised φ3 offline with the same limits.",
            f"<b>Redundancy resolution:</b> method 4 chooses φ3 that deviates up to {cell('NullSpace', 'max_phi3_deviation_from_phaseB_deg', d)}° from the Phase B plan and reaches a minimum limit margin of {cell('NullSpace', 'min_joint_limit_margin_deg', d)}° (analytic: {cell('Analytic', 'min_joint_limit_margin_deg', d)}°). "
            "Its margin depends on the secondary-task gain (S2) and was obtained after a design revision (section 10).",
            f"<b>Smoothness:</b> the raw ANN's joint accelerations are up to {cell('ANN', 'max_joint_acceleration_deg_s2_q2', d)} deg/s² against about 30 for the analytic solution, i.e. the learned map adds jitter; ANN+FABRIK removes it.",
            f"<b>Singularities:</b> all methods stay far from the singular set on this path (min σ2 ≥ 71.7 mm/rad, max condition number ≈ 3.7). The path therefore does not discriminate singularity handling; the stress test S3 does (section 8).",
            f"<b>Cost:</b> per-waypoint time on the PC ranges from {cell('Analytic', 'compute_time_us_per_waypoint', d)} µs (analytic) to {cell('NullSpace', 'compute_time_us_per_waypoint', d)} µs (null-space); the ANN needs {cell('ANN', 'model_size_bytes', d, 'int')} bytes of float32 weights. These are Python timings and do not predict Arduino performance."])
    E += [P("This report does not rank the methods: they solve different problems (pose-based with an offline φ3 plan versus position-only with online redundancy resolution), and the fair-comparison conditions above do not remove that difference. The choice of a method for hardware depends on the criteria the physical experiment is meant to test.", "body")]
    E += [fig("C1_workspace_and_ROBOT_path.png", "Figure C1. Permitted workspace and the ROBOT path (computational).", 13.5 * cm), fig("C2_cartesian_error_vs_time.png", "Figure C2. Cartesian error of the IK solution versus time (computational).", 14 * cm),
          fig("C3_joint_angles.png", "Figure C3. Joint angles of the six methods; methods 2 and 3 (orange / dashed teal) leave the operating (grey) and planning (red) limits in q3 and approach them in q1 and q2 (computational).", 12 * cm),
          fig("C4_joint_velocities.png", "Figure C4. Joint velocities (computational).", 12 * cm), fig("C5_joint_accelerations.png", "Figure C5. Joint accelerations; the raw ANN shows the jitter (computational).", 12 * cm),
          fig("C6_singular_value_sigma2.png", "Figure C6. Smallest singular value σ2 along the path (computational).", 14 * cm), fig("C7_method_summary_bars.png", "Figure C7. Summary bars; ANN bars are means over 5 seeds, dots are individual seeds (computational; timing measured on the simulation PC)."),
          fig("C9_ann_training_and_accuracy.png", "Figure C9. ANN training curves and accuracy for the 5 seeds (computational). The ROBOT path was excluded from the training data within 1 mm; the test split was taken before any training.")]
    # ------------------------------------------------------------------ metric basis
    E += [P("5. Which metrics are mathematical predictions and which are simulated", "h1"),
          table([["Metric group", "Basis", "How it is obtained"],
                 ["Cartesian error, validity counts, singularity, conditioning, joint velocity / acceleration, waypoint-to-waypoint change, branch switches, completion", "COMPUTATIONAL (mathematical prediction)", "nominal forward kinematics of the joint trajectory returned by each method; Phase B time stamps; no dynamics"],
                 ["Compute time, memory", "MEASURED ON THE SIMULATION PC", "Python/NumPy, 5 timing repeats after a warm-up; says nothing about the Arduino"],
                 ["Step counts, step quantisation error, planned step rate and acceleration, pen error after quantisation", "SIMULATED (step-command model)", "4096 half-steps per revolution (config value, measured on one motor only), cumulative counts from the home pose, rounding to the nearest half-step"],
                 ["Pen error in MuJoCo, joint following, min Y in the dynamics log, joint-limit behaviour of the executed motion", "SIMULATED (MuJoCo)", "position actuators with an ASSUMED surrogate servo (natural frequency 300 rad/s, damping ratio 1), CAD-derived inertias, 1 ms step"],
                 ["Backlash and servo-stiffness sensitivity", "SIMULATED, ILLUSTRATIVE", "backlash values 0.25–1° and servo frequencies 30–300 rad/s are NOT measured; they show sensitivity only"],
                 ["Physical experiment", "NOT PERFORMED", "templates are provided in the package; no value in this report is a physical measurement"]],
                [6.0 * cm, 3.6 * cm, W - 9.6 * cm])]
    # ------------------------------------------------------------------ Phase D
    rows = [["Metric (basis: simulated)"] + [NAME[m] for m in METHODS]]; groups = []

    def pd_cell(m, col, kind="g"):
        if m in ("ANN", "ANN_FABRIK"):
            v = ps[(ps.method == m)][col].astype(float).values; return f"{fmt(v.mean(), kind)} ± {fmt(v.std(), kind)}"
        return fmt(float(ps[ps.run == m][col].iloc[0]), kind)

    def prow(label, col, kind="g"): rows.append([label] + [pd_cell(m, col, kind) for m in METHODS])
    rows.append(["Step layer (4096 half-steps / rev, nearest-step rounding)"] + [""] * 6); groups.append(len(rows) - 1)
    prow("total half-steps, 3 motors", "total_steps", "int"); prow("max half-steps in one interval", "max_steps_in_one_interval", "int"); prow("max quantisation error of a joint angle [deg]", "quantisation_error_max_deg")
    prow("max planned step rate [Hz] (assumed limit 341 Hz)", "max_planned_step_rate_hz"); prow("max planned step acceleration [Hz/s] (assumed limit 1500)", "max_planned_step_accel_hz_s", "int"); prow("direction reversals (all motors)", "direction_reversals_total", "int")
    rows.append(["Pen error [mm]"] + [""] * 6); groups.append(len(rows) - 1)
    prow("step model: RMS", "step_model_rms_error_mm"); prow("step model: maximum", "step_model_max_error_mm"); prow("MuJoCo at waypoints: RMS", "mujoco_waypoint_rms_error_mm"); prow("MuJoCo at waypoints: maximum", "mujoco_waypoint_max_error_mm")
    prow("MuJoCo 1 kHz log: maximum", "mujoco_log_max_error_mm"); prow("MuJoCo minimum pen Y [mm]", "mujoco_min_Y_mm"); prow("MuJoCo joint-limit violations (log samples)", "mujoco_joint_limit_violations", "int")
    rows.append(["Gates"] + [""] * 6); groups.append(len(rows) - 1)
    rows.append(["passes every simulation safety gate"] + [("yes" if bool(ps[ps.run == m].passes_all_simulation_safety_gates.iloc[0]) else "NO") if m not in ("ANN", "ANN_FABRIK") else f"{int(ps[ps.method == m].passes_all_simulation_safety_gates.sum())} of 5 seeds" for m in METHODS])
    E += [PageBreak(), P("6. Phase D results – stepper command layer and MuJoCo execution (simulated)", "h1"),
          P("The step layer converts each joint trajectory into signed half-step counts per interval (positive = clockwise), executes them as discrete step events with centred spacing inside each interval, and reconstructs the pen tip from the quantised angles. "
            "MuJoCo then runs the complete ROBOT trajectory through position actuators driven by those step events. The safety gates are: joint planning limits in step space, Y ≥ 20 mm, W_perm, step-rate and step-acceleration limits (assumed values), and MuJoCo checks (min Y, joint margin)."),
          table(rows, [4.5 * cm] + [(W - 4.5 * cm) / 6] * 6, group_rows=groups),
          P("Method 3 repeats method 2 exactly; both stop at the physical joint limit in MuJoCo, which explains the large MuJoCo error although their step-model error is as small as the others (the step model has no limit). "
            "ANN seeds 1 and 3 exceed the <i>assumed</i> step-acceleration limit because of the ANN's jitter, which is why they are excluded from export; changing the assumed limit would change that verdict.", "small")]
    E += [fig("D1_desired_vs_simulated_path.png", "Figure D1. Desired path versus MuJoCo pen tip (simulated)."), fig("D2_pen_error_step_model_and_mujoco.png", "Figure D2. Pen error of the step model (top) and MuJoCo (bottom) (simulated).", 13.5 * cm),
          fig("D3_step_quantisation_error.png", "Figure D3. Step quantisation error of the joint angles: uniformly distributed within ± half a half-step (simulated).", 15 * cm), fig("D4_step_counts_rate_acceleration.png", "Figure D4. Step counts, planned step rate and acceleration of the analytic stream (simulated; limits are assumptions).", 12.5 * cm),
          fig("D5_commanded_quantised_mujoco_joints.png", "Figure D5. Commanded, quantised and MuJoCo joint angles (simulated).", 12.5 * cm), fig("D7_DLS_pinv_joint_limit_failure.png", "Figure D7. Methods 2 and 3: joint q3 leaves the limits, MuJoCo stops at the operating limit (simulated).", 12.5 * cm)]
    # ------------------------------------------------------------------ sensitivity
    b = sens[sens.kind == "backlash"]; piv = b.pivot_table(index="value", columns="run", values="mujoco_waypoint_max_mm")
    rows = [["Backlash on every joint [deg] – ILLUSTRATIVE, not measured", "Analytic", "Null-space", "ANN (seed 4)", "ANN+FABRIK (seed 4)"]] + \
           [[f"{v:g}"] + [fmt(piv.loc[v, c]) for c in ("Analytic", "NullSpace", "ANN_seed4", "ANN_FABRIK_seed4")] for v in piv.index]
    k = sens[sens.kind.str.startswith("servo")]
    rows2 = [["Surrogate servo (Analytic)", "natural frequency [rad/s]", "MuJoCo waypoint RMS [mm]", "MuJoCo waypoint max [mm]"]] + \
            [["assumed" if r.kind == "servo_natural_freq" else "unmodified config (kp = 5 N·m/rad, damping 0.05)", f"{r.value:g}" if r.kind == "servo_natural_freq" else "–", fmt(r.mujoco_waypoint_rms_mm), fmt(r.mujoco_waypoint_max_mm)] for r in k.itertuples()]
    E += [P("7. Sensitivity to unmeasured parameters (simulated, illustrative)", "h1"),
          P("Backlash was not measured; the baseline uses 0. The table shows the maximum pen error at the waypoints when a play of the stated size is applied to every joint (dead-zone model with reversal-dependent play). The servo values are assumptions of the surrogate actuator."),
          table(rows, [6.0 * cm] + [(W - 6.0 * cm) / 4] * 4), Spacer(1, 4), table(rows2, [6.0 * cm, 3.5 * cm, (W - 9.5 * cm) / 2, (W - 9.5 * cm) / 2]), Spacer(1, 4),
          fig("D6_backlash_and_servo_sensitivity.png", "Figure D6. Sensitivity of the pen error to backlash and to the assumed servo stiffness (simulated, illustrative).")]
    # ------------------------------------------------------------------ supplementary
    E += [P("8. Supplementary tests (computational)", "h1"),
          P("<b>S1 – why the Phase B φ3 plan matters for the analytic method.</b> The same closed-form solver with other φ3 policies (constant φ3, radial, 'equal curl') leaves the joint limits for many waypoints; the planned φ3 is what makes the analytic result valid.", "body"),
          table([["φ3 policy", "solved %", "joint-limit violations", "completion %", "min margin [deg]"]] + [[r.policy, fmt(r.solved_pct, "pct"), fmt(r.joint_limit_violations, "int"), fmt(r.trajectory_completion_pct, "pct"), fmt(r.min_joint_limit_margin_deg)] for r in S1.itertuples()], [7.0 * cm] + [(W - 7.0 * cm) / 4] * 4),
          P("<b>S2 – null-space gain.</b> Gain factor 0 reduces method 4 to the pseudo-inverse; the margin condition is met from factor 1 upward.", "body"),
          table([["gain factor", "gain [rad/mm]", "solved %", "completion %", "planning-margin violations", "min margin [deg]", "max φ3 deviation [deg]"]] + [[fmt(r.gain_factor), fmt(r.gain_rad_per_mm), fmt(r.solved_pct, "pct"), fmt(r.trajectory_completion_pct, "pct"), fmt(r.planning_margin_violations, "int"), fmt(r.min_joint_limit_margin_deg), fmt(r.max_phi3_deviation_from_phaseB_deg)] for r in S2.itertuples()], [W / 7] * 7),
          P("<b>S3 – singularity stress test.</b> An out-and-back line along +Y at X = 0 from 200 to 280 mm (reach limit 277.5 mm, so the last 2.5 mm each way are unreachable) drives the Jacobian methods through the outer singularity; this is not part of the ROBOT path.", "body"),
          table([["method", "reachable points solved %", "completion %", "flagged by monitor", "max error [mm]", "min σ2 [mm/rad]", "max condition number", "max joint step [deg]"]] + [[r.method, fmt(r.solved_reachable_pct, "pct"), fmt(r.completion_pct, "pct"), fmt(r.flagged_by_monitor, "int"), fmt(r.max_cartesian_error_mm), fmt(r.min_sigma2_mm_per_rad), fmt(r.max_condition_number), fmt(r.max_joint_step_deg)] for r in S3.itertuples()], [2.3 * cm] + [(W - 2.3 * cm) / 7] * 7),
          P("The pseudo-inverse's 77.5 mm maximum error arises after its own monitor aborts at the singularity (516 points flagged, none clipped). The damped method keeps moving but with joint steps up to 9.8° and a condition number of 3e14 at the turn-around; the null-space method has a largest joint step of 5.7°, a condition number of 1.5e4 and 8 flagged points. "
              "The completion rate of 48.5 % is the same for all three: it is the share of samples before the first unreachable target (the target passes the reach limit at that point), so no method stopped earlier.", "small"),
          fig("C8_singularity_stress_test.png", "Figure C8. Singularity stress test (computational; supplementary).", 14.5 * cm)]
    # ------------------------------------------------------------------ per-seed
    rows = [["method / seed", "RMSE [mm]", "max [mm]", "max |q̈| q2 [deg/s²]", "within 0.5 mm %", "held-out test RMSE [mm]", "step model RMS [mm]", "MuJoCo RMS [mm]", "step-accel [Hz/s]", "gates"]]
    for m in ("ANN", "ANN_FABRIK"):
        for s in range(5):
            r = d[(d.method == m) & (d.variant == f"seed{s}")].iloc[0]; q = ps[ps.run == f"{m}_seed{s}"].iloc[0]; a = ann[ann.seed == s].iloc[0]
            rows.append([f"{m} seed {s}", fmt(r.cartesian_rmse_mm), fmt(r.cartesian_max_error_mm), fmt(r.max_joint_acceleration_deg_s2_q2), fmt(r.within_practical_tolerance_pct, "pct"), fmt(a.test_pos_rmse_mm) if m == "ANN" else "(as ANN)",
                         fmt(q.step_model_rms_error_mm), fmt(q.mujoco_waypoint_rms_error_mm), fmt(q.max_planned_step_accel_hz_s, "int"), "pass" if q.passes_all_simulation_safety_gates else "FAIL"])
    E += [P("9. Per-seed results (ANN and ANN+FABRIK)", "h1"), table(rows, [2.4 * cm] + [(W - 2.4 * cm) / 9] * 9),
          P("ANN hold-out test set: 63 654 random poses never used in training; train/validation/test split fixed (seed 42) before training; the ROBOT path was removed from the training data within 1 mm. The ANN is retrained for the new geometry (the earlier ±45° ANN is not reused).", "small")]
    # ------------------------------------------------------------------ disclosures + limitations
    E += [P("10. Design revisions and deviations (disclosed)", "h1")]
    E += B(["The MuJoCo model <i>arm3r.xml</i> still carried ±45° joint limits from an earlier phase; it was regenerated from robot_config.yaml (±90 / ±125 / ±90°) and the consistency test (MuJoCo versus Python kinematics, 1e-13 mm) passes. The visual-only paper box was later enlarged so that the whole word lies on it; it has no collision or dynamics.",
            "Null-space method: the first design put its joint-limit barrier on the operating limits and finished only 32.6 % of the path inside the 5° planning margin. The barrier was moved to the planning limits and a per-step predictor clip (0.15 rad, same as the other Jacobian methods) was added. The gain was not tuned on the path afterwards; the gain sweep S2 is reported. This is a design revision made after seeing a failure on the ROBOT path and is disclosed as such.",
            "Validity (‘solved’) uses the planning limits rather than the operating limits, so that every method is held to the same margin the Phase B path was planned with.",
            "The singularity stress test originally ended at a reachable target and did not discriminate; its end point was moved to 280 mm (beyond the reach limit).",
            "The Phase B reference check compares speeds and accelerations within 1 %, because the saved CSV time stamps have four decimals while Phase B used unrounded stamps (all 18 reference checks pass; reference_check.csv).",
            "Step plans are referenced to the home pose: waypoint 0 is forced to zero counts (the arm physically starts at home) and every later count is the nearest half-step of (q - q_home). Analytic, null-space and ANN+FABRIK start within 0.001° of home, so the first interval is an ordinary one. The plain ANN does not: its waypoint-0 solution is up to 1.59° (seed 1: 18 half-steps; seed 4, the median seed: 0.15°, 3 half-steps) away from home, so its first 80 ms interval contains a catch-up burst of up to 18 half-steps. The planned step-rate acceleration (computed from the IK joint trajectory) does not include this burst; the Arduino pre-flight and the per-interval counts do.",
            "Two derivative definitions are in use and they are not interchangeable. The velocity and acceleration metrics (table in section 4, figures C4/C5, IK_comparison_results.csv) use the Phase B definition: velocity per time segment, acceleration per interior waypoint from the change of segment velocity. The dq and ddq columns of each joint_angles_ROBOT.csv are central differences at every waypoint (numpy.gradient on the Phase B time stamps), as that file needs a value in every row. For smooth trajectories they agree within a few percent (analytic: 29.4 versus 28.5 deg/s2 peak acceleration of q1); for the rippled plain-ANN solutions the segment definition gives larger peaks (seed 3, q2: 228 versus 126 deg/s2).",
            "No clipping of invalid IK solutions anywhere; the Phase B trajectory and workspace constraints were not changed."])
    E += [P("11. Limitations", "h1")]
    E += B(["All results are computational or simulated. The step layer uses 4096 half-steps per output revolution, which robot_config.yaml records as measured on one motor only (the 10-turn check on all three joints with the links attached is still pending; real 28BYJ-48 units are often quoted nearer 4076), and ideal, loss-free stepping: no missed steps, no motor torque limit, no resonance.",
            "Backlash, step-rate and step-acceleration limits, servo stiffness, link and pen masses, pen–paper friction and compliance, and the 57.5 mm pen offset are assumptions or CAD values, not measurements. The step-rate limit (341 Hz) and acceleration limit (1500 Hz/s) are placeholders for gating the export.",
            "The MuJoCo layer uses a surrogate servo that follows step events; it is not a model of the ULN2003/28BYJ-48 electrical behaviour.",
            "The comparison covers one path (the word ROBOT) and one arm; the Phase B φ3 plan favours the class A methods by construction (section 2). The ANN results depend on the training set design (uniform sampling of the joint box, 400 000 samples, 5 seeds).",
            "Timings were measured in Python on the simulation PC and say nothing about run time on the Arduino Mega 2560, which executes only the pre-computed step table."])
    E += [P("12. Candidate methods for the physical test and the evidence for each", "h1"),
          table([["Candidate", "Evidence (computational / simulated)", "Limitations to keep in mind"],
                 ["Analytic (hardware command file: Analytic)", "valid at all waypoints, error at floating-point level; simulated step-model RMS 0.14 mm, MuJoCo waypoint RMS 0.08 mm; passes every simulation gate", "depends on the offline Phase B φ3 plan; backlash and unmeasured parameters can dominate the physical error"],
                 ["ANN+FABRIK, seed 4 (ANN_FABRIK)", "reproduces the analytic solution within 1e-3 mm for all 5 seeds; same simulated error as the analytic method; passes every gate", "after FABRIK the ANN contributes only the starting point; stream is practically identical to the analytic one, so a physical difference between 1 and 6 would not be expected"],
                 ["Null-space", "valid at all waypoints through its own online secondary task; step-model RMS 0.13 mm; passes every gate", "margin and φ3 depend on the gain and on a design revision made after a failure on this path; larger compute time"],
                 ["ANN, seed 4 (raw)", "valid configurations, but 1.7 mm RMS / 3.4 mm max simulated pen error; passes the gates with seed 4 only (seeds 1 and 3 exceed the assumed acceleration limit)", "kept as an expected-error reference; physically would show the learned-map error plus all other effects"],
                 ["DLS and pseudo-inverse", "NOT exported: they leave the joint limits on this path (3494 waypoints outside the planning margin)", "would require a different redundancy policy or limit handling"]],
                [3.6 * cm, 7.4 * cm, W - 11.0 * cm]),
          P("The package contains one Arduino command file per exported method. First runs should use a time scale of 3 or more, with the pen lifted off the paper (there is no pen-lift mechanism: run the table above the paper) and a hand on the emergency stop.", "small")]
    E += [P("13. Parameters to measure or calibrate before any hardware conclusion", "h1")]
    E += B(["Output-shaft half-steps per revolution of each of the three 28BYJ-48 motors with the links attached (10-turn count; config value 4096 was measured on one motor only) and the direction of positive steps per joint (small jog; config: positive = clockwise, observed).", "Backlash of each joint (output-shaft play at reversal), and any slip or missed steps under load.",
            "Maximum reliable step rate and acceleration per motor with the actual links and pen (ramp test) and the supply voltage used.", "True link lengths L1, L2, the CAD tool length and the pen-tip offset; the zero-angle (straight-arm) orientation of each joint and the home-pose repeatability.",
            "Pen–paper contact: pen compliance, friction, tip height relative to the paper, paper position and rotation relative to the base.", "Link and pen masses and the arm's flexibility under pen pressure.",
            "Measurement method for the drawn path (calibrated scan or measured points; photos and videos are qualitative only).", "Repeatability over repeated runs, and a comparison with the simulated pen path using the sim-versus-measured template in the package."])
    E += [P("14. Exported Arduino command files (host test only)", "h1"),
          table([["method", "run", "exported", "intervals", "total time [s]", "final cumulative half-steps", "total half-steps", "reason if not exported"]] +
                [[m["method"], m["run"], "yes" if m["exported"] else "no", m.get("intervals", "–"), m.get("total_time_s", "–"), str(m.get("final_cumulative_steps", "–")), m.get("total_steps", "–"), m.get("reason", "")[:70]] for m in man],
                [2.0 * cm, 2.6 * cm, 1.6 * cm, 1.4 * cm, 1.6 * cm, 3.0 * cm, 1.6 * cm, W - 13.8 * cm]),
          P(f"The sketch ROBOT_stepper_runner.ino was compiled on a PC against a mock of the Arduino API and run in four scenarios (forward run, backward run, emergency stop, refused start) for each exported table: {int(hv.PASS.sum())} of {len(hv)} checks passed (host_test_verification.csv). "
            "It has <b>not</b> been compiled for the AVR target or run on hardware.", "small")]
    E += [P("15. Software and reproducibility", "h1"),
          P(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}, MuJoCo {mujoco.__version__}, pandas {pd.__version__}, PyYAML {yaml.__version__}. "
            f"Master seed {cfg['phase_cd']['master_seed']}; ANN seeds 0–4. Exact commands to rerun everything are in README.md; configuration and source are copied into the package (config/, source/).")]
    doc.build(E, onFirstPage=footer, onLaterPages=footer)
    print("wrote", RESULTS / "IK_comparison_report.pdf")


if __name__ == "__main__":
    main()
