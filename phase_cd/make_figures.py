"""make_figures.py -- all Phase C / Phase D figures (PNG, 200 dpi) into results/phase_cd/figures/.

Colour = method (fixed order, never re-assigned); lines are 1.2 px; every multi-series panel has a legend; ANN panels show the median seed
(seed 4) unless stated. Basis of each figure is stated in its title: COMPUTATIONAL (mathematical evaluation of the joint trajectories),
SIMULATED (step-command model / MuJoCo with an assumed surrogate servo). No figure shows a physical measurement.
Run: python -m phase_cd.make_figures
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge

from . import stepper as ST
from .common import RESULTS, K, load_ref, seg_kinematics

warnings.filterwarnings("ignore")
FIG = RESULTS / "figures"; FIG.mkdir(parents=True, exist_ok=True)
PC = RESULTS / "phase_c"; PD = RESULTS / "phase_d"
COL = {"Analytic": "#257de0", "DLS_adaptive": "#f47230", "Pseudoinverse": "#00b894", "NullSpace": "#f2a600", "ANN": "#ee7fac", "ANN_FABRIK": "#008a17"}
LS = {"Analytic": "-", "DLS_adaptive": "-", "Pseudoinverse": (0, (4, 3)), "NullSpace": "-", "ANN": "-", "ANN_FABRIK": (0, (1, 2))}
LAB = {"Analytic": "Analytic", "DLS_adaptive": "DLS (adaptive)", "Pseudoinverse": "Pseudoinverse", "NullSpace": "Null-space", "ANN": "ANN (seed 4)", "ANN_FABRIK": "ANN+FABRIK (seed 4)"}
INK, GRID, SURF = "#2b2b2b", "#e3e3e3", "#ffffff"
MED = 4
BASIS_C = "COMPUTATIONAL (joint trajectories evaluated mathematically; nothing measured on the arm)"
BASIS_D = "SIMULATED (step model / MuJoCo with an assumed surrogate servo; nothing measured on the arm)"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9a9a9a", "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.2,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "normal"})


def save(fig, name, basis):
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())      # place the basis note below everything else
    fig.text(bb.x0 / fig.get_figwidth(), (bb.y0 - 0.1) / fig.get_figheight(), basis, fontsize=6.5, color="#666666", ha="left", va="top")
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor=SURF); plt.close(fig); print("  wrote", name)


def key(m): return f"{m}_seed{MED}" if m in ("ANN", "ANN_FABRIK") else m


def load_all():
    ref = load_ref(); sol = np.load(PC / "solutions_all.npz")
    S = {m: sol[key(m)] for m in COL}
    return ref, sol, S


def legend_methods(ax, methods, **kw):
    ax.legend(handles=[Line2D([0], [0], color=COL[m], ls=LS[m], lw=1.6, label=LAB[m]) for m in methods], **kw)


# ----------------------------------------------------------------------------------------------- Phase C
def c1(ref, S):
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    rmin, rmax, my = ref.region.r_min, ref.region.r_max, ref.m_y
    th = np.linspace(0, np.pi, 400)
    # W_perm: upper half-plane Y>=my between the two circles
    xo, yo = rmax * np.cos(th), rmax * np.sin(th); xi, yi = rmin * np.cos(th), rmin * np.sin(th)
    ax.fill(np.r_[xo, xi[::-1]], np.r_[yo, yi[::-1]], color="#eef3fa", zorder=0, label="_nolegend_")
    ax.fill_between([-rmax, rmax], [0, 0], [my, my], color="#ffffff", zorder=1)
    ax.plot(xo, yo, color="#9a9a9a", lw=0.8); ax.plot(xi, yi, color="#9a9a9a", lw=0.8)
    ax.axhline(my, color="#c0392b", lw=0.9, ls=(0, (5, 3)))
    ax.axhline(0, color="#555555", lw=0.8); ax.axvline(0, color="#555555", lw=0.8)
    P = ref.P; seg = np.array(ref.seg)
    letters = np.isin(seg, ["R", "O1", "B", "O2", "T"]); links = np.char.startswith(seg.astype(str), "link"); appr = seg == "approach"
    for mask, c, ls_, lw in ((appr, "#9a9a9a", (0, (2, 2)), 0.9), (links, "#9a9a9a", "-", 0.9), (letters, "#257de0", "-", 1.6)):
        pts = P.copy(); pts[~mask] = np.nan
        ax.plot(pts[:, 0], pts[:, 1], color=c, ls=ls_, lw=lw)
    ax.plot(*P[0], "o", color=INK, ms=4); ax.annotate("path start = home pen position", P[0], xytext=(P[0, 0] + 6, P[0, 1] + 14), fontsize=7)
    q_home = ref.q_home; pts = K.joint_points(q_home, ref.L)
    ax.plot(pts[:, 0], pts[:, 1], "o-", color="#bbbbbb", lw=2.2, ms=4, zorder=2)
    ax.text(rmax - 6, my + 4, "Y = m_y = 20 mm", color="#c0392b", fontsize=7, ha="right")
    ax.text(2, 6, "Quadrants III / IV (forbidden)", fontsize=7, color="#555555", ha="left")
    ax.set_aspect("equal"); ax.set_xlim(-rmax - 8, rmax + 8); ax.set_ylim(-30, rmax + 10)
    ax.set_xlabel("X [mm]"); ax.set_ylabel("Y [mm]")
    ax.set_title("Permitted workspace W_perm and the ROBOT pen path (same path for all six methods)")
    ax.legend(handles=[Line2D([0], [0], color="#257de0", lw=1.6, label="letter strokes (R, O, B, O, T)"), Line2D([0], [0], color="#9a9a9a", lw=1.2, label="connecting links (no pen lift)"),
                       Line2D([0], [0], color="#9a9a9a", lw=1.2, ls=(0, (2, 2)), label="approach from home"), Line2D([0], [0], color="#bbbbbb", lw=2.2, marker="o", ms=4, label="home pose (-45,-45,-45) deg"),
                       Line2D([0], [0], color="#c0392b", lw=1, ls=(0, (5, 3)), label="Y = 20 mm limit")], loc="upper right", fontsize=7)
    save(fig, "C1_workspace_and_ROBOT_path.png", BASIS_C)


def c2(ref, sol, S):
    fig, ax = plt.subplots(figsize=(8, 4.2)); t = ref.t
    e = {m: np.linalg.norm(K.fk(S[m], ref.L) - ref.P, axis=1) for m in COL}
    ann_all = np.stack([np.linalg.norm(K.fk(sol[f"ANN_seed{s}"], ref.L) - ref.P, axis=1) for s in range(5)])
    ax.fill_between(t, np.maximum(ann_all.min(0), 1e-15), ann_all.max(0), color=COL["ANN"], alpha=0.18, lw=0)
    for m in COL: ax.semilogy(t, np.maximum(e[m], 1e-15), color=COL[m], ls=LS[m], lw=1.1, label=LAB[m])
    ax.axhline(1e-3, color="#666666", lw=0.8, ls=(0, (3, 3))); ax.text(t[-1], 1.3e-3, "strict tolerance 1e-3 mm", ha="right", fontsize=7, color="#555555")
    ax.set_ylim(1e-15, 30); ax.set_xlabel("time [s]"); ax.set_ylabel("Cartesian error of the IK solution [mm]")
    ax.set_title("Cartesian error along the ROBOT path (shaded: min-max over the 5 ANN seeds)")
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save(fig, "C2_cartesian_error_vs_time.png", BASIS_C)


def jplot(ref, S, quantity, name, ylab, title, limits=False):
    fig, axs = plt.subplots(3, 1, figsize=(8, 7.4), sharex=True); t = ref.t
    for j in range(3):
        ax = axs[j]
        for m in COL:
            q = S[m]
            if quantity == "angle": y, tt = np.rad2deg(q[:, j]), t
            else:
                qd, qdd = seg_kinematics(q, t)
                if quantity == "vel": y, tt = np.rad2deg(qd[:, j]), 0.5 * (t[1:] + t[:-1])
                else: y, tt = np.rad2deg(qdd[:, j]), t[1:-1]
            ax.plot(tt, y, color=COL[m], ls=LS[m], lw=1.0)
        if limits:
            for v, c, lab in ((np.rad2deg(ref.qmax[j]), "#555555", "operating limit"), (np.rad2deg(ref.qmin[j]), "#555555", None),
                              (np.rad2deg(ref.qmax_plan[j]), "#c0392b", "planning limit (5 deg inside)"), (np.rad2deg(ref.qmin_plan[j]), "#c0392b", None)):
                ax.axhline(v, color=c, lw=0.8, ls=(0, (4, 3)))
        ax.set_ylabel(f"{ylab}{j + 1}")
    axs[-1].set_xlabel("time [s]")
    handles = [Line2D([0], [0], color=COL[m], ls=LS[m], lw=1.6, label=LAB[m]) for m in COL]
    if limits: handles += [Line2D([0], [0], color="#555555", lw=1, ls=(0, (4, 3)), label="operating limit"), Line2D([0], [0], color="#c0392b", lw=1, ls=(0, (4, 3)), label="planning limit")]
    axs[0].set_title(title); axs[-1].legend(handles=handles, ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    save(fig, name, BASIS_C)


def c6(ref, S):
    fig, ax = plt.subplots(figsize=(8, 4)); t = ref.t
    for m in COL:
        _, s2 = K.singular_values(K.jacobian(S[m], ref.L)); ax.plot(t, s2, color=COL[m], ls=LS[m], lw=1.0)
    ax.axhline(ref.cfg["ik_comparison"]["singular_sigma2_mm_per_rad"], color="#c0392b", lw=0.9, ls=(0, (4, 3)))
    ax.axhline(ref.thr_near, color="#555555", lw=0.9, ls=(0, (4, 3)))
    ax.text(t[-1], ref.thr_near + 2, f"near-singular threshold {ref.thr_near:g} mm/rad", ha="right", fontsize=7, color="#555555")
    ax.text(t[-1], ref.cfg["ik_comparison"]["singular_sigma2_mm_per_rad"] + 2, "singular threshold 1 mm/rad", ha="right", fontsize=7, color="#c0392b")
    ax.set_ylim(0, None); ax.set_xlabel("time [s]"); ax.set_ylabel("smallest singular value of the 2x3 Jacobian [mm/rad]")
    ax.set_title("Manipulability margin sigma2 along the path (all methods stay far from the singular set)")
    legend_methods(ax, list(COL), ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save(fig, "C6_singular_value_sigma2.png", BASIS_C)


def c7(ref):
    d = pd.read_csv(PC / "IK_comparison_results.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
    order = ["Analytic", "DLS_adaptive", "Pseudoinverse", "NullSpace", "ANN", "ANN_FABRIK"]
    x = np.arange(len(order)); w = 0.62
    # (a) RMSE log
    ax = axs[0]
    for i, m in enumerate(order):
        v = d[(d.method == m) & ~d.variant.astype(str).str.contains("over") & (d.variant.astype(str).str.startswith("seed") if m.startswith("ANN") else True)].cartesian_rmse_mm.values
        v = np.maximum(v, 1e-14); mean = v.mean()
        ax.bar(i, mean, w, color=COL[m], alpha=0.9); 
        if len(v) > 1: ax.plot(np.full(len(v), i), v, "o", ms=3, color=INK, alpha=0.7)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([LAB[m].replace(" (seed 4)", "") for m in order], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Cartesian RMSE [mm]"); ax.set_title("(a) IK accuracy (dots: 5 ANN seeds)")
    # (b) invalid waypoints
    ax = axs[1]
    for i, m in enumerate(order):
        r = d[(d.method == m) & (d.variant.astype(str).str.startswith("seed") if m.startswith("ANN") else True)]
        v = r.planning_margin_violations.values.astype(float); ax.bar(i, v.mean(), w, color=COL[m], alpha=0.9)
        if len(v) > 1: ax.plot(np.full(len(v), i), v, "o", ms=3, color=INK, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels([LAB[m].replace(" (seed 4)", "") for m in order], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("waypoints outside the planning limits"); ax.set_title("(b) joint-limit / margin violations")
    # (c) compute time
    ax = axs[2]
    for i, m in enumerate(order):
        r = d[(d.method == m) & (d.variant.astype(str).str.startswith("seed") if m.startswith("ANN") else True)]
        v = r.compute_time_us_per_waypoint.values.astype(float); ax.bar(i, v.mean(), w, color=COL[m], alpha=0.9)
        if len(v) > 1: ax.plot(np.full(len(v), i), v, "o", ms=3, color=INK, alpha=0.7)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([LAB[m].replace(" (seed 4)", "") for m in order], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("compute time [us per waypoint]"); ax.set_title("(c) per-point time (Python/NumPy, this PC)")
    fig.suptitle("Six IK methods on the same ROBOT path - summary metrics (ANN bars: mean over 5 seeds)", y=1.02, fontsize=10)
    fig.tight_layout(); save(fig, "C7_method_summary_bars.png", BASIS_C + "; timing measured on the simulation PC, not on the Arduino")


def c8():
    st = np.load(PC / "stress_test.npz"); y = st["y"]; i = np.arange(len(y)); fig, axs = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    for m in ("DLS_adaptive", "Pseudoinverse", "NullSpace"):
        axs[0].semilogy(i, np.maximum(st[m + "_err"], 1e-6), color=COL[m], ls=LS[m], lw=1.1)
        axs[1].semilogy(i, np.maximum(st[m + "_s2"], 1e-3), color=COL[m], ls=LS[m], lw=1.1)
    ax = axs[0]; ax.axvline(500, color="#888888", lw=0.7); ax.set_ylabel("position error [mm]")
    ax.set_title("Singularity stress test: out-and-back line along +Y from 200 to 280 mm at X = 0 (reach limit 277.5 mm)")
    ax.text(505, 2e-6 * 3, "turn-around at Y = 280 mm\n(last 2.5 mm unreachable)", fontsize=7)
    ax = axs[1]; ax.axvline(500, color="#888888", lw=0.7); ax.axhline(1, color="#c0392b", lw=0.8, ls=(0, (4, 3))); ax.set_ylabel("sigma2 [mm/rad]"); ax.set_xlabel("sample index (0.16 mm steps, out then back)")
    legend_methods(axs[1], ["DLS_adaptive", "Pseudoinverse", "NullSpace"], fontsize=7, loc="lower left")
    save(fig, "C8_singularity_stress_test.png", BASIS_C + "; supplementary test, not on the ROBOT path")


def c9():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7))
    cs = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for s in range(5):
        h = json.load(open(PC / "ann_models" / f"ann_seed{s}_history.json"))
        axs[0].semilogy(h["loss"], color=cs[s], lw=1.0, label=f"seed {s}"); axs[0].semilogy(h["val_loss"], color=cs[s], lw=1.0, ls=(0, (1, 2)))
    axs[0].set_xlabel("epoch"); axs[0].set_ylabel("MSE (scaled outputs)"); axs[0].set_title("(a) training (solid) / validation (dotted) loss")
    axs[0].legend(fontsize=7, ncol=2)
    t = pd.read_csv(PC / "ann_training_summary.csv"); c = [x for x in t.columns]
    rm = [json.load(open(PC / "ann_models" / f"ann_seed{s}_history.json"))["test_pos_err_rmse_mm"] for s in range(5)]
    path = pd.read_csv(PC / "IK_comparison_results.csv"); path = path[(path.method == "ANN") & path.variant.astype(str).str.startswith("seed")].cartesian_rmse_mm.values
    x = np.arange(5); axs[1].bar(x - 0.2, rm, 0.38, color="#9aa7b8", label="hold-out test set (random poses)"); axs[1].bar(x + 0.2, path, 0.38, color=COL["ANN"], label="ROBOT path (never in training)")
    axs[1].set_xticks(x); axs[1].set_xticklabels([f"seed {s}" for s in range(5)]); axs[1].set_ylabel("position RMSE of the raw ANN [mm]"); axs[1].set_title("(b) ANN accuracy per seed"); axs[1].set_ylim(0, 3.0); axs[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout(); save(fig, "C9_ann_training_and_accuracy.png", BASIS_C + "; ANN trained on this PC (NumPy), 5 independent seeds")


# ----------------------------------------------------------------------------------------------- Phase D
def run_dir(m): return PD / key(m)


def rd(m, f): return pd.read_csv(run_dir(m) / f)


def d1(ref):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.0)); cases = ["Analytic", "ANN", "DLS_adaptive"]
    for ax, m in zip(axs, cases):
        pp = rd(m, "pen_path_ROBOT.csv"); ax.plot(pp.desired_x_mm, pp.desired_y_mm, color="#b5b5b5", lw=3.0, solid_capstyle="round", label="desired (Phase B)")
        ax.plot(pp.simulated_x_mm, pp.simulated_y_mm, color=COL[m], lw=0.9, label="MuJoCo pen tip")
        ax.axhline(ref.m_y, color="#c0392b", lw=0.8, ls=(0, (4, 3))); ax.set_aspect("equal"); ax.set_xlabel("X [mm]")
        e = pp.cartesian_error_mm; ax.set_title(f"{LAB[m]}\nwaypoint RMS {np.sqrt((e**2).mean()):.2f} mm, max {e.max():.2f} mm", fontsize=9); ax.legend(fontsize=7, loc="lower right")
    axs[0].set_ylabel("Y [mm]"); fig.suptitle("Desired vs MuJoCo-simulated pen path (open loop, step-quantised commands)", y=1.02, fontsize=10)
    fig.tight_layout(); save(fig, "D1_desired_vs_simulated_path.png", BASIS_D)


def d2(ref):
    fig, axs = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True); t = ref.t
    for m in ("Analytic", "NullSpace", "ANN", "ANN_FABRIK", "DLS_adaptive"):
        axs[0].plot(t, rd(m, "pen_path_ROBOT_stepmodel.csv").cartesian_error_mm, color=COL[m], ls=LS[m], lw=0.9)
        axs[1].plot(t, rd(m, "pen_path_ROBOT.csv").cartesian_error_mm, color=COL[m], ls=LS[m], lw=0.9)
    axs[0].set_ylabel("pen error, step model [mm]"); axs[1].set_ylabel("pen error, MuJoCo [mm]"); axs[1].set_xlabel("time [s]")
    axs[0].set_title("Cartesian error of the pen tip after joint-angle quantisation (top) and in MuJoCo (bottom)")
    axs[1].set_yscale("symlog", linthresh=1); axs[0].set_yscale("symlog", linthresh=1)
    legend_methods(axs[1], ["Analytic", "NullSpace", "ANN", "ANN_FABRIK", "DLS_adaptive"], ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "D2_pen_error_step_model_and_mujoco.png", BASIS_D)


def d3(ref):
    fig, axs = plt.subplots(3, 2, figsize=(10, 6.6), gridspec_kw={"width_ratios": [2.2, 1]}); t = ref.t; half = 0.5 * 360 / 4096
    a = rd("Analytic", "joint_angles_ROBOT_simulated.csv"); b = rd("ANN", "joint_angles_ROBOT_simulated.csv"); w = (t >= 20) & (t <= 25)
    for j in range(3):
        ea, eb = a[f"q{j+1}_quantisation_error_deg"].values, b[f"q{j+1}_quantisation_error_deg"].values
        ax = axs[j, 0]; ax.plot(t[w], ea[w], color=COL["Analytic"], lw=0.9, marker=".", ms=3, label="Analytic"); ax.plot(t[w], eb[w], color=COL["ANN"], lw=0.9, marker=".", ms=3, label="ANN (seed 4)")
        for v in (half, -half): ax.axhline(v, color="#555555", lw=0.8, ls=(0, (4, 3)))
        ax.set_ylim(-0.06, 0.06); ax.set_ylabel(f"q{j+1} error [deg]")
        ax = axs[j, 1]; bins = np.linspace(-0.06, 0.06, 49)
        ax.hist(ea[1:], bins=bins, color=COL["Analytic"], alpha=0.75, density=True); ax.hist(eb[1:], bins=bins, histtype="step", color=COL["ANN"], lw=1.2, density=True)
        for v in (half, -half): ax.axvline(v, color="#555555", lw=0.8, ls=(0, (4, 3)))
        ax.set_yticks([]); ax.set_xlabel("quantisation error [deg]" if j == 2 else "")
    axs[0, 0].set_title("Step quantisation error (quantised minus commanded): 20-25 s excerpt (left), whole path (right); dashes = +/- half a half-step", loc="left", fontsize=9)
    axs[0, 0].legend(fontsize=7, ncol=2, loc="lower left"); axs[2, 0].set_xlabel("time [s]")
    fig.text(0.5, -0.005, "Home-pose row excluded from the histograms: the ANN's first commanded point is up to 0.15 deg away from the home pose, the step plan starts exactly at home.", fontsize=6.5, color="#666666", ha="center")
    fig.tight_layout(); save(fig, "D3_step_quantisation_error.png", BASIS_D)


def d4(ref):
    fig, axs = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True); t = ref.t; delta = 360 / 4096; cfg = ref.cfg["stepper_sim"]
    ms = rd("Analytic", "motor_steps_ROBOT.csv"); ja = rd("Analytic", "joint_angles_ROBOT.csv"); cj = ["#257de0", "#f47230", "#00b894"]
    for j in range(3):
        axs[0].plot(t, ms[f"motor{j+1}_cumulative_steps"], color=cj[j], lw=1.0, label=f"motor {j+1}")
        rate = np.abs(ja[f"dq{j+1}_deg_s"]) / delta; axs[1].plot(t, rate, color=cj[j], lw=0.9)
        acc = np.abs(ja[f"ddq{j+1}_deg_s2"]) / delta; axs[2].plot(t, acc, color=cj[j], lw=0.9)
    axs[1].axhline(cfg["max_step_rate_hz"], color="#c0392b", lw=0.9, ls=(0, (4, 3))); axs[2].axhline(cfg["max_step_accel_hz_s"], color="#c0392b", lw=0.9, ls=(0, (4, 3)))
    axs[1].text(t[-1], cfg["max_step_rate_hz"] * 0.93, "ASSUMED limit 341 Hz", ha="right", fontsize=7, color="#c0392b"); axs[2].text(t[-1], cfg["max_step_accel_hz_s"] * 0.9, "ASSUMED limit 1500 Hz/s", ha="right", fontsize=7, color="#c0392b")
    axs[0].set_ylabel("cumulative half-steps\nfrom home"); axs[1].set_ylabel("planned step rate [Hz]"); axs[2].set_ylabel("planned step acceleration [Hz/s]"); axs[2].set_xlabel("time [s]")
    axs[0].set_title("Analytic command stream: cumulative steps, planned step rate and acceleration (assumed limits, not measured)"); axs[0].legend(ncol=3, fontsize=7, loc="upper right")
    save(fig, "D4_step_counts_rate_acceleration.png", BASIS_D)


def d5(ref):
    z = np.load(PD / "Analytic" / "mujoco_log_1kHz.npz"); t0, t1 = 20.0, 23.0; sel = (z["t"] >= t0) & (z["t"] <= t1)
    ja = rd("Analytic", "joint_angles_ROBOT_simulated.csv"); w = (ref.t >= t0) & (ref.t <= t1)
    fig, axs = plt.subplots(3, 1, figsize=(8, 6.8), sharex=True)
    for j in range(3):
        ax = axs[j]
        ax.plot(ref.t[w], ja[f"q{j+1}_commanded_deg"][w], color="#9a9a9a", lw=3.0, solid_capstyle="round", label="commanded (IK)")
        ax.step(ref.t[w], ja[f"q{j+1}_quantised_deg"][w], where="post", color=COL["Analytic"], lw=1.0, label="step-quantised")
        ax.plot(z["t"][sel], z["q_deg"][sel, j], color="#008a17", lw=0.9, ls=(0, (1, 1.5)), label="MuJoCo joint angle"); ax.set_ylabel(f"q{j+1} [deg]")
    axs[0].legend(ncol=3, fontsize=7, loc="upper right"); axs[-1].set_xlabel("time [s]"); axs[0].set_title(f"Analytic, {t0:.0f}-{t1:.0f} s: commanded vs quantised vs simulated joint angles")
    save(fig, "D5_commanded_quantised_mujoco_joints.png", BASIS_D)


def d6():
    s = pd.read_csv(PD / "phase_d_sensitivity.csv"); fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    b = s[s.kind == "backlash"]; mm = {"Analytic": "Analytic", "NullSpace": "NullSpace", "ANN_seed4": "ANN", "ANN_FABRIK_seed4": "ANN_FABRIK"}
    for r, m in mm.items():
        d = b[b.run == r]; axs[0].plot(d.value, d.mujoco_waypoint_max_mm, "o-", color=COL[m], ls=LS[m] if m != "ANN_FABRIK" else (0, (1, 2)), ms=4, lw=1.2)
    axs[0].set_xlabel("backlash applied to every joint [deg]  (ILLUSTRATIVE, not measured)"); axs[0].set_ylabel("max pen error at waypoints [mm]"); axs[0].set_title("(a) open-loop sensitivity to joint backlash")
    legend_methods(axs[0], list(mm.values()), fontsize=7)
    k = s[s.kind.str.startswith("servo")]; lab = [f"{v:g}" if kd == "servo_natural_freq" else "config\nkp=5" for v, kd in zip(k.value, k.kind)]
    axs[1].bar(np.arange(len(k)) - 0.2, k.mujoco_waypoint_rms_mm, 0.38, color="#257de0", label="RMS"); axs[1].bar(np.arange(len(k)) + 0.2, k.mujoco_waypoint_max_mm, 0.38, color="#f47230", label="max")
    axs[1].set_xticks(np.arange(len(k))); axs[1].set_xticklabels(lab); axs[1].set_xlabel("surrogate servo natural frequency [rad/s] (ASSUMED)"); axs[1].set_ylabel("pen error at waypoints [mm]")
    axs[1].set_title("(b) sensitivity to the assumed servo stiffness (Analytic)"); axs[1].legend(fontsize=7)
    fig.tight_layout(); save(fig, "D6_backlash_and_servo_sensitivity.png", BASIS_D)


def d7(ref):
    fig, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True); t = ref.t; ja = rd("DLS_adaptive", "joint_angles_ROBOT_simulated.csv")
    for j in range(3):
        ax = axs[j]; ax.plot(t, ja[f"q{j+1}_commanded_deg"], color=COL["DLS_adaptive"], lw=1.0, label="commanded by DLS / pseudoinverse (identical on this path)")
        ax.plot(t, ja[f"q{j+1}_mujoco_deg"], color=INK, lw=0.8, ls=(0, (2, 2)), label="MuJoCo joint angle (stops at the operating limit)")
        ax.axhline(np.rad2deg(ref.qmax[j]), color="#555555", lw=0.8, ls=(0, (4, 3))); ax.axhline(np.rad2deg(ref.qmin[j]), color="#555555", lw=0.8, ls=(0, (4, 3)))
        ax.axhline(np.rad2deg(ref.qmax_plan[j]), color="#c0392b", lw=0.8, ls=(0, (4, 3))); ax.axhline(np.rad2deg(ref.qmin_plan[j]), color="#c0392b", lw=0.8, ls=(0, (4, 3))); ax.set_ylabel(f"q{j+1} [deg]")
    axs[1].legend(fontsize=7, loc="upper right"); axs[-1].set_xlabel("time [s]")
    axs[0].set_title("DLS / pseudoinverse: the continuation leaves the joint limits (grey = operating, red = planning limits)")
    save(fig, "D7_DLS_pinv_joint_limit_failure.png", BASIS_D)


def main():
    ref, sol, S = load_all(); print("Phase C figures")
    c1(ref, S); c2(ref, sol, S)
    jplot(ref, S, "angle", "C3_joint_angles.png", "q", "Joint angles q1..q3 of the six methods (grey/red dashes: operating / planning limits)", limits=True)
    jplot(ref, S, "vel", "C4_joint_velocities.png", "dq", "Joint velocities [deg/s] of the six methods (per Phase B segment)")
    jplot(ref, S, "acc", "C5_joint_accelerations.png", "ddq", "Joint accelerations [deg/s^2] of the six methods (per interior waypoint)")
    c6(ref, S); c7(ref); c8(); c9()
    print("Phase D figures"); d1(ref); d2(ref); d3(ref); d4(ref); d5(ref); d6(); d7(ref)


if __name__ == "__main__":
    main()
