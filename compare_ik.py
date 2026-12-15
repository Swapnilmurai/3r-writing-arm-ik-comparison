"""LEGACY (version 1b: CAD clearance limits, polar policy). Superseded by workspace45.py under the master prompt
(every joint in [-45, 45] deg, equal-curl policy). Kept for reference; results moved to results/legacy_cad_limits_polar/.
Rerunning it now reads the +/-45 deg config and the polar policy.

compare_ik.py -- Step 4a: IK comparison on the placed ROBOT path (analytic, DLS, FABRIK).

Identical conditions for every method: same robot model and link lengths (nominal config), same joint limits
(elbow-down branch, q2 <= 0), same Cartesian path (results/trajectory/robot_word_placed_mm.csv), same pose
task (theta_d = atan2(y, x)), same initial configuration (home pose from the config), same forward kinematics
for evaluation, same machine and Python process. ANN and ANN+FABRIK are added in step 4b.

These are NUMERICAL IK results (commanded joint angles evaluated with the nominal model). They are not
simulated tracking (step 5) and not physical measurements (step 6).

Metrics: position error (mean, MSE, RMSE, max), tool-angle error, % solved, % within the certified margin m,
joint-limit violations, iterations, wall time (5 repeats, mean +/- SD), joint difference from the closed form,
joint-space continuity (max step, jumps > 1 deg) and smoothness, joint velocity/acceleration at a constant
pen speed. Equal-budget study: error vs iteration budget, warm start (along the path) and cold start (from
the home pose, every 10th waypoint).

Run:  python compare_ik.py            (about 2-4 min)
Out:  results/ik_compare/  metrics.json, table_main.csv, budget.csv, joints_<method>.csv, *.png
"""
import csv
import json
from pathlib import Path

import numpy as np

from arm_model import Arm3R
from ik_methods import DLSSolver, FABRIKSolver, analytic_ik, fk_pose, time_call, wrap

HERE = Path(__file__).parent
OUT = HERE / "results" / "ik_compare"
PEN_SPEED_MM_S = 10.0           # nominal constant pen speed used only to express joint rates
JUMP_DEG = 1.0
TOL_POS, TOL_TH = 1e-2, 1e-4


def load_path():
    d = np.genfromtxt(HERE / "results" / "trajectory" / "robot_word_placed_mm.csv", delimiter=",", names=True,
                      dtype=None, encoding="utf-8")
    return np.stack([d["x_mm"], d["y_mm"]], axis=1), np.asarray(d["s_mm"], float)


def analytic_per_point(P, L):
    """Closed form called one waypoint at a time (same calling pattern as the iterative solvers)."""
    Q = np.zeros((len(P), 3))
    for i in range(len(P)):
        Q[i] = analytic_ik(P[i:i + 1], L)[0][0]
    return Q


def evaluate(name, Q, P, s, L, lo, hi, q_ref, m_margin, its=None, times=None):
    p, th = fk_pose(Q, L)
    th_d = np.arctan2(P[:, 1], P[:, 0])
    e = np.linalg.norm(p - P, axis=1)
    et = np.abs(wrap(th - th_d))
    lim_ok = np.all((Q >= lo - 1e-12) & (Q <= hi + 1e-12), axis=1)
    solved = (e < TOL_POS) & (et < TOL_TH) & lim_ok
    dq = wrap(np.diff(Q, axis=0))
    dt = np.maximum(np.diff(s), 1e-12) / PEN_SPEED_MM_S
    qd = dq / dt[:, None]
    qdd = np.diff(qd, axis=0) / dt[1:, None]
    r = {
        "method": name,
        "pos_err_mean_mm": float(e.mean()), "pos_mse_mm2": float((e**2).mean()),
        "pos_rmse_mm": float(np.sqrt((e**2).mean())), "pos_err_max_mm": float(e.max()),
        "theta_err_max_rad": float(et.max()),
        "solved_pct": float(100 * solved.mean()), "within_margin_m_pct": float(100 * (e < m_margin).mean()),
        "joint_limit_violations": int((~lim_ok).sum()),
        "max_joint_diff_from_closed_form_deg": float(np.rad2deg(np.abs(wrap(Q - q_ref)).max())),
        "max_joint_step_deg": float(np.rad2deg(np.abs(dq).max())),
        "jumps_over_1deg": int((np.abs(dq) > np.deg2rad(JUMP_DEG)).any(axis=1).sum()),
        "smoothness_sum_sq_2nd_diff_rad2": float((np.diff(Q, 2, axis=0)**2).sum()),
        "max_joint_vel_deg_s": float(np.rad2deg(np.abs(qd).max())),
        "rms_joint_acc_deg_s2": float(np.rad2deg(np.sqrt((qdd**2).mean()))),
    }
    if its is not None:
        r.update({"iters_mean": float(its.mean()), "iters_median": float(np.median(its)), "iters_max": int(its.max()),
                  "iters_total": int(its.sum())})
    if times is not None:
        r.update({"time_path_ms_mean": 1e3 * times[0], "time_path_ms_sd": 1e3 * times[1],
                  "time_per_point_us": 1e6 * times[0] / len(P)})
    return r, e


def budget_study(P, L, lo, hi, q_home, budgets, stride=10):
    rows = []
    sub = P[::stride]
    for k in budgets:
        for mode in ("warm", "cold"):
            for Solver in (DLSSolver, FABRIKSolver):
                sv = Solver(L, lo, hi)
                if mode == "warm":
                    Q, its, ok = sv.solve_path(P, q_home, k)
                    target = P
                else:
                    Q = np.zeros((len(sub), 3)); ok = np.zeros(len(sub), bool)
                    sv.solve_path(sub[:1], q_home, k)                     # sets the budget
                    th = np.arctan2(sub[:, 1], sub[:, 0])
                    for i in range(len(sub)):
                        Q[i], _, ok[i] = sv.solve_point(sub[i], th[i], q_home)
                    target = sub
                e = np.linalg.norm(fk_pose(Q, L)[0] - target, axis=1)
                rows.append({"budget": k, "start": mode, "method": sv.name, "n_points": len(target),
                             "rmse_mm": float(np.sqrt((e**2).mean())), "max_mm": float(e.max()),
                             "converged_pct": float(100 * ok.mean())})
                print(f"  budget {k:3d} {mode:4s} {sv.name:6s} RMSE {rows[-1]['rmse_mm']:.3e} mm  "
                      f"max {rows[-1]['max_mm']:.3e} mm  converged {rows[-1]['converged_pct']:.1f}%")
    return rows


def main():
    arm = Arm3R()
    L = np.asarray(arm.L, float)
    lo, hi = arm.q_min.copy(), arm.q_max.copy()
    hi[1] = min(hi[1], 0.0)                                         # elbow-down branch for every method
    q_home = arm.q_home.copy()
    placement = json.loads((HERE / "results" / "placement" / "placement.json").read_text())
    m_margin = placement["robust"]["margin_m_mm"]
    P, s = load_path()
    print(f"path: {len(P)} waypoints, {s[-1]:.1f} mm;  margin m = {m_margin} mm;  start pose (deg) {np.rad2deg(q_home)}")

    t_batch = time_call(lambda: analytic_ik(P, L))
    t_ana = time_call(lambda: analytic_per_point(P, L))
    Q_ana = t_ana[2]
    dls, fab = DLSSolver(L, lo, hi), FABRIKSolver(L, lo, hi)
    t_dls = time_call(lambda: dls.solve_path(P, q_home))
    t_fab = time_call(lambda: fab.solve_path(P, q_home))

    results, errors = [], {}
    for name, Q, its, tt in (("Analytic", Q_ana, None, t_ana),
                             ("DLS", t_dls[2][0], t_dls[2][1], t_dls),
                             ("FABRIK", t_fab[2][0], t_fab[2][1], t_fab)):
        r, e = evaluate(name, Q, P, s, L, lo, hi, Q_ana, m_margin, its, tt[:2])
        results.append(r); errors[name] = e
        OUT.mkdir(parents=True, exist_ok=True)
        np.savetxt(OUT / f"joints_{name}.csv", np.c_[np.arange(len(Q)), Q], delimiter=",",
                   header="i,q1_rad,q2_rad,q3_rad", comments="", fmt=["%d", "%.12f", "%.12f", "%.12f"])
    results[0]["time_batch_ms_mean"] = 1e3 * t_batch[0]; results[0]["time_batch_ms_sd"] = 1e3 * t_batch[1]

    keys = ["method", "pos_err_mean_mm", "pos_rmse_mm", "pos_err_max_mm", "theta_err_max_rad", "solved_pct",
            "within_margin_m_pct", "joint_limit_violations", "max_joint_diff_from_closed_form_deg",
            "iters_mean", "iters_max", "time_path_ms_mean", "time_path_ms_sd", "time_per_point_us",
            "max_joint_step_deg", "jumps_over_1deg", "max_joint_vel_deg_s", "rms_joint_acc_deg_s2"]
    with open(OUT / "table_main.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(results)
    for r in results:
        print("  " + "  ".join(f"{k}={r[k]:.4g}" if isinstance(r.get(k), float) else f"{k}={r.get(k)}"
                               for k in keys if k in r))

    print("equal-budget study:")
    budget = budget_study(P, L, lo, hi, q_home, budgets=(1, 2, 3, 5, 10, 20, 50, 250))
    with open(OUT / "budget.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(budget[0].keys())); w.writeheader(); w.writerows(budget)

    (OUT / "metrics.json").write_text(json.dumps({
        "conditions": {"n_waypoints": len(P), "path_length_mm": float(s[-1]), "link_lengths_mm": L.tolist(),
                       "joint_limits_deg_elbow_down": [np.rad2deg(lo).tolist(), np.rad2deg(hi).tolist()],
                       "start_pose_deg": np.rad2deg(q_home).tolist(), "tol_pos_mm": TOL_POS, "tol_theta_rad": TOL_TH,
                       "pen_speed_mm_s_for_rates": PEN_SPEED_MM_S, "margin_m_mm": m_margin,
                       "timing": "Python 3, NumPy, one process, 5 repeats after warm-up; per-point calls"},
        "results": results, "budget_study": budget}, indent=2), encoding="utf-8")
    plots(errors, budget, P, {r["method"]: np.loadtxt(OUT / f"joints_{r['method']}.csv", delimiter=",", skiprows=1)[:, 1:]
                              for r in results})


def plots(errors, budget, P, joints):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"Analytic": "#1f77b4", "DLS": "#d62728", "FABRIK": "#2ca02c"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for k, e in errors.items():
        ax[0].semilogy(np.maximum(e, 1e-16), lw=0.8, color=col[k], label=k)
    ax[0].set_xlabel("waypoint index"); ax[0].set_ylabel("position error (mm)")
    ax[0].set_title("Numerical IK error along the ROBOT path"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    for (meth, mode), ls in ((("DLS", "warm"), "-"), (("DLS", "cold"), "--"), (("FABRIK", "warm"), "-"),
                             (("FABRIK", "cold"), "--")):
        rows = [r for r in budget if r["method"] == meth and r["start"] == mode]
        ax[1].loglog([r["budget"] for r in rows], [max(r["rmse_mm"], 1e-16) for r in rows], ls, marker="o", ms=3,
                     color=col[meth], label=f"{meth}, {mode} start")
    ax[1].set_xlabel("iteration budget per waypoint"); ax[1].set_ylabel("RMSE (mm)")
    ax[1].set_title("Equal-budget comparison"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(OUT / "errors_and_budget.png", dpi=160, bbox_inches="tight")

    fig, ax = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    for k, Q in joints.items():
        for j in range(3):
            ax[j].plot(np.rad2deg(Q[:, j]), lw=1.0 if k == "Analytic" else 0.8,
                       ls="-" if k == "Analytic" else "--", color=col[k], label=k if j == 0 else None)
    for j in range(3):
        ax[j].set_ylabel(f"q{j+1} (deg)"); ax[j].grid(alpha=0.3)
    ax[0].legend(fontsize=8, ncol=3); ax[2].set_xlabel("waypoint index")
    ax[0].set_title("Joint trajectories for ROBOT (curves overlap where methods agree)")
    fig.tight_layout(); fig.savefig(OUT / "joint_trajectories.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
