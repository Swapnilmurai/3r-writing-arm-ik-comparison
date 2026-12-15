"""run_ola_eval.py -- evaluate the NEW method 7 (OLA, online limit-aware closed form) on the same metrics as the six methods.

SIMULATED / COMPUTATIONAL results only (assumed step limits, assumed MuJoCo servo, backlash 0).  Nothing is measured on the arm.
Run from the project directory:  python -m phase_cd.run_ola_eval
Out: results/phase_cd/online_lookahead/  (the existing Phase C / D results are only READ, never overwritten)
"""
import time

import numpy as np
import pandas as pd

from . import mujoco_exec as MX
from . import stepper as ST
from .common import RESULTS, evaluate, jdump, load_ref, write_csv
from .online_lookahead import OLAParams, solve_ola
from .run_phase_d import safety_gates

OUT = RESULTS / "online_lookahead"
SIX = ["Analytic", "DLS_adaptive", "Pseudoinverse", "NullSpace"]
DEFAULT = dict(horizon=60, smooth_T=10.0)


def comp_row(label, Q, ref, ic, iters=None, flagged=None):
    m, e, aux = evaluate(Q, ref, ic, iters, flagged)
    return {"run": label, "rmse_mm": m["cartesian_rmse_mm"], "max_err_mm": m["cartesian_max_error_mm"],
            "valid_pct": m["solved_pct"], "completion_pct": m["trajectory_completion_pct"],
            "joint_limit_violations": m["joint_limit_violations"], "planning_margin_violations": m["planning_margin_violations"],
            "min_joint_margin_deg": m["min_joint_limit_margin_deg"], "min_sigma2_mm_per_rad": m["min_sigma2_mm_per_rad"],
            "max_joint_acc_deg_s2": max(m["max_joint_acceleration_deg_s2"]), "max_joint_vel_deg_s": max(m["max_joint_velocity_deg_s"]),
            "max_waypoint_change_deg": m["max_consecutive_waypoint_change_any_deg"], "elbow_switches": m["elbow_branch_switches"],
            "phi3_dev_from_phaseB_deg": m["max_phi3_deviation_from_phaseB_deg"]}, aux


def phase_d_row(label, Q, ref, cfg, ic, variant):
    m, e, aux = evaluate(Q, ref, ic)
    plan = ST.make_plan(Q, ref, cfg)
    feas = ST.feasibility(plan, ref, cfg)
    ev, ev_err, _ = ST.event_checks(plan, ref)
    log = MX.run(plan, ref, cfg, variant=variant)
    sm = MX.analyse(log, ref)["summary"]
    gates = safety_gates(feas, ev, sm, flagged_ik=0)
    if m["joint_limit_violations"] or m["planning_margin_violations"]:
        gates.append("IK solution outside joint limits / planning margin")
    return {"run": label, "mujoco_model": variant, "total_steps": feas["steps_total"],
            "max_planned_step_rate_hz": max(feas["max_planned_step_rate_hz"]), "max_planned_step_accel_hz_s": max(feas["max_planned_step_accel_hz_s"]),
            "direction_reversals_total": sum(feas["direction_reversals"]), "step_model_rms_error_mm": ev["rms_pen_error_mm"],
            "mujoco_waypoint_rms_error_mm": sm["waypoint_error_rms_mm"], "mujoco_waypoint_max_error_mm": sm["waypoint_error_max_mm"],
            "mujoco_min_Y_mm": sm["min_Y_mm"], "passes_all_simulation_safety_gates": len(gates) == 0, "failed_gates": "; ".join(gates)}


def main():
    ref = load_ref(); cfg = ref.cfg; ic = cfg["ik_comparison"]
    OUT.mkdir(parents=True, exist_ok=True)
    sol = np.load(RESULTS / "phase_c" / "solutions_all.npz")
    N = len(ref.P)

    # ---- 1. the new method and its ablations (computational metrics, same evaluate() as the six)
    variants = {"OLA": OLAParams(**DEFAULT),
                "OLA_H0_greedy": OLAParams(horizon=0, smooth_T=DEFAULT["smooth_T"]),
                "OLA_noSmoothing": OLAParams(horizon=DEFAULT["horizon"], smooth_T=0.0)}
    for H in (10, 30, 150, 300):
        variants[f"OLA_H{H}"] = OLAParams(horizon=H, smooth_T=DEFAULT["smooth_T"])
    Qs, rows, times = {}, [], {}
    for lab, prm in variants.items():
        t0 = time.perf_counter(); res = solve_ola(ref, None, prm, name=lab); dt = time.perf_counter() - t0
        Qs[lab] = res.Q; times[lab] = 1e6 * dt / N
        r, _ = comp_row(lab, res.Q, ref, ic, res.iters, res.flagged)
        r.update(horizon=prm.horizon, smooth_T=prm.smooth_T, compute_us_per_waypoint=times[lab], fallbacks=res.info["fallbacks"], clips=res.info["clips"])
        rows.append(r)
        print(f"  {lab:16s} valid {r['valid_pct']:.2f}%  rmse {r['rmse_mm']:.2e}  minMargin {r['min_joint_margin_deg']:.2f}  maxAcc {r['max_joint_acc_deg_s2']:.1f}  "
              f"{times[lab]/1e3:.1f} ms/wp  fallbacks {r['fallbacks']}", flush=True)
    write_csv(OUT / "ola_ablation_computational.csv", list(rows[0].keys()), [list(r.values()) for r in rows])
    np.savez_compressed(OUT / "solutions_OLA.npz", **{k: v for k, v in Qs.items()}, t=ref.t, P=ref.P)

    # ---- 2. the same computational metrics for the six methods (recomputed from the stored Phase C solutions) next to OLA
    tab = pd.read_csv(RESULTS / "phase_c" / "IK_comparison_results.csv")
    cmp_rows = []
    keys = SIX + [f"ANN_seed{s}" for s in ic["ann"]["seeds"]] + [f"ANN_FABRIK_seed{s}" for s in ic["ann"]["seeds"]]
    for key in keys:
        r, _ = comp_row(key, sol[key], ref, ic)
        meth = key.split("_seed")[0]; var = f"seed{key.split('_seed')[1]}" if "_seed" in key else np.nan
        sel = tab[(tab.method == meth) & ((tab.variant == var) if isinstance(var, str) else tab.variant.isna())]
        r["compute_us_per_waypoint"] = float(sel.compute_time_us_per_waypoint.iloc[0]) if len(sel) else np.nan
        cmp_rows.append(r)
    r, _ = comp_row("OLA", Qs["OLA"], ref, ic); r["compute_us_per_waypoint"] = times["OLA"]; cmp_rows.append(r)
    write_csv(OUT / "comparison_computational_7methods.csv", list(cmp_rows[0].keys()), [list(c.values()) for c in cmp_rows])

    # ---- 3. Phase D: stepper command layer + MuJoCo (two models: original; lalit = record model with the assumed +-34.3 mN m torque limit)
    pd_rows = []
    for variant in ("original", "lalit"):
        for lab in ("OLA", "OLA_H0_greedy", "OLA_noSmoothing"):
            r = phase_d_row(lab, Qs[lab], ref, cfg, ic, variant); pd_rows.append(r)
            print(f"  [{variant}] {lab:16s} steps {r['total_steps']}  step-accel {r['max_planned_step_accel_hz_s']:.1f} Hz/s  "
                  f"MuJoCo rms {r['mujoco_waypoint_rms_error_mm']:.3f} max {r['mujoco_waypoint_max_error_mm']:.3f} mm  "
                  f"{'PASS' if r['passes_all_simulation_safety_gates'] else 'FAIL: ' + r['failed_gates']}", flush=True)
    write_csv(OUT / "phase_d_OLA.csv", list(pd_rows[0].keys()), [list(r.values()) for r in pd_rows])
    jdump(OUT / "ola_params.json", {"default": DEFAULT, "params": OLAParams(**DEFAULT).__dict__,
                                    "note": "SIMULATED / computational; OLA uses a preview of the next H path points; planner time of the offline plan is NOT part of Analytic's time"})


if __name__ == "__main__":
    main()
