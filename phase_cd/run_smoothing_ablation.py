"""run_smoothing_ablation.py -- ONE controlled ablation: trajectory smoothing applied identically to all six IK methods.

PROTOCOL (fixed before the run; nothing is tuned afterwards, nothing is chosen per method or after seeing results):
  * filter   : zero-phase Gaussian, scipy.ndimage.gaussian_filter1d, sigma = 5 waypoints, mode = 'nearest', applied to every joint
               column of every method's joint trajectory Q (N x 3) BEFORE the step plan is made.
  * primary model   : MuJoCo 'lalit' (record model, assumed +-34.3 mN m torque limit, Table 5 of the paper).
  * sensitivity model: MuJoCo 'ik3r' (the replay model of the web page).
  * runs     : all 14 stored runs (Analytic, DLS, Pseudo-inverse, Null-space, ANN seeds 0-4, ANN+FABRIK seeds 0-4), raw and smoothed.
  * everything else is exactly run_phase_d.main(): make_plan, feasibility, event_checks, MX.run, MX.analyse, safety_gates.
SIMULATED results only: the step-rate / step-acceleration limits, servo values and torque limit are ASSUMED values.
Out: results/phase_cd/smoothing_ablation/smoothing_ablation_<variant>.csv, protocol.json
"""
import json
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import mujoco_exec as MX
from . import stepper as ST
from .common import RESULTS, evaluate, jdump, load_ref, write_csv
from .run_phase_d import method_of, run_keys, safety_gates

SIGMA_WAYPOINTS = 5.0
OUT = RESULTS / "smoothing_ablation"


def smooth(Q, sigma=SIGMA_WAYPOINTS):
    return gaussian_filter1d(np.asarray(Q, float), sigma=sigma, axis=0, mode="nearest")


def one_run(key, Q, condition, ref, cfg, ic, variant):
    m, e_ik, aux = evaluate(Q, ref, ic)
    plan = ST.make_plan(Q, ref, cfg)
    feas = ST.feasibility(plan, ref, cfg)
    ev, ev_err, _ = ST.event_checks(plan, ref)
    log = MX.run(plan, ref, cfg, variant=variant)
    an = MX.analyse(log, ref)
    sm = an["summary"]
    gates = safety_gates(feas, ev, sm, flagged_ik=0)
    if m["joint_limit_violations"] or m["planning_margin_violations"]:
        gates.append("IK solution outside joint limits / planning margin")
    li = log["info"]
    row = {"run": key, "method": method_of(key), "condition": condition, "mujoco_model": variant,
           "total_steps": feas["steps_total"], "max_planned_step_rate_hz": max(feas["max_planned_step_rate_hz"]),
           "max_planned_step_accel_hz_s": max(feas["max_planned_step_accel_hz_s"]), "direction_reversals_total": sum(feas["direction_reversals"]),
           "ik_rmse_mm_computational": m["cartesian_rmse_mm"], "step_model_rms_error_mm": ev["rms_pen_error_mm"], "step_model_max_error_mm": ev["max_pen_error_mm"],
           "mujoco_waypoint_rms_error_mm": sm["waypoint_error_rms_mm"], "mujoco_waypoint_max_error_mm": sm["waypoint_error_max_mm"],
           "mujoco_min_Y_mm": sm["min_Y_mm"], "mujoco_planning_margin_violations": sm["planning_margin_violations"],
           "passes_all_simulation_safety_gates": len(gates) == 0, "failed_gates": "; ".join(gates)}
    if "torque_saturated_fraction_per_joint" in li:
        row["torque_saturated_fraction_max_joint"] = max(li["torque_saturated_fraction_per_joint"])
        row["peak_actuator_torque_mNm_j1"], row["peak_actuator_torque_mNm_j2"], row["peak_actuator_torque_mNm_j3"] = [1000 * v for v in li["peak_actuator_torque_N_m"]]
    return row


def main(variant="lalit", verify_against=None):
    ref = load_ref(); cfg = ref.cfg; ic = cfg["ik_comparison"]
    OUT.mkdir(parents=True, exist_ok=True)
    sol = np.load(RESULTS / "phase_c" / "solutions_all.npz")
    rows, dev = [], {}
    t0 = time.time()
    for key in run_keys(ic["ann"]["seeds"]):
        Q = sol[key]; Qs = smooth(Q)
        dev[key] = {"max_joint_change_deg": float(np.rad2deg(np.abs(Qs - Q)).max()), "start_change_deg": float(np.rad2deg(np.abs(Qs[0] - Q[0])).max()),
                    "end_change_deg": float(np.rad2deg(np.abs(Qs[-1] - Q[-1])).max())}
        for cond, QQ in (("raw", Q), ("smoothed", Qs)):
            rows.append(one_run(key, QQ, cond, ref, cfg, ic, variant))
            r = rows[-1]
            print(f"  {variant:5s} {key:18s} {cond:8s} accel {r['max_planned_step_accel_hz_s']:7.1f}  wp rms {r['mujoco_waypoint_rms_error_mm']:.4f} max {r['mujoco_waypoint_max_error_mm']:.3f}  "
                  f"{'PASS' if r['passes_all_simulation_safety_gates'] else 'FAIL'}")
    write_csv(OUT / f"smoothing_ablation_{variant}.csv", list(rows[0].keys()), [[r.get(k, "") for k in rows[0].keys()] for r in rows])
    jdump(OUT / "protocol.json", {"filter": "zero-phase Gaussian (scipy.ndimage.gaussian_filter1d), mode nearest, on joint angles, before make_plan",
                                 "sigma_waypoints": SIGMA_WAYPOINTS, "primary_model": "lalit", "sensitivity_model": "ik3r",
                                 "waypoint_dt_s": {"min": float(np.diff(ref.t).min()), "mean": float(np.diff(ref.t).mean()), "max": float(np.diff(ref.t).max())},
                                 "change_vs_raw": dev, "basis": "SIMULATED; step-rate/accel limits, servo values and torque limit are assumed"})
    print(f"done in {time.time() - t0:.0f} s")
    return rows, dev
