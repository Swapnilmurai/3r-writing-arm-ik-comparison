"""run_phase_d.py -- Phase D: stepper command layer + MuJoCo execution of every Phase C joint trajectory.

SIMULATED results only (step-command model + MuJoCo with an ASSUMED surrogate servo, backlash = 0 unless stated).
Nothing here has been measured on the arm.

Run (after run_phase_c):  python -m phase_cd.run_phase_d          (about 2 min)
Out:  results/phase_cd/phase_d/<run>/{joint_angles_ROBOT.csv, pen_path_ROBOT.csv, motor_steps_ROBOT.csv, ...}
      results/phase_cd/phase_d/phase_d_summary.csv, phase_d_sensitivity.csv
"""
import json
import time

import numpy as np

from . import mujoco_exec as MX
from . import stepper as ST
from .common import RESULTS, K, evaluate, jdump, load_ref, write_csv

OUT = RESULTS / "phase_d"
VARIANT = "original"          # "ik3r": the user's IK3R repository model -> results/phase_cd/phase_d_ik3r (the original results are never overwritten)
HW_METHODS = ["Analytic", "DLS_adaptive", "Pseudoinverse", "NullSpace", "ANN", "ANN_FABRIK"]


def run_keys(seeds):
    keys = []
    for m in HW_METHODS:
        if m in ("ANN", "ANN_FABRIK"):
            keys += [f"{m}_seed{s}" for s in seeds]
        else:
            keys.append(m)
    return keys


def method_of(key):
    return key.split("_seed")[0]


def safety_gates(plan_feas, ev, ma, flagged_ik):
    """List of failed gates; an empty list means the command stream passes every simulation-level safety check."""
    g = []
    if plan_feas["step_count_planning_limit_violations"]: g.append("joint planning-limit violations in step space")
    if ev["joint_limit_violations"]: g.append("joint limit violations at step events")
    if ev["y_below_my_violations"]: g.append("Y < m_y at step events")
    if ev["workspace_violations"]: g.append("outside W_perm at step events")
    if plan_feas["planned_rate_violations"] or plan_feas["intervals_exceeding_max_step_rate"] or plan_feas["step_interval_violations"]:
        g.append("step-rate limit exceeded")
    if plan_feas["planned_accel_violations"]: g.append("step-acceleration limit exceeded")
    if ma["y_below_my_violations"]: g.append("Y < m_y in MuJoCo log")
    if ma["planning_margin_violations"]: g.append("joint planning margin violated in MuJoCo log")
    if flagged_ik: g.append("IK monitor flagged waypoints")
    return g


def write_run(folder, key, ref, Q, plan, feas, ev, ev_err, log, an, checks):
    N = len(ref.P)
    folder.mkdir(parents=True, exist_ok=True)
    t = ref.t
    qd = np.gradient(Q, t, axis=0); qdd = np.gradient(qd, t, axis=0)
    D = np.rad2deg
    # A joint trajectory (commanded by the IK method; velocities/accelerations by central differences on the Phase B time stamps)
    write_csv(folder / "joint_angles_ROBOT.csv",
              ["time_s", "waypoint_index", "q1_deg", "q2_deg", "q3_deg", "dq1_deg_s", "dq2_deg_s", "dq3_deg_s", "ddq1_deg_s2", "ddq2_deg_s2", "ddq3_deg_s2"],
              [[f"{t[i]:.4f}", i, *[f"{x:.9f}" for x in D(Q[i])], *[f"{x:.6f}" for x in D(qd[i])], *[f"{x:.5f}" for x in D(qdd[i])]] for i in range(N)])
    # B Cartesian trajectory (MuJoCo-simulated pen) and the transparent step-model reconstruction
    pk = an["pen_at_waypoints"]; d = pk - ref.P
    write_csv(folder / "pen_path_ROBOT.csv",
              ["time_s", "waypoint_index", "desired_x_mm", "desired_y_mm", "simulated_x_mm", "simulated_y_mm", "error_x_mm", "error_y_mm", "cartesian_error_mm"],
              [[f"{t[i]:.4f}", i, f"{ref.P[i,0]:.4f}", f"{ref.P[i,1]:.4f}", f"{pk[i,0]:.4f}", f"{pk[i,1]:.4f}", f"{d[i,0]:.4f}", f"{d[i,1]:.4f}",
                f"{np.hypot(*d[i]):.4f}"] for i in range(N)])
    ps = K.fk(plan.q_quant, ref.L); ds_ = ps - ref.P
    write_csv(folder / "pen_path_ROBOT_stepmodel.csv",
              ["time_s", "waypoint_index", "desired_x_mm", "desired_y_mm", "stepmodel_x_mm", "stepmodel_y_mm", "error_x_mm", "error_y_mm", "cartesian_error_mm"],
              [[f"{t[i]:.4f}", i, f"{ref.P[i,0]:.4f}", f"{ref.P[i,1]:.4f}", f"{ps[i,0]:.4f}", f"{ps[i,1]:.4f}", f"{ds_[i,0]:.4f}", f"{ds_[i,1]:.4f}",
                f"{np.hypot(*ds_[i]):.4f}"] for i in range(N)])
    # C motor commands (signed integers; direction +1 = clockwise = positive joint angle)
    sgn = np.sign(plan.n_inc).astype(int)
    hdr = (["time_s", "waypoint_index"] + [f"motor{j}_direction" for j in (1, 2, 3)] + [f"motor{j}_incremental_steps" for j in (1, 2, 3)]
           + [f"motor{j}_cumulative_steps" for j in (1, 2, 3)])
    write_csv(folder / "motor_steps_ROBOT.csv", hdr,
              [[f"{t[i]:.4f}", i, *sgn[i], *plan.n_inc[i], *plan.n_cum[i]] for i in range(N)])
    # simulated joint angles at the waypoint times
    qs = np.stack([np.interp(t, log["t"], log["q"][:, j]) for j in range(3)], axis=1)
    write_csv(folder / "joint_angles_ROBOT_simulated.csv",
              ["time_s", "waypoint_index", "q1_commanded_deg", "q2_commanded_deg", "q3_commanded_deg", "q1_quantised_deg", "q2_quantised_deg", "q3_quantised_deg",
               "q1_mujoco_deg", "q2_mujoco_deg", "q3_mujoco_deg", "q1_quantisation_error_deg", "q2_quantisation_error_deg", "q3_quantisation_error_deg"],
              [[f"{t[i]:.4f}", i, *[f"{x:.6f}" for x in D(Q[i])], *[f"{x:.6f}" for x in D(plan.q_quant[i])], *[f"{x:.6f}" for x in D(qs[i])],
                *[f"{x:.6f}" for x in D(plan.q_quant[i] - Q[i])]] for i in range(N)])
    # simulation log at 100 Hz (full 1 kHz log kept for hardware candidates only, see caller)
    sl = slice(None, None, 10)
    write_csv(folder / "mujoco_log_100Hz.csv", ["time_s", "q1_deg", "q2_deg", "q3_deg", "pen_x_mm", "pen_y_mm", "q1_target_deg", "q2_target_deg", "q3_target_deg"],
              [[f"{a:.3f}", *[f"{x:.5f}" for x in D(q)], f"{p[0]:.4f}", f"{p[1]:.4f}", *[f"{x:.5f}" for x in D(g)]]
               for a, q, p, g in zip(log["t"][sl], log["q"][sl], log["pen"][sl], log["q_target"][sl])])
    jdump(folder / "checks.json", checks)


def main(variant="original"):
    global OUT, VARIANT
    VARIANT = variant
    OUT = RESULTS / ("phase_d" if variant == "original" else f"phase_d_{variant}")
    ref = load_ref(); cfg = ref.cfg; ic = cfg["ik_comparison"]
    OUT.mkdir(parents=True, exist_ok=True)
    sol = np.load(RESULTS / "phase_c" / "solutions_all.npz")
    seeds = ic["ann"]["seeds"]
    summ = []
    cache = {}
    for key in run_keys(seeds):
        Q = sol[key]
        m, e_ik, aux = evaluate(Q, ref, ic)
        plan = ST.make_plan(Q, ref, cfg)
        feas = ST.feasibility(plan, ref, cfg)
        ev, ev_err, _ = ST.event_checks(plan, ref)
        t0 = time.time()
        log = MX.run(plan, ref, cfg, variant=VARIANT)
        an = MX.analyse(log, ref)
        sm = an["summary"]
        flagged = int((~aux["solved"]).sum()) if method_of(key) in ("DLS_adaptive", "Pseudoinverse") else 0
        gates = safety_gates(feas, ev, sm, flagged_ik=0)
        if m["joint_limit_violations"] or m["planning_margin_violations"]:
            gates.append("IK solution outside joint limits / planning margin")
        checks = {"run": key, "method": method_of(key), "metric_basis": "SIMULATED (step-command model + MuJoCo surrogate servo); not measured",
                  "ik_evaluation_computational": m, "step_feasibility": feas, "step_event_checks": ev, "mujoco": {**an["summary"], "info": log["info"]},
                  "safety_gates_failed": gates, "passes_all_simulation_safety_gates": len(gates) == 0}
        write_run(OUT / key, key, ref, Q, plan, feas, ev, ev_err, log, an, checks)
        cache[key] = dict(plan=plan, an=an, ev_err=ev_err, log=log)
        row = {"run": key, "method": method_of(key), "total_steps": feas["steps_total"], "steps_m1": feas["total_steps_per_motor"][0],
               "steps_m2": feas["total_steps_per_motor"][1], "steps_m3": feas["total_steps_per_motor"][2],
               "max_steps_in_one_interval": feas["max_steps_in_one_interval"], "min_step_interval_ms": min(feas["min_step_interval_ms"]),
               "max_planned_step_rate_hz": max(feas["max_planned_step_rate_hz"]), "max_planned_step_accel_hz_s": max(feas["max_planned_step_accel_hz_s"]),
               "direction_reversals_total": sum(feas["direction_reversals"]),
               "quantisation_error_max_deg": max(feas["quantisation_error_max_deg"]),
               "step_model_rms_error_mm": ev["rms_pen_error_mm"], "step_model_max_error_mm": ev["max_pen_error_mm"],
               "ik_rmse_mm_computational": m["cartesian_rmse_mm"],
               "mujoco_waypoint_rms_error_mm": sm["waypoint_error_rms_mm"], "mujoco_waypoint_max_error_mm": sm["waypoint_error_max_mm"],
               "mujoco_log_rms_error_mm": sm["log_error_rms_mm"], "mujoco_log_max_error_mm": sm["log_error_max_mm"],
               "mujoco_min_Y_mm": sm["min_Y_mm"], "mujoco_y_below_my": sm["y_below_my_violations"], "mujoco_workspace_violations": sm["workspace_violations"],
               "mujoco_joint_limit_violations": sm["joint_limit_violations_physical"], "mujoco_planning_margin_violations": sm["planning_margin_violations"],
               "mujoco_min_sigma2": sm["min_sigma2_mm_per_rad"], "mujoco_pen_vs_fk_max_mm": sm["mujoco_pen_vs_fk_of_logged_q_max_mm"],
               "max_servo_following_error_deg": sm["max_servo_following_error_deg"],
               "step_count_planning_limit_violations": feas["step_count_planning_limit_violations"],
               "passes_all_simulation_safety_gates": len(gates) == 0, "failed_gates": "; ".join(gates), "mujoco_wall_s": log["info"]["wall_seconds"]}
        li = log["info"]
        if "torque_saturated_fraction_per_joint" in li:                      # lalit model only: the assumed +-34.3 mN m limit
            row["torque_saturated_fraction_max_joint"] = max(li["torque_saturated_fraction_per_joint"])
            row["peak_actuator_torque_mNm_j1"], row["peak_actuator_torque_mNm_j2"], row["peak_actuator_torque_mNm_j3"] = [1000 * v for v in li["peak_actuator_torque_N_m"]]
        summ.append(row)
        print(f"  {key:18s} steps {row['total_steps']:5d}  step-model rms {row['step_model_rms_error_mm']:.3f}  MuJoCo wp rms {row['mujoco_waypoint_rms_error_mm']:.3f} max {row['mujoco_waypoint_max_error_mm']:.3f} mm"
              f"  gates {'PASS' if not gates else 'FAIL: ' + '; '.join(gates)}")
    write_csv(OUT / "phase_d_summary.csv", list(summ[0].keys()), [list(r.values()) for r in summ])

    # ---- sensitivity (illustrative values, NOT measurements): backlash and servo stiffness
    ss = cfg["stepper_sim"]
    sens = []
    med = median_seed(RESULTS / "phase_c" / "IK_comparison_results.csv")
    rep = {"Analytic": "Analytic", "NullSpace": "NullSpace", "ANN": f"ANN_seed{med}", "ANN_FABRIK": f"ANN_FABRIK_seed{med}"}
    for name, key in rep.items():
        Q = sol[key]
        for b in ss["backlash_sensitivity_deg"]:
            plan = ST.make_plan(Q, ref, cfg, backlash_deg=[b, b, b])
            log = MX.run(plan, ref, cfg, variant=VARIANT)
            an = MX.analyse(log, ref)["summary"]
            ev, _, _ = ST.event_checks(plan, ref, with_backlash=True)
            sens.append({"kind": "backlash", "run": key, "value": b, "unit": "deg (all joints, illustrative)", "mujoco_waypoint_rms_mm": an["waypoint_error_rms_mm"],
                         "mujoco_waypoint_max_mm": an["waypoint_error_max_mm"], "step_model_max_mm": ev["max_pen_error_mm"],
                         "y_below_my": an["y_below_my_violations"], "min_Y_mm": an["min_Y_mm"]})
        print(f"  backlash sensitivity {key}: " + ", ".join(f"{r['value']}deg -> max {r['mujoco_waypoint_max_mm']:.2f}" for r in sens if r['run'] == key))
    plan = ST.make_plan(sol["Analytic"], ref, cfg)
    for w in (ss["mujoco"]["sensitivity_servo_freq_rad_s"] if VARIANT == "original" else []):   # surrogate-servo sweep only exists for the original model
        an = MX.analyse(MX.run(plan, ref, cfg, servo_freq=w, variant=VARIANT), ref)["summary"]
        sens.append({"kind": "servo_natural_freq", "run": "Analytic", "value": w, "unit": "rad/s (critically damped surrogate)", "mujoco_waypoint_rms_mm": an["waypoint_error_rms_mm"],
                     "mujoco_waypoint_max_mm": an["waypoint_error_max_mm"], "step_model_max_mm": "", "y_below_my": an["y_below_my_violations"], "min_Y_mm": an["min_Y_mm"]})
    an = MX.analyse(MX.run(plan, ref, cfg, raw_config_servo=True, variant=VARIANT), ref)["summary"] if VARIANT == "original" else None
    if an: sens.append({"kind": "servo_unmodified_config", "run": "Analytic", "value": cfg["mujoco"]["actuator_kp"], "unit": "kp N*m/rad, joint damping 0.05 only (config values)",
                 "mujoco_waypoint_rms_mm": an["waypoint_error_rms_mm"], "mujoco_waypoint_max_mm": an["waypoint_error_max_mm"], "step_model_max_mm": "",
                 "y_below_my": an["y_below_my_violations"], "min_Y_mm": an["min_Y_mm"]})
    write_csv(OUT / "phase_d_sensitivity.csv", list(sens[0].keys()), [list(r.values()) for r in sens])
    # raw 1 kHz logs for the hardware-candidate runs (compressed)
    for name, key in rep.items():
        lg = cache[key]["log"]
        np.savez_compressed(OUT / key / "mujoco_log_1kHz.npz", t=lg["t"].astype(np.float32), q_deg=np.rad2deg(lg["q"]).astype(np.float32),
                            pen_mm=lg["pen"].astype(np.float32), q_target_deg=np.rad2deg(lg["q_target"]).astype(np.float32))
    jdump(OUT / "hardware_candidate_runs.json", {"median_ann_seed_by_ik_rmse": med, "runs": rep})
    return summ, cache


def median_seed(csv_path):
    import pandas as pd
    d = pd.read_csv(csv_path)
    a = d[(d.method == "ANN") & d.variant.astype(str).str.startswith("seed")]
    a = a.sort_values("cartesian_rmse_mm").reset_index(drop=True)
    return int(a.loc[len(a) // 2, "ann_seed"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="original", choices=["original", "ik3r", "lalit"], help="MuJoCo model: original (22 Nov CAD package), ik3r (the user's IK3R repository model) or lalit (the user's lalitkumar790/3R-manipulator scene.xml, torque-limited actuators)")
    main(ap.parse_args().variant)
