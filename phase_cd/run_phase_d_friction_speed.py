"""run_phase_d_friction_speed.py -- Phase D sensitivity study: friction and pen speed (SIMULATED, record model 'lalit').

EVERY friction value and the pen normal force are ASSUMED sensitivity values, not measurements and not datasheet claims.
The speed study re-times the verified Phase B trajectory by a uniform factor s (t' = t / s): the path is identical, pen speed
and joint speeds scale with s, accelerations with s^2 (the same law as TIME_SCALE = 1/s in the Arduino sketch).
The viewer's SPEED buttons only change the replay rate and are NOT used here.

Run (after run_phase_c and run_phase_d --variant lalit):
    PYTHONPATH=. python -m phase_cd.run_phase_d_friction_speed
Out: results/phase_cd/phase_d_lalit/friction_speed/{friction_speed_sweeps.csv, scenarios.json, pen_paths_Analytic.npz}
"""
import dataclasses
import json
import time

import numpy as np

from . import mujoco_exec as MX
from . import stepper as ST
from .common import RESULTS, load_ref, write_csv, jdump
from .run_phase_d import safety_gates, median_seed

VARIANT = "lalit"
OUT = RESULTS / "phase_d_lalit" / "friction_speed"
FN_DEFAULT = 0.10                                    # N, ASSUMED net pen force on the paper

MU_SWEEP = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6]           # pen-paper Coulomb coefficient (0.0 = frictionless contact, a control)
FN_SWEEP = [0.05, 0.10, 0.20, 0.30]                  # N, at the low-friction value mu = 0.1
JOINT_SWEEP = [0.0, 0.5, 1.0, 2.0, 4.0]              # mN m dry friction on each joint (limit of each actuator: 34.3 mN m)
SPEED_SWEEP = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]    # multiples of the Phase B pen speed (10 mm/s)
SCENARIOS = {                                        # combined ASSUMED friction cases for the speed x friction grid
    "none": {},
    "low": {"pen_mu": 0.1, "pen_normal_N": FN_DEFAULT, "joint_frictionloss_mNm": 0.5},
    "moderate": {"pen_mu": 0.4, "pen_normal_N": FN_DEFAULT, "joint_frictionloss_mNm": 2.0},
}
SCEN_SPEEDS = [0.5, 1.0, 2.0, 3.0, 4.0]


def scaled(ref, s):
    return dataclasses.replace(ref, t=ref.t / s)


def one(Q, ref0, cfg, s, env, tag, keep_path=False):
    ref = scaled(ref0, s)
    plan = ST.make_plan(Q, ref, cfg)
    feas = ST.feasibility(plan, ref, cfg)
    ev, _, _ = ST.event_checks(plan, ref)
    log = MX.run(plan, ref, cfg, variant=VARIANT, env=(env or None))
    an = MX.analyse(log, ref)
    sm = an["summary"]
    gates = safety_gates(feas, ev, sm, flagged_ik=0)
    info = log["info"]
    word = np.array([sg != "approach" for sg in ref.seg])
    e = an["err_at_waypoints"]
    qd = np.rad2deg(np.abs(np.diff(plan.q_cmd, axis=0) / np.diff(ref.t)[:, None])).max(0)
    row = {"study": tag, "speed_factor": s, "pen_speed_mm_s": 10.0 * s, "duration_s": float(ref.t[-1]),
           "pen_mu": env.get("pen_mu", ""), "pen_normal_N": env.get("pen_normal_N", "") if "pen_mu" in env else "",
           "joint_friction_mNm": (env["joint_frictionloss_mNm"] if "joint_frictionloss_mNm" in env else 0.0),
           "mujoco_waypoint_rms_mm": sm["waypoint_error_rms_mm"], "mujoco_waypoint_max_mm": sm["waypoint_error_max_mm"],
           "word_rms_mm": float(np.sqrt((e[word] ** 2).mean())), "min_Y_mm": sm["min_Y_mm"], "y_below_my": sm["y_below_my_violations"],
           "max_servo_following_error_deg": sm["max_servo_following_error_deg"],
           "max_joint_speed_deg_s": float(qd.max()),
           "max_planned_step_rate_hz": max(feas["max_planned_step_rate_hz"]), "max_planned_step_accel_hz_s": max(feas["max_planned_step_accel_hz_s"]),
           "min_step_interval_ms": min(feas["min_step_interval_ms"]),
           "step_rate_gate_ok": not (feas["planned_rate_violations"] or feas["intervals_exceeding_max_step_rate"] or feas["step_interval_violations"]),
           "step_accel_gate_ok": not feas["planned_accel_violations"],
           "passes_all_gates": len(gates) == 0, "failed_gates": "; ".join(gates),
           "peak_torque_mNm_max": 1000 * max(info["peak_actuator_torque_N_m"]), "torque_saturated_fraction": max(info["torque_saturated_fraction_per_joint"])}
    pc = info.get("pen_contact")
    row["mean_normal_N"] = pc["mean_normal_N"] if pc else ""
    row["mean_tangential_N"] = pc["mean_tangential_N"] if pc else ""
    row["contact_dropout_fraction"] = pc["fraction_samples_contact_lost"] if pc else ""
    return row, (log["pen"][:, :] if keep_path else None), log["t"]


def main():
    ref0 = load_ref(); cfg = ref0.cfg
    sol = np.load(RESULTS / "phase_c" / "solutions_all.npz")
    med = median_seed(RESULTS / "phase_c" / "IK_comparison_results.csv")
    keys = {"Analytic": "Analytic", "NullSpace": "NullSpace", "ANN": f"ANN_seed{med}", "ANN_FABRIK": f"ANN_FABRIK_seed{med}"}
    OUT.mkdir(parents=True, exist_ok=True)
    rows, paths = [], {}
    t0 = time.time()

    def go(tag, s, env, label, keep=False):
        for name, key in keys.items():
            r, pen, t = one(sol[key], ref0, cfg, s, env, tag, keep_path=keep and name == "Analytic")
            r = {"run": key, "method": name, **r}
            rows.append(r)
            if pen is not None:
                paths[f"{label}__pen_mm"] = pen.astype(np.float32); paths[f"{label}__t_s"] = t.astype(np.float32)
        a = [r for r in rows if r["study"] == tag and r["speed_factor"] == s][-4:]
        print(f"  [{time.time()-t0:5.0f}s] {tag:22s} s={s:<4} {label:34s} rms " + " ".join(f"{r['method'][:6]}={r['mujoco_waypoint_rms_mm']:.3f}" for r in a), flush=True)

    # A: pen-paper contact, mu sweep (1x, F_N = 0.1 N)
    for mu in MU_SWEEP:
        go("pen_mu", 1.0, {"pen_mu": mu, "pen_normal_N": FN_DEFAULT}, f"mu{mu}", keep=mu in (0.0, 0.1, 0.4))
    # B: pen normal force at the low-friction value mu = 0.1
    for fn in FN_SWEEP:
        go("pen_force_mu0.1", 1.0, {"pen_mu": 0.1, "pen_normal_N": fn}, f"mu0.1_FN{fn}")
    # C: joint dry friction (no pen-paper contact)
    for f in JOINT_SWEEP:
        go("joint_friction", 1.0, ({"joint_frictionloss_mNm": f} if f > 0 else {}), f"joint{f}", keep=f in (2.0,))
    # D: speed (no friction)
    for s in SPEED_SWEEP:
        go("speed", s, {}, f"speed{s}", keep=s in (1.0, 4.0))
    # E: speed x combined friction scenario
    for sc in ("low", "moderate"):
        for s in SCEN_SPEEDS:
            go(f"speed_x_{sc}", s, SCENARIOS[sc], f"{sc}_speed{s}", keep=(sc == "moderate" and s in (1.0, 4.0)) or (sc == "low" and s == 1.0))
    # F: numerical check: timestep (Analytic only), 1 ms vs 0.5 ms vs 0.25 ms
    for dt in (1e-3, 5e-4, 2.5e-4):
        for tag, s, env in (("dt_check_baseline_4x", 4.0, {}), ("dt_check_moderate_1x", 1.0, dict(SCENARIOS["moderate"]))):
            env = {**env, "timestep_s": dt}
            r, _, _ = one(sol["Analytic"], ref0, cfg, s, env, tag)
            r = {"run": "Analytic", "method": "Analytic", **r, "timestep_ms": 1e3 * dt}
            rows.append(r)
            print(f"  [{time.time()-t0:5.0f}s] {tag:22s} dt={1e3*dt:.2f} ms rms {r['mujoco_waypoint_rms_mm']:.4f} max {r['mujoco_waypoint_max_mm']:.3f}", flush=True)

    cols = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(OUT / "friction_speed_sweeps.csv", cols, [[r.get(c, "") for c in cols] for r in rows])
    np.savez_compressed(OUT / "pen_paths_Analytic.npz", **paths)
    jdump(OUT / "scenarios.json", {
        "status": "ASSUMED sensitivity values, not measured; SIMULATED (MuJoCo record model 'lalit', capsule proxies)",
        "pen_normal_force_N_default": FN_DEFAULT, "pen_mu_sweep": MU_SWEEP, "pen_normal_force_sweep_N": FN_SWEEP,
        "joint_dry_friction_sweep_mNm": JOINT_SWEEP, "speed_factors": SPEED_SWEEP, "pen_speed_nominal_mm_s": 10.0,
        "scenarios": SCENARIOS, "scenario_speed_factors": SCEN_SPEEDS, "methods": keys, "median_ann_seed": med,
        "friction_implementation": "joint dof_frictionloss (dry friction torque limit per joint); pen_contact sphere vs desk plane at z=0 with Coulomb sliding friction coefficient mu "
                                   "(both geoms set to mu); pen_lift slide allowed 4 mm below its baseline limit; pen_servo control set so that servo force + pen weight = F_N; 0.5 s settling before t = 0",
        "speed_implementation": "uniform re-timing t' = t / s of the Phase B trajectory; step events, gates and MuJoCo run use the scaled time stamps; 1 ms timestep (dt check included)"})
    print("done", time.time() - t0, "s;", len(rows), "rows")


if __name__ == "__main__":
    main()
