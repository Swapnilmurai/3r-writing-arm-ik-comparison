"""run_shapes.py -- circle (r = 20 mm) and square (side 20 mm) for the six IK methods.

Stages (run in this order, per shape):
  refs     plan the reference with the ROBOT planner and time law                       (shapes.build_reference)
  train    five ANN seeds per shape; samples within 1 mm of the shape path (incl. approach) are removed from training
  c        Phase C: six methods, validity rule, shape metrics of the computed (forward-kinematics) path   -> COMPUTATIONAL
  d        Phase D: step plan, gates, MuJoCo record model 'lalit' (free air, backlash 0), backlash and speed sensitivities
           -> SIMULATED; backlash and step-rate / acceleration limits are ASSUMED, nothing is measured on the arm.

Run:  python -m phase_cd.run_shapes refs | train <shape> [--seeds ..] | c <shape> | d <shape>
Out:  results/phase_cd/shapes/<shape>/...
"""
import argparse
import dataclasses
import json
import time

import numpy as np

from . import ik_six as S
from . import mujoco_exec as MX
from . import shapes as SH
from . import stepper as ST
from .ann_numpy import ANNModel, forward, make_dataset, save_model, split_dataset, train_one
from .common import K, evaluate, jdump, write_csv
from .run_phase_d import safety_gates

VARIANT = "lalit"
CLASS = {"Analytic": "A", "ANN": "A", "ANN_FABRIK": "A", "DLS_adaptive": "B", "Pseudoinverse": "B", "NullSpace": "B"}


def ann_dir(name):
    return SH.OUT / name / "ann_models"


def keys_for(seeds):
    out = []
    for m in S.METHODS:
        out += [f"{m}_seed{s}" for s in seeds] if m in ("ANN", "ANN_FABRIK") else [m]
    return out


def method_of(key):
    return key.split("_seed")[0]


# ------------------------------------------------------------------ train
def train(name, seeds=None):
    ref = SH.load_shape_ref(name); cfg = ref.cfg
    ac = dict(cfg["ik_comparison"]["ann"])
    seeds = seeds if seeds else ac["seeds"]
    out = ann_dir(name); out.mkdir(parents=True, exist_ok=True)
    X, Y, dinfo = make_dataset(ref, ac, cfg["phase_cd"]["master_seed"])
    tr, va, te, sinfo = split_dataset(X, Y, ref, ac)
    info = {**dinfo, **sinfo, "shape": name, "hyperparameters": ac, "framework": "NumPy float32 (as for ROBOT)"}
    jdump(out / "dataset_info.json", info)
    print(name, json.dumps({k: info[k] for k in ("n_total", "n_test", "n_train", "n_val", "n_removed_near_path", "min_train_distance_to_path_mm")}), flush=True)
    for s in seeds:
        p, sx, sy, hist, secs = train_one(s, X, Y, tr, va, ac, log=lambda m: None)
        qhat = np.deg2rad(sy.inv(forward(p, sx.fwd(X[te]))))
        pe = np.linalg.norm(K.fk(qhat, ref.L) - X[te, :2], axis=1)
        meta = {"seed": s, "shape": name, "test_n": int(len(te)), "test_pos_err_rmse_mm": float(np.sqrt((pe ** 2).mean())),
                "test_pos_err_mean_mm": float(pe.mean()), "test_pos_err_max_mm": float(pe.max()), "train_seconds": secs,
                "final_train_mse_scaled": hist["loss"][-1], "final_val_mse_scaled": hist["val_loss"][-1], "dataset": info}
        save_model(out / f"ann_seed{s}.npz", p, sx, sy, hist, meta)
        print(f"  {name} seed {s}: held-out test rmse {meta['test_pos_err_rmse_mm']:.3f} mm ({secs:.0f} s)", flush=True)


# ------------------------------------------------------------------ phase C
def phase_c(name):
    ref = SH.load_shape_ref(name); cfg = ref.cfg; ic = cfg["ik_comparison"]
    seeds = ic["ann"]["seeds"]
    i0 = SH.shape_slice(ref)
    models = {s: ANNModel(ann_dir(name) / f"ann_seed{s}.npz") for s in seeds}
    rows, sol = [], {}
    for key in keys_for(seeds):
        m_name = method_of(key)
        seed = int(key.split("_seed")[1]) if "_seed" in key else None
        ctx = {"ann": models[seed]} if seed is not None else {}
        t0 = time.perf_counter(); res = S.SOLVERS[m_name](ref, ctx); wall = time.perf_counter() - t0
        m, e, aux = evaluate(res.Q, ref, ic, res.iters, res.flagged)
        sol[key] = res.Q
        Pfk = K.fk(np.where(np.isfinite(res.Q), res.Q, 0.0), ref.L)
        sm = SH.shape_metrics(name, Pfk[i0:])
        plan_ok = K.within(np.where(np.isfinite(res.Q), res.Q, 0.0), ref.qmin_plan, ref.qmax_plan)
        row = {"shape": name, "run": key, "method": m_name, "class": CLASS[m_name], "ann_seed": "" if seed is None else seed,
               "n_waypoints": len(ref.P), "n_shape_waypoints": len(ref.P) - i0,
               "cartesian_rmse_mm": m["cartesian_rmse_mm"], "cartesian_max_error_mm": m["cartesian_max_error_mm"],
               "within_0p5mm_pct": m["within_practical_tolerance_pct"], "valid_pct_all": m["solved_pct"],
               "valid_pct_shape_only": float(100 * aux["solved"][i0:].mean()),
               "joint_limit_violations": m["joint_limit_violations"], "planning_margin_violations_all": m["planning_margin_violations"],
               "planning_margin_violations_shape_only": int((~plan_ok[i0:]).sum()), "y_below_my_violations": m["y_below_my_violations"],
               "workspace_violations": m["workspace_violations"], "near_singular_points": m["near_singular_points"],
               "min_sigma2_mm_per_rad": m["min_sigma2_mm_per_rad"], "min_joint_limit_margin_deg": m["min_joint_limit_margin_deg"],
               "max_phi3_deviation_from_reference_deg": m["max_phi3_deviation_from_phaseB_deg"],
               "max_joint_velocity_deg_s": max(m["max_joint_velocity_deg_s"]), "max_joint_acceleration_deg_s2": max(m["max_joint_acceleration_deg_s2"]),
               "trajectory_completion_pct": m["trajectory_completion_pct"], "wall_ms_per_waypoint": 1e3 * wall / len(ref.P),
               "iterations_mean": m.get("iterations_mean", "")}
        row.update({f"fk_{k}": v for k, v in sm.items()})
        rows.append(row)
        print(f"  {name:6s} {key:18s} rmse {row['cartesian_rmse_mm']:.3e} valid(all) {row['valid_pct_all']:.1f}% margin-viol(shape) {row['planning_margin_violations_shape_only']:4d} "
              f"fk shape dev rms {sm['shape_rms_dev_mm']:.3e}", flush=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(SH.OUT / name / "IK_comparison_results.csv", cols, [[r.get(c, "") for c in cols] for r in rows])
    np.savez(SH.OUT / name / "solutions_all.npz", t=ref.t, P=ref.P, **sol)
    return rows


def median_seed(rows):
    a = sorted([r for r in rows if r["method"] == "ANN"], key=lambda r: r["cartesian_rmse_mm"])
    return int(a[len(a) // 2]["ann_seed"])


# ------------------------------------------------------------------ phase D
def _sim_row(key, name, ref, i0, Q, cfg, backlash=None, speed=1.0, keep_pen=False):
    """One step-plan + MuJoCo run; returns a row and (optionally) the shape-part pen path."""
    refs = dataclasses.replace(ref, t=ref.t / speed) if speed != 1.0 else ref
    plan = ST.make_plan(Q, refs, cfg, backlash_deg=None if backlash is None else [backlash] * 3)
    feas = ST.feasibility(plan, refs, cfg)
    ev, ev_err, Pf = ST.event_checks(plan, refs)
    log = MX.run(plan, refs, cfg, variant=VARIANT)
    an = MX.analyse(log, refs)
    sm = an["summary"]
    gates = safety_gates(feas, ev, sm, flagged_ik=0)
    t0s = refs.t[i0]
    on = (log["t"] >= t0s) & (log["t"] <= refs.t[-1] + 0.4)   # incl. the 0.4 s tail so servo lag at the end is inside the window
    mj = SH.shape_metrics(name, log["pen"][on])
    on_ev = (plan.ev_t >= t0s)
    st = SH.shape_metrics(name, Pf[on_ev])
    ek = an["err_at_waypoints"]
    row = {"shape": name, "run": key, "method": method_of(key), "class": CLASS[method_of(key)],
           "speed_factor": speed, "pen_speed_mm_s": 10.0 * speed, "backlash_deg": 0.0 if backlash is None else backlash,
           "duration_s": float(refs.t[-1]), "total_steps": feas["steps_total"],
           "direction_reversals_total": sum(feas["direction_reversals"]), "direction_reversals_m1": feas["direction_reversals"][0],
           "direction_reversals_m2": feas["direction_reversals"][1], "direction_reversals_m3": feas["direction_reversals"][2],
           "max_planned_step_rate_hz": max(feas["max_planned_step_rate_hz"]), "max_planned_step_accel_hz_s": max(feas["max_planned_step_accel_hz_s"]),
           "min_step_interval_ms": min(feas["min_step_interval_ms"]),
           "step_rate_gate_ok": not (feas["planned_rate_violations"] or feas["intervals_exceeding_max_step_rate"] or feas["step_interval_violations"]),
           "step_accel_gate_ok": not feas["planned_accel_violations"],
           "step_model_rms_error_mm": ev["rms_pen_error_mm"], "step_model_max_error_mm": ev["max_pen_error_mm"],
           "mujoco_waypoint_rms_mm": sm["waypoint_error_rms_mm"], "mujoco_waypoint_max_mm": sm["waypoint_error_max_mm"],
           "mujoco_shape_part_rms_mm": float(np.sqrt((ek[i0:] ** 2).mean())), "mujoco_approach_part_rms_mm": float(np.sqrt((ek[:i0] ** 2).mean())),
           "mujoco_min_Y_mm": sm["min_Y_mm"], "mujoco_y_below_my": sm["y_below_my_violations"],
           "mujoco_planning_margin_violations": sm["planning_margin_violations"], "mujoco_joint_limit_violations": sm["joint_limit_violations_physical"],
           "max_servo_following_error_deg": sm["max_servo_following_error_deg"],
           "torque_saturated_fraction_max_joint": max(log["info"]["torque_saturated_fraction_per_joint"]),
           "passes_all_simulation_safety_gates": len(gates) == 0, "failed_gates": "; ".join(gates)}
    row.update({f"mj_{k}": v for k, v in mj.items()})
    row.update({f"step_{k}": v for k, v in st.items()})
    return row, (log["pen"][on].astype(np.float32) if keep_pen else None)


def phase_d(name, extras=True):
    ref = SH.load_shape_ref(name); cfg = ref.cfg; ic = cfg["ik_comparison"]
    i0 = SH.shape_slice(ref)
    seeds = ic["ann"]["seeds"]
    sol = np.load(SH.OUT / name / "solutions_all.npz")
    import csv
    rows_c = list(csv.DictReader(open(SH.OUT / name / "IK_comparison_results.csv")))
    for r in rows_c:
        r["cartesian_rmse_mm"] = float(r["cartesian_rmse_mm"]); r["ann_seed"] = r["ann_seed"]
    med = median_seed([{**r, "ann_seed": int(r["ann_seed"]) if r["ann_seed"] != "" else ""} for r in rows_c])
    rep = {"Analytic": "Analytic", "NullSpace": "NullSpace", "ANN": f"ANN_seed{med}", "ANN_FABRIK": f"ANN_FABRIK_seed{med}"}
    base, t0 = [], time.time()
    paths = {}
    for key in keys_for(seeds):
        keep = key in rep.values()
        r, pen = _sim_row(key, name, ref, i0, sol[key], cfg, keep_pen=keep)
        base.append(r)
        if pen is not None:
            paths[f"{key}__baseline"] = pen
        print(f"  [{time.time()-t0:4.0f}s] {name:6s} {key:18s} mj wp rms {r['mujoco_waypoint_rms_mm']:.3f} shape-part rms {r['mujoco_shape_part_rms_mm']:.3f} "
              f"shape dev rms {r['mj_shape_rms_dev_mm']:.3f} gates {'PASS' if r['passes_all_simulation_safety_gates'] else 'FAIL: ' + r['failed_gates']}", flush=True)
    cols = list(dict.fromkeys(k for r in base for k in r))
    write_csv(SH.OUT / name / "phase_d_summary.csv", cols, [[r.get(c, "") for c in cols] for r in base])
    sens = []
    if extras:
        for label, key in rep.items():
            for b in ss_backlash(cfg):
                if b == 0.0:
                    continue
                r, pen = _sim_row(key, name, ref, i0, sol[key], cfg, backlash=b, keep_pen=(b == 1.0))
                r["study"] = "backlash"; sens.append(r)
                if pen is not None:
                    paths[f"{key}__backlash{b}"] = pen
            print(f"  [{time.time()-t0:4.0f}s] {name:6s} backlash {key}: " + ", ".join(
                f"{r['backlash_deg']}deg -> shape dev rms {r['mj_shape_rms_dev_mm']:.2f}" for r in sens if r['run'] == key and r['study'] == 'backlash'), flush=True)
        for label, key in rep.items():
            for s in (2.0, 3.0, 4.0, 5.0):
                r, pen = _sim_row(key, name, ref, i0, sol[key], cfg, speed=s, keep_pen=(s == 5.0 and label == "Analytic"))
                r["study"] = "speed"; sens.append(r)
                if pen is not None:
                    paths[f"{key}__speed{s}"] = pen
            print(f"  [{time.time()-t0:4.0f}s] {name:6s} speed {key}: " + ", ".join(
                f"{r['pen_speed_mm_s']:.0f}mm/s -> rms {r['mujoco_waypoint_rms_mm']:.2f} rate-ok {r['step_rate_gate_ok']} acc-ok {r['step_accel_gate_ok']}"
                for r in sens if r['run'] == key and r['study'] == 'speed'), flush=True)
        # baseline rows of the representative runs also belong to both studies (speed 1x, backlash 0)
        cols2 = list(dict.fromkeys(k for r in sens + base for k in r))
        write_csv(SH.OUT / name / "phase_d_sensitivity.csv", cols2,
                  [[r.get(c, "") for c in cols2] for r in ([{**b, "study": "baseline"} for b in base if b["run"] in rep.values()] + sens)])
    np.savez_compressed(SH.OUT / name / "pen_paths.npz", **paths)
    jdump(SH.OUT / name / "hardware_candidate_runs.json", {"median_ann_seed_by_ik_rmse": med, "runs": rep})
    return base, sens


def ss_backlash(cfg):
    return cfg["stepper_sim"]["backlash_sensitivity_deg"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["refs", "train", "c", "d"])
    ap.add_argument("shape", nargs="?", choices=["circle", "square"])
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    if a.stage == "refs":
        for nm in ("circle", "square"):
            SH.build_reference(nm)
    elif a.stage == "train":
        train(a.shape, a.seeds)
    elif a.stage == "c":
        phase_c(a.shape)
    else:
        phase_d(a.shape)
