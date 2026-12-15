"""run_phase_c.py -- Phase C: fair comparison of six IK methods on the verified Phase B ROBOT path.

All numbers produced here are COMPUTATIONAL: joint trajectories evaluated with the nominal forward kinematics
(link lengths 120 / 100 / 57.5 mm) and the Phase B time stamps. They are not MuJoCo results (Phase D) and not measurements.

Run (after python -m phase_cd.train_ann):   python -m phase_cd.run_phase_c            (about 3 min)
Out: results/phase_cd/phase_c/  IK_comparison_results.csv, IK_comparison_summary.json, reference_check.csv,
     joint_solutions/<method>.csv, supplementary_*.csv, stress_test.npz
"""
import json
import platform
import tracemalloc
from pathlib import Path

import numpy as np

from . import ik_six as S
from .ann_numpy import ANNModel
from .common import RESULTS, K, evaluate, jdump, load_ref, verify_reference, write_csv, wrap

OUT = RESULTS / "phase_c"


def flat(prefix, v):
    return {f"{prefix}_q{j + 1}": float(v[j]) for j in range(3)}


def row_from(name, variant, seed, m, ref, timing, mem_kb, model_bytes, n_params, extra):
    form, resolution = S.FORMULATION[name]
    r = {"method": name, "variant": variant, "ann_seed": "" if seed is None else seed,
         "task_formulation": form, "redundancy_resolution": resolution, "metric_basis": "computational (nominal FK, Phase B time stamps)",
         "n_waypoints": len(ref.P)}
    skip = {"max_joint_velocity_deg_s", "rms_joint_velocity_deg_s", "max_joint_acceleration_deg_s2", "max_consecutive_waypoint_change_deg"}
    for k, v in m.items():
        if k not in skip:
            r[k] = v
    r.update(flat("max_joint_velocity_deg_s", m["max_joint_velocity_deg_s"]))
    r.update(flat("rms_joint_velocity_deg_s", m["rms_joint_velocity_deg_s"]))
    r.update(flat("max_joint_acceleration_deg_s2", m["max_joint_acceleration_deg_s2"]))
    r.update(flat("max_consecutive_waypoint_change_deg", m["max_consecutive_waypoint_change_deg"]))
    r.update({"compute_time_s_mean": timing[0], "compute_time_s_sd": timing[1],
              "compute_time_us_per_waypoint": 1e6 * timing[0] / len(ref.P), "peak_python_memory_kb": mem_kb,
              "model_size_bytes": model_bytes, "model_parameters": n_params})
    r.update(extra)
    return r


def peak_mem_kb(fn, ref, ctx):
    tracemalloc.start()
    fn(ref, ctx)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024.0


def main():
    ref = load_ref(); cfg = ref.cfg; ic = cfg["ik_comparison"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "joint_solutions").mkdir(exist_ok=True)

    # ---- 0 reference check
    chk = verify_reference(ref)
    write_csv(OUT / "reference_check.csv", ["check", "recomputed", "reported", "abs_diff", "tolerance", "ok"],
              [[c["check"], c["recomputed"], c["reported"], c["abs_diff"], c["tolerance"], c["ok"]] for c in chk])
    print("Phase B reference check:", "all OK" if all(c["ok"] for c in chk) else [c["check"] for c in chk if not c["ok"]])

    # ---- 1 ANN models
    seeds = ic["ann"]["seeds"]
    models = {s: ANNModel(OUT / "ann_models" / f"ann_seed{s}.npz") for s in seeds}
    ann_test = {s: models[s].meta for s in seeds}

    rows, store = [], {}
    reps = ic["timing_repeats"]
    runs = []
    for name in S.METHODS:
        if name in ("ANN", "ANN_FABRIK"):
            runs += [(name, f"seed{s}", s) for s in seeds]
        else:
            runs.append((name, "", None))
    for name, variant, seed in runs:
        ctx = {"ann": models[seed]} if seed is not None else {}
        fn = S.SOLVERS[name]
        mean, sd, res = S.timed(fn, ref, ctx, reps)
        mem = peak_mem_kb(fn, ref, ctx)
        m, e, aux = evaluate(res.Q, ref, ic, res.iters, res.flagged)
        mb = models[seed].size_bytes if seed is not None else 0
        npar = models[seed].n_params if seed is not None else 0
        extra = {}
        if seed is not None:
            extra = {"ann_heldout_test_pos_rmse_mm": ann_test[seed]["test_pos_err_rmse_mm"],
                     "ann_heldout_test_pos_max_mm": ann_test[seed]["test_pos_err_max_mm"],
                     "ann_train_seconds": ann_test[seed]["train_seconds"]}
        rows.append(row_from(name, variant, seed, m, ref, (mean, sd), mem, mb, npar, extra))
        key = f"{name}{('_' + variant) if variant else ''}"
        store[key] = dict(Q=res.Q, e=e, aux=aux, flagged=res.flagged, iters=res.iters)
        write_csv(OUT / "joint_solutions" / f"{key}.csv", ["i", "t_s", "q1_deg", "q2_deg", "q3_deg"],
                  [[i, f"{ref.t[i]:.4f}", *[f"{x:.9f}" for x in np.rad2deg(res.Q[i])]] for i in range(len(ref.P))])
        print(f"  {key:18s} rmse {m['cartesian_rmse_mm']:.3e} max {m['cartesian_max_error_mm']:.3e} solved {m['solved_pct']:.1f}% "
              f"completion {m['trajectory_completion_pct']:.1f}% limit-viol {m['joint_limit_violations']} time {1e3*mean:.0f} ms")

    # ---- mean / sd rows over the five ANN seeds
    num_keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    for name in ("ANN", "ANN_FABRIK"):
        sub = [r for r in rows if r["method"] == name]
        for tag, fn in (("mean", np.mean), ("sd", lambda a: np.std(a, ddof=1))):
            r = {"method": name, "variant": f"{tag}_over_{len(sub)}_seeds", "ann_seed": "",
                 "task_formulation": sub[0]["task_formulation"], "redundancy_resolution": sub[0]["redundancy_resolution"],
                 "metric_basis": sub[0]["metric_basis"], "n_waypoints": sub[0]["n_waypoints"]}
            for k in num_keys:
                if k in ("n_waypoints", "ann_seed"):
                    continue
                vals = [x[k] for x in sub if k in x]
                r[k] = float(fn(vals)) if vals else ""
            rows.append(r)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    write_csv(OUT / "IK_comparison_results.csv", cols, [[r.get(c, "") for c in cols] for r in rows])

    # ---- ANN training summary
    write_csv(OUT / "ann_training_summary.csv",
              ["seed", "train_seconds", "final_train_mse_scaled", "final_val_mse_scaled", "heldout_test_n", "test_pos_rmse_mm",
               "test_pos_mean_mm", "test_pos_max_mm", "test_joint_rmse_q1_deg", "test_joint_rmse_q2_deg", "test_joint_rmse_q3_deg",
               "test_phi3_rmse_deg", "parameters", "model_bytes_float32"],
              [[s, ann_test[s]["train_seconds"], ann_test[s]["final_train_mse_scaled"], ann_test[s]["final_val_mse_scaled"],
                ann_test[s]["test_n"], ann_test[s]["test_pos_err_rmse_mm"], ann_test[s]["test_pos_err_mean_mm"],
                ann_test[s]["test_pos_err_max_mm"], *ann_test[s]["test_joint_rmse_deg"], ann_test[s]["test_phi3_err_rmse_deg"],
                models[s].n_params, models[s].size_bytes] for s in seeds])

    # ---- supplementary S1: why the analytic method needs the planner (redundancy policy ablation)
    sup1 = redundancy_policy_ablation(ref)
    write_csv(OUT / "supplementary_S1_analytic_policy_ablation.csv", list(sup1[0].keys()), [list(r.values()) for r in sup1])
    # ---- supplementary S2: null-space gain sensitivity (reported, not tuned)
    sup2 = []
    for f in ic["nullspace"]["sweep_factors"]:
        res = S.solve_nullspace(ref, None, gain_factor=f)
        m, e, aux = evaluate(res.Q, ref, ic, res.iters, res.flagged)
        sup2.append({"gain_factor": f, "gain_rad_per_mm": ic["nullspace"]["gain_rad_per_mm"] * f, "solved_pct": m["solved_pct"],
                     "trajectory_completion_pct": m["trajectory_completion_pct"], "joint_limit_violations": m["joint_limit_violations"],
                     "planning_margin_violations": m["planning_margin_violations"], "min_sigma2_mm_per_rad": m["min_sigma2_mm_per_rad"],
                     "min_joint_limit_margin_deg": m["min_joint_limit_margin_deg"], "cartesian_max_error_mm": m["cartesian_max_error_mm"],
                     "max_phi3_deviation_from_phaseB_deg": m["max_phi3_deviation_from_phaseB_deg"],
                     "max_consecutive_waypoint_change_any_deg": m["max_consecutive_waypoint_change_any_deg"]})
        print(f"  null-space gain x{f}: completion {m['trajectory_completion_pct']:.1f}% limit-viol {m['joint_limit_violations']} margin-viol {m['planning_margin_violations']}")
    write_csv(OUT / "supplementary_S2_nullspace_gain_sensitivity.csv", list(sup2[0].keys()), [list(r.values()) for r in sup2])
    # ---- supplementary S3: singularity stress test (Jacobian methods only)
    st = stress_test(ref)
    np.savez(OUT / "stress_test.npz", **{k: v for k, v in st["arrays"].items()})
    write_csv(OUT / "supplementary_S3_singularity_stress_test.csv", list(st["rows"][0].keys()), [list(r.values()) for r in st["rows"]])

    # keep raw solutions for the figures and for Phase D
    np.savez(OUT / "solutions_all.npz", t=ref.t, P=ref.P, **{k: v["Q"] for k, v in store.items()})
    jdump(OUT / "IK_comparison_summary.json", {
        "reference_check_all_ok": all(c["ok"] for c in chk), "python": platform.python_version(),
        "n_waypoints": len(ref.P), "methods": S.METHODS, "ann_seeds": seeds,
        "conditions": {"branch": ic["branch"], "tol_pos_mm": ic["tol_pos_mm"], "max_iterations": ic["max_iterations"],
                       "practical_tolerance_mm": ic["practical_tolerance_mm"], "start": "home (-45,-45,-45) deg",
                       "operating_limits_deg": [np.rad2deg(ref.qmin), np.rad2deg(ref.qmax)], "m_y_mm": ref.m_y,
                       "link_lengths_mm": ref.L, "timing": f"per-waypoint calls, one process, {reps} repeats after one warm-up"}})
    return rows, store


def redundancy_policy_ablation(ref):
    """Closed-form IK with simple POINTWISE redundancy policies instead of the planner's phi3 (no continuity logic):
    shows the cost of not planning the redundancy. Same path, same limits, branch -1, start at the home pen point."""
    N = len(ref.P)
    ic = ref.cfg["ik_comparison"]
    P = ref.P
    bearing = np.arctan2(P[:, 0], P[:, 1])
    phi_home = np.cumsum(ref.q_home)[2]
    policies = {
        "Phase B planned phi3 (reference)": ref.phi3_ref,
        "constant phi3 = home value": np.full(N, phi_home),
        "radial: phi3 = bearing + home offset": bearing + (phi_home - bearing[0]),
    }
    rows = []
    for name, phi in policies.items():
        Q, ok = K.ik_given_phi3(P, phi, ref.branch, ref.L)
        m, e, aux = evaluate(Q, ref, ic)
        rows.append({"policy": name, "reachable_pct": float(100 * ok.mean()), "solved_pct": m["solved_pct"],
                     "joint_limit_violations": m["joint_limit_violations"], "trajectory_completion_pct": m["trajectory_completion_pct"],
                     "max_consecutive_waypoint_change_any_deg": m["max_consecutive_waypoint_change_any_deg"],
                     "max_joint_velocity_deg_s_max_over_joints": max(m["max_joint_velocity_deg_s"]),
                     "min_sigma2_mm_per_rad": m["min_sigma2_mm_per_rad"], "min_joint_limit_margin_deg": m["min_joint_limit_margin_deg"]})
    Qe, oke = ref.arm.ik_equal_curl(ref.arm.from_quadrant(P))      # equal-curl q3 = q2 (policy of the rejected manuscript)
    m, e, aux = evaluate(Qe, ref, ic)
    rows.append({"policy": "equal curl q3 = q2 (earlier policy)", "reachable_pct": float(100 * oke.mean()), "solved_pct": m["solved_pct"],
                 "joint_limit_violations": m["joint_limit_violations"], "trajectory_completion_pct": m["trajectory_completion_pct"],
                 "max_consecutive_waypoint_change_any_deg": m["max_consecutive_waypoint_change_any_deg"],
                 "max_joint_velocity_deg_s_max_over_joints": max(m["max_joint_velocity_deg_s"]),
                 "min_sigma2_mm_per_rad": m["min_sigma2_mm_per_rad"], "min_joint_limit_margin_deg": m["min_joint_limit_margin_deg"]})
    return rows


def stress_test(ref):
    """Supplementary: the three Jacobian methods on a straight line toward the stretched-arm singularity (r = 277.5 mm),
    out and back, at the same spacing. NOT the ROBOT path. Joint limits are not enforced here (the test is about numerics)."""
    sc = ref.cfg["ik_comparison"]["stress_test"]; ic = ref.cfg["ik_comparison"]
    n = int(np.ceil((sc["y_end_mm"] - sc["y_start_mm"]) / sc["spacing_mm"])) + 1
    ys = np.linspace(sc["y_start_mm"], sc["y_end_mm"], n)
    ys = np.r_[ys, ys[-2::-1]]
    P = np.c_[np.full(len(ys), sc["x_mm"]), ys]
    q0, ok = K.ik_given_phi3(P[0], 0.0, ref.branch, ref.L)
    assert ok
    from dataclasses import replace
    sref = replace(ref, P=P, t=np.arange(len(P)) * 0.016, q_home=q0, phi3_ref=np.zeros(len(P)))
    out, arrays, rows = {}, {"y": ys}, []
    for name, fn in (("DLS_adaptive", S.solve_dls), ("Pseudoinverse", S.solve_pinv), ("NullSpace", S.solve_nullspace)):
        r = fn(sref, None)
        e = np.linalg.norm(K.fk(r.Q, ref.L) - P, axis=1)
        s1, s2 = K.singular_values(K.jacobian(r.Q, ref.L))
        dq = np.rad2deg(np.abs(np.diff(r.Q, axis=0)).max(1))
        solved = (e < ic["tol_pos_mm"]) & ~r.flagged
        first_bad = int(np.argmax(~solved)) if (~solved).any() else len(P)
        reach = ys <= 277.5
        rows.append({"method": name, "waypoints": len(P), "waypoints_reachable": int(reach.sum()),
                     "solved_reachable_pct": float(100 * solved[reach].mean()), "solved_pct": float(100 * solved.mean()),
                     "completion_pct": float(100 * first_bad / len(P)), "flagged_by_monitor": int(r.flagged.sum()),
                     "max_cartesian_error_mm": float(e.max()), "min_sigma2_mm_per_rad": float(s2.min()),
                     "max_condition_number": float((s1 / np.maximum(s2, 1e-12)).max()),
                     "max_joint_step_deg": float(dq.max()), "max_error_unreachable_mm": float(e[~reach].max()), "max_iterations": int(r.iters.max()),
                     "mean_iterations": float(r.iters.mean())})
        arrays[f"{name}_Q"] = r.Q; arrays[f"{name}_err"] = e; arrays[f"{name}_s2"] = s2; arrays[f"{name}_dq"] = np.r_[0, dq]
        arrays[f"{name}_flag"] = r.flagged
        print(f"  stress {name:14s} solved {rows[-1]['solved_pct']:.1f}% maxerr {rows[-1]['max_cartesian_error_mm']:.2e} max step {rows[-1]['max_joint_step_deg']:.2f} deg s2min {rows[-1]['min_sigma2_mm_per_rad']:.2f}")
    return {"rows": rows, "arrays": arrays}


if __name__ == "__main__":
    main()
