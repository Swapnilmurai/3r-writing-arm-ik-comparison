"""run_ola_shapes.py -- OLA on the circle and the square, with the parameters fixed on ROBOT (NOT re-tuned): a generalisation check.
SIMULATED only (MuJoCo 'lalit' record model, as run_shapes.py).  Out: results/phase_cd/online_lookahead/shapes_OLA.csv"""
import numpy as np
import pandas as pd

from . import run_shapes as RS
from . import shapes as SH
from .common import RESULTS, K, evaluate, write_csv
from .online_lookahead import OLAParams, solve_ola

OUT = RESULTS / "online_lookahead"
RS.CLASS["OLA"] = "A*"


def main():
    rows = []
    for name in ("circle", "square"):
        ref = SH.load_shape_ref(name); cfg = ref.cfg; ic = cfg["ik_comparison"]; i0 = SH.shape_slice(ref)
        res = solve_ola(ref, None, OLAParams(horizon=60, smooth_T=10.0))
        m, e, aux = evaluate(res.Q, ref, ic, res.iters, res.flagged)
        sm = SH.shape_metrics(name, K.fk(res.Q, ref.L)[i0:])
        row, _ = RS._sim_row("OLA", name, ref, i0, res.Q, cfg)
        row.update({"valid_pct_all": m["solved_pct"], "joint_limit_violations": m["joint_limit_violations"],
                    "planning_margin_violations_all": m["planning_margin_violations"], "min_joint_limit_margin_deg": m["min_joint_limit_margin_deg"],
                    "max_joint_acceleration_deg_s2": max(m["max_joint_acceleration_deg_s2"]), "cartesian_rmse_mm": m["cartesian_rmse_mm"],
                    "fallbacks": res.info["fallbacks"], "fk_shape_rms_dev_mm": sm["shape_rms_dev_mm"]})
        rows.append(row)
        print(f"  {name:6s} OLA valid {m['solved_pct']:.1f}%  minMargin {m['min_joint_limit_margin_deg']:.2f}  maxAcc {row['max_joint_acceleration_deg_s2']:.1f}  "
              f"fallbacks {res.info['fallbacks']}  step-accel {row['max_planned_step_accel_hz_s']:.1f}  MuJoCo wp rms {row['mujoco_waypoint_rms_mm']:.3f} max {row['mujoco_waypoint_max_mm']:.3f}  "
              f"{'PASS' if row['passes_all_simulation_safety_gates'] else 'FAIL: ' + row['failed_gates']}", flush=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(OUT / "shapes_OLA.csv", cols, [[r.get(c, "") for c in cols] for r in rows])
    # same columns of the six methods for the same shapes (read from the stored shape results)
    for name in ("circle", "square"):
        d = pd.read_csv(RESULTS / "shapes" / name / "phase_d_summary.csv"); c = pd.read_csv(RESULTS / "shapes" / name / "IK_comparison_results.csv")
        d = d[d.speed_factor == 1.0]
        d = d[(d.backlash_deg == 0.0)]
        print(name); print(d[["run", "max_planned_step_accel_hz_s", "mujoco_waypoint_rms_mm", "mujoco_waypoint_max_mm", "passes_all_simulation_safety_gates"]].round(3).to_string(index=False))
        print(c[["run", "valid_pct_all", "min_joint_limit_margin_deg", "max_joint_acceleration_deg_s2"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
