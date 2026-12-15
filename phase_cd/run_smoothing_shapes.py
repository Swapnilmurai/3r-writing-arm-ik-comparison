"""run_smoothing_shapes.py -- the frozen smoothing protocol of run_smoothing_ablation.py applied unchanged to the circle and the square.

Protocol (identical to the ROBOT ablation; nothing tuned for these shapes): zero-phase Gaussian filter,
sigma = SIGMA_WAYPOINTS waypoints, mode "nearest", on every joint column of each method's joint trajectory, before ST.make_plan.
Model: MuJoCo record model 'lalit' only (free air, backlash 0, assumed servo values).  Raw rows are produced by the same code as
run_shapes.phase_d (run_shapes._sim_row), so they must reproduce the stored shape results; this is checked by the caller.

SIMULATED.  Step-rate / step-acceleration limits, servo values and the torque limit are ASSUMED; nothing is measured on the arm.

Run:  python -m phase_cd.run_smoothing_shapes
Out:  results/phase_cd/smoothing_ablation/shapes/smoothing_shapes_lalit.csv, pen_paths_shapes.npz
"""
import time

import numpy as np

from . import shapes as SH
from .common import RESULTS, evaluate, jdump, write_csv
from .run_shapes import _sim_row, keys_for
from .run_smoothing_ablation import SIGMA_WAYPOINTS, smooth

OUT = RESULTS / "smoothing_ablation" / "shapes"


def main(names=("circle", "square")):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, paths, dev = [], {}, {}
    t0 = time.time()
    for name in names:
        ref = SH.load_shape_ref(name); cfg = ref.cfg; ic = cfg["ik_comparison"]
        i0 = SH.shape_slice(ref)
        sol = np.load(SH.OUT / name / "solutions_all.npz")
        for key in keys_for(ic["ann"]["seeds"]):
            Q = sol[key]; Qs = smooth(Q)
            dev[f"{name}/{key}"] = {"max_joint_change_deg": float(np.rad2deg(np.abs(Qs - Q)).max()),
                                    "start_change_deg": float(np.rad2deg(np.abs(Qs[0] - Q[0])).max()),
                                    "end_change_deg": float(np.rad2deg(np.abs(Qs[-1] - Q[-1])).max())}
            for cond, QQ in (("raw", Q), ("smoothed", Qs)):
                m, _, _ = evaluate(QQ, ref, ic)
                r, pen = _sim_row(key, name, ref, i0, QQ, cfg, keep_pen=True)
                r["condition"] = cond
                r["ik_rmse_mm_computational"] = m["cartesian_rmse_mm"]
                rows.append(r)
                paths[f"{name}__{key}__{cond}"] = pen
                print(f"  {name:6s} {key:18s} {cond:8s} accel {r['max_planned_step_accel_hz_s']:7.1f}  "
                      f"wp rms {r['mujoco_waypoint_rms_mm']:.4f}  outline dev {r['mj_shape_rms_dev_mm']:.4f}  "
                      f"{'PASS' if r['passes_all_simulation_safety_gates'] else 'FAIL'} {r['failed_gates']}", flush=True)
    keys = list(rows[0].keys())
    write_csv(OUT / "smoothing_shapes_lalit.csv", keys, [[r.get(k, "") for k in keys] for r in rows])
    np.savez_compressed(OUT / "pen_paths_shapes.npz", **paths)
    jdump(OUT / "protocol_shapes.json", {"filter": "zero-phase Gaussian (scipy.ndimage.gaussian_filter1d), mode nearest, on joint angles, before make_plan",
                                         "sigma_waypoints": SIGMA_WAYPOINTS, "model": "lalit", "tasks": list(names), "change_vs_raw": dev,
                                         "basis": "SIMULATED; step-rate/accel limits, servo values and torque limit are assumed"})
    print(f"done in {time.time() - t0:.0f} s")
    return rows


if __name__ == "__main__":
    main()
