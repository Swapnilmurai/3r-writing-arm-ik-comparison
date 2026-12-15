"""shapes.py -- circle (radius 20 mm) and square (side 20 mm) test paths for the six IK methods.

COMPUTED / SIMULATED only; nothing here is measured on the arm.

The shapes go through exactly the machinery of the ROBOT path:
  * approach: straight pen line from the home pen point to the shape start (drawn: the arm has no pen lift), same spacing;
  * redundancy parameter phi3 and elbow branch: redundancy_ik.solve_path (offline dynamic programme), same settings;
  * time law: phase_b_robot.time_law with the same 10 mm/s, 50 mm/s^2 and corner rule (stop at turns > 30 deg);
  * the six methods, the validity rule, the step model and the MuJoCo executor are the ones of Phase C and D, unchanged.
A single stroke: the circle starts at its west point and runs clockwise; the square starts at its lower-left corner and
runs clockwise (up, right, down, left).
"""
import csv
import json
from pathlib import Path

import numpy as np

from .common import PROJECT, RESULTS, K, jdump, load_ref
import phase_b_robot as PB                                   # noqa: E402  (time_law, line)
from redundancy_ik import RIKSettings, solve_path            # noqa: E402

CENTRE = (-60.0, 120.0)        # mm, quadrant frame; chosen from the placement screen (both shapes fit with one phi3)
RADIUS = 20.0                  # mm
SIDE = 20.0                    # mm
OUT = RESULTS / "shapes"


def circle_points(centre, r, ds):
    n = int(np.ceil(2 * np.pi * r / ds))
    th = np.linspace(0.0, 2 * np.pi, n + 1)
    c = np.asarray(centre, float)
    return c + r * np.c_[-np.cos(th), np.sin(th)]            # west, then north, east, south, back to west (clockwise)


def square_points(centre, side, ds):
    h = side / 2
    c = np.asarray(centre, float)
    V = np.array([[-h, -h], [-h, h], [h, h], [h, -h], [-h, -h]]) + c   # LL -> UL -> UR -> LR -> LL (clockwise)
    parts = [PB.line(V[i], V[i + 1], ds) for i in range(4)]
    return np.vstack([parts[0]] + [p[1:] for p in parts[1:]])


def nominal(name, centre=CENTRE):
    """Ideal shape as a dense polyline (for distance-to-curve metrics)."""
    return circle_points(centre, RADIUS, 0.05) if name == "circle" else square_points(centre, SIDE, 0.05)


def shape_points(name, centre, ds):
    return circle_points(centre, RADIUS, ds) if name == "circle" else square_points(centre, SIDE, ds)


def build_reference(name, centre=CENTRE):
    """Plan approach + shape, write the Phase-B-format CSVs, return the folder and a verification dict."""
    base = load_ref()
    arm, cfg = base.arm, base.cfg
    tk, tr = cfg["task"], cfg["trajectory"]
    jm = np.deg2rad(tk["joint_limit_margin_deg"])
    qmin, qmax = arm.q_min + jm, arm.q_max - jm
    L = arm.L
    home_pen = K.fk(arm.q_home, L)
    ds = tk["path_spacing_mm"]
    shp = shape_points(name, centre, ds)
    app = PB.line(home_pen, shp[0], ds)
    P = np.vstack([app, shp[1:]])
    seg = ["approach"] * len(app) + [name] * (len(shp) - 1)
    q, phi3, br, info = solve_path(P, L, qmin, qmax, q_start=arm.q_home, st=RIKSettings())
    t, v, qd, qdd, n_corner = PB.time_law(P, q, tr["pen_speed_mm_s"], tr["pen_accel_mm_s2"], tr["corner_angle_deg"],
                                          np.deg2rad(tr["joint_speed_limit_deg_s"]))
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    Pfk = K.fk(q, L)
    err = np.linalg.norm(Pfk - P, axis=1)
    s1, s2 = K.singular_values(K.jacobian(q, L))
    jmg = np.rad2deg(np.minimum(q - arm.q_min, arm.q_max - q).min(1))
    bm = base.region.margin(P)
    with open(folder / "cartesian.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["i", "t_s", "X_mm", "Y_mm", "segment", "pen_speed_mm_s", "boundary_margin_mm"])
        for i in range(len(P)):
            w.writerow([i, f"{t[i]:.4f}", f"{P[i,0]:.4f}", f"{P[i,1]:.4f}", seg[i], f"{v[i]:.4f}", f"{bm[i]:.3f}"])
    qdeg = np.rad2deg(q)
    qd_pt = np.rad2deg(np.vstack([np.zeros(3), (qd[:-1] + qd[1:]) / 2, np.zeros(3)]))
    with open(folder / "joints.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["i", "t_s", "q1_deg", "q2_deg", "q3_deg", "q1dot_deg_s", "q2dot_deg_s", "q3dot_deg_s",
                    "phi3_deg", "branch", "sigma1_mm_rad", "sigma2_mm_rad", "joint_limit_margin_deg", "pen_error_mm"])
        for i in range(len(P)):
            w.writerow([i, f"{t[i]:.4f}", *[f"{x:.6f}" for x in qdeg[i]], *[f"{x:.4f}" for x in qd_pt[i]],
                        f"{np.rad2deg(phi3[i]):.4f}", int(br[i]), f"{s1[i]:.3f}", f"{s2[i]:.3f}", f"{jmg[i]:.3f}", f"{err[i]:.2e}"])
    i0 = len(app) - 1
    V = {"shape": name, "centre_mm": list(centre), "radius_mm": RADIUS if name == "circle" else None,
         "side_mm": SIDE if name == "square" else None, "waypoints": int(len(P)), "approach_waypoints": int(len(app)),
         "shape_start_index": int(i0), "shape_start_time_s": float(t[i0]), "duration_s": float(t[-1]),
         "shape_duration_s": float(t[-1] - t[i0]), "approach_length_mm": float(np.linalg.norm(shp[0] - home_pen)),
         "shape_length_mm": float(np.linalg.norm(np.diff(shp, axis=0), axis=1).sum()),
         "corners_with_stop": n_corner, "max_cartesian_error_mm": float(err.max()),
         "min_sigma2_mm_per_rad": float(s2.min()), "min_joint_limit_margin_to_physical_deg": float(jmg.min()),
         "min_boundary_margin_mm": float(bm.min()), "min_Y_mm": float(Pfk[:, 1].min()),
         "max_joint_speed_deg_s": np.rad2deg(np.abs(qd).max(0)).round(3).tolist(),
         "max_joint_accel_deg_s2": np.rad2deg(np.abs(qdd).max(0)).round(2).tolist(),
         "branch_switches": info["branch_switches"], "elbow_branch_used": sorted(set(np.sign(br).astype(int).tolist())),
         "phi3_range_deg": [float(np.rad2deg(phi3.min())), float(np.rad2deg(phi3.max()))],
         "joint_limit_violations_planning": int((~K.within(q, qmin, qmax)).sum()),
         "evidence_class": "computational (planner output; not simulated, not measured)"}
    jdump(folder / "verification.json", {"verification": V, "ik_info": info})
    return folder, V


def load_shape_ref(name):
    folder = OUT / name
    return load_ref(cartesian_csv=folder / "cartesian.csv", joints_csv=folder / "joints.csv")


def shape_slice(ref):
    """Index of the first waypoint on the shape itself (the approach is not scored)."""
    return int(np.argmax(np.array([s != "approach" for s in ref.seg]))) - 1


# ------------------------------------------------------------------ shape metrics
def _dist_exact(name, pts, centre):
    """Exact distance from each pen point to the ideal outline: |r - R| for the circle, point-to-segment for the square
    (no sampling floor, unlike a nearest-sample distance to a dense polyline)."""
    c = np.asarray(centre, float)
    if name == "circle":
        return np.abs(np.linalg.norm(pts - c, axis=1) - RADIUS)
    h = SIDE / 2
    V = np.array([[-h, -h], [-h, h], [h, h], [h, -h], [-h, -h]]) + c
    d = np.full(len(pts), np.inf)
    for a, b in zip(V[:-1], V[1:]):
        ab = b - a
        u = np.clip(((pts - a) @ ab) / (ab @ ab), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(pts - (a + u[:, None] * ab), axis=1))
    return d


def _fit_circle(pts):
    """Algebraic (Kasa) least-squares circle: centre (2,), radius."""
    A = np.c_[2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))]
    b = (pts ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:2]
    return c, float(np.sqrt(x[2] + c @ c))


def shape_metrics(name, pts, centre=CENTRE):
    """Metrics of a traced shape. pts (n,2) mm: pen positions on the shape part only (time order).
    dev = distance to the nominal shape; circle: radius error, roundness; square: extents and corner deviation."""
    pts = np.asarray(pts, float)
    c = np.asarray(centre, float)
    dev = _dist_exact(name, pts, c)
    m = {"shape_rms_dev_mm": float(np.sqrt((dev ** 2).mean())), "shape_max_dev_mm": float(dev.max()),
         "closure_gap_mm": float(np.linalg.norm(pts[-1] - pts[0]))}
    if name == "circle":
        r = np.linalg.norm(pts - c, axis=1)
        cf, rf = _fit_circle(pts)
        rr = np.linalg.norm(pts - cf, axis=1)
        m.update({"mean_radius_error_mm": float(r.mean() - RADIUS), "fitted_radius_error_mm": float(rf - RADIUS),
                  "fitted_centre_offset_mm": float(np.linalg.norm(cf - c)),
                  "roundness_mm": float(rr.max() - rr.min()),                    # radial-error range about the fitted circle (cf. ISO 230-4 circular error G)
                  "radial_dev_max_mm": float(np.abs(r - RADIUS).max())})
    else:
        h = SIDE / 2
        m.update({"width_error_mm": float((pts[:, 0].max() - pts[:, 0].min()) - SIDE),
                  "height_error_mm": float((pts[:, 1].max() - pts[:, 1].min()) - SIDE)})
        V = np.array([[-h, -h], [-h, h], [h, h], [h, -h]]) + c
        near = np.zeros(len(pts), bool)
        for v in V:
            near |= np.linalg.norm(pts - v, axis=1) < 4.0
        m["corner_dev_max_mm"] = float(dev[near].max()) if near.any() else float("nan")
        m["side_dev_max_mm"] = float(dev[~near].max()) if (~near).any() else float("nan")
        # overshoot beyond the nominal outline: how far the traced extent exceeds the 20 mm box on any side
        box = np.array([c[0] - h, c[0] + h, c[1] - h, c[1] + h])
        m["overshoot_max_mm"] = float(max(0.0, box[0] - pts[:, 0].min(), pts[:, 0].max() - box[1],
                                          box[2] - pts[:, 1].min(), pts[:, 1].max() - box[3]))
    return m


if __name__ == "__main__":
    for nm in ("circle", "square"):
        fol, V = build_reference(nm)
        print(nm, json.dumps(V, indent=1, default=float))
