"""phase_b_robot.py -- Phase B, step 2: ROBOT in the permitted workspace (Quadrants I-II, Y >= m_y), full pen-down
trajectory, redundancy-resolved IK, time law, and point-by-point verification.

Inputs: robot_config.yaml (v4 limits, task, trajectory), results/trajectory/robot_word_task_units.csv (single-stroke
ROBOT, cap height 1), results/workspace_v4/grids.npz (best achievable sigma2 per 0.5 mm cell from Phase A).

Steps
  1 Placement. W_perm = {Y >= m_y, r_min <= r <= r_max} (Phase A: matches the M2 workspace in all but 4 of 430 922
    cells). The word is scaled to the cap height, kept upright for the reader, and translated. Every word point and every
    approach point must be at least boundary_margin_mm inside W_perm; among those placements the one with the largest
    MINIMUM best-achievable sigma2 over the word is chosen (grid search, 1 mm). The largest feasible cap height
    (same margin, best sigma2 >= 30 mm/rad everywhere) is reported.
  2 Path. approach: straight pen line from the home pen point to the R start (drawn: the arm has no pen lift);
    word: letters and baseline links; return: the same joint path in reverse (no new ink).
  3 IK. redundancy_ik.solve_path from the home configuration (both branches, full phi3 circle, DP).
  4 Time law. pen speed limited by the joint speed limit, stops at corners, pen acceleration limit (forward-backward).
  5 Verification of every waypoint and of 10 joint-space interpolation points between neighbouring waypoints.

Outputs (results/phase_b/): placement.json, verification.json, verification.md, robot_cartesian.csv,
robot_joints.csv, fig7_robot_trajectory.png
Run: python phase_b_robot.py      (about 1 min)
"""
import csv
import json
import time
from pathlib import Path

import numpy as np

import kinematics_q as K
from arm_model import Arm3R
from redundancy_ik import RIKSettings, solve_path

HERE = Path(__file__).parent
OUT = HERE / "results" / "phase_b"
BLUE_L, BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#84b9f3", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2 = "#191919", "#666666"


# ------------------------------------------------------------------ geometry of W_perm
class PermittedRegion:
    def __init__(self, m_y, r_min, r_max):
        self.m_y, self.r_min, self.r_max = m_y, r_min, r_max

    def margin(self, P):
        """Signed distance (mm) from P to the boundary of W_perm (positive inside)."""
        P = np.atleast_2d(P); r = np.hypot(P[:, 0], P[:, 1])
        return np.minimum.reduce([P[:, 1] - self.m_y, r - self.r_min, self.r_max - r])


def load_word():
    rows = list(csv.DictReader(open(HERE / "results" / "trajectory" / "robot_word_task_units.csv")))
    P = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    parts = [r["part"] for r in rows]
    return P, parts


def word_to_mm(Pt, H, x0, y0, reader):
    P = Pt * H
    if reader == "facing_robot":                     # rotate 180 deg about the word box centre
        W = Pt[:, 0].max() * H
        P = np.c_[W - P[:, 0], H - P[:, 1]]
    return P + np.array([x0, y0])


def line(a, b, ds):
    n = max(int(np.ceil(np.linalg.norm(b - a) / ds)), 1)
    return a + np.linspace(0, 1, n + 1)[:, None] * (b - a)


class BranchMap:
    """Single-elbow-branch reachability inside W_perm on a 1 mm grid: reach, best sigma2 over that branch's solutions,
    and the distance (mm) from each reachable cell to the edge of the branch region. q2 <= 0 is computed; q2 >= 0 is
    its mirror image X -> -X (the joint box is symmetric, and q -> -q maps the pen (X, Y) to (-X, Y))."""
    def __init__(self, xs, ys, reach, s2):
        from scipy.ndimage import distance_transform_edt
        self.xs, self.ys, self.reach, self.s2 = xs, ys, reach, s2
        self.c = xs[1] - xs[0]
        self.depth = distance_transform_edt(reach, sampling=self.c)

    def lookup(self, P):
        ix = np.clip(np.round((P[:, 0] - self.xs[0]) / self.c).astype(int), 0, len(self.xs) - 1)
        iy = np.clip(np.round((P[:, 1] - self.ys[0]) / self.c).astype(int), 0, len(self.ys) - 1)
        ok = self.reach[iy, ix]
        return np.where(ok, self.s2[iy, ix], 0.0), np.where(ok, self.depth[iy, ix], -1.0)


def branch_maps(arm, region, qmin, qmax, margin_deg, cell=1.0):
    f = OUT / f"branch_maps_margin{margin_deg:g}deg.npz"
    if f.exists():
        Z = np.load(f); xs, ys, reach, s2 = Z["xs"], Z["ys"], Z["reach"], Z["s2"]
    else:
        xs = np.arange(-region.r_max, region.r_max + 1e-9, cell); ys = np.arange(region.m_y, region.r_max + 1e-9, cell)
        GX, GY = np.meshgrid(xs, ys); P = np.c_[GX.ravel(), GY.ravel()]
        inside = region.margin(P) >= 0
        hi = qmax.copy(); hi[1] = 0.0                                        # elbow branch q2 <= 0
        r, b, _, _ = K.membership(P[inside], qmin, hi, np.deg2rad(np.arange(-180, 180, 0.5)), arm.L, chunk=1500)
        reach = np.zeros(len(P), bool); reach[inside] = r
        s2 = np.zeros(len(P)); s2[inside] = np.nan_to_num(b)
        reach, s2 = reach.reshape(GX.shape), s2.reshape(GX.shape)
        np.savez_compressed(f, xs=xs, ys=ys, reach=reach, s2=s2)
    neg = BranchMap(xs, ys, reach, s2)
    pos = BranchMap(xs, ys, reach[:, ::-1], s2[:, ::-1])                  # mirror (xs symmetric about 0)
    assert np.allclose(xs, -xs[::-1])
    return {-1: neg, +1: pos}


def place(Pt, H, reader, region, bmaps, home_pen, margin_req, step=1.0, top=8):
    """Grid search over the lower-left corner of the word box, for each elbow branch. A placement is admissible if every
    word point is at least margin_req inside W_perm AND inside that branch's region (so the word can be written without
    a branch change), and the straight approach from the home pen point stays margin_req inside W_perm.
    Returns up to `top` admissible placements, best first: (min best-sigma2 of the branch over the word, x0, y0, branch)."""
    sub = Pt[:: max(len(Pt) // 300, 1)]
    W = Pt[:, 0].max() * H
    cands = []
    for b, bm in bmaps.items():
        for x0 in np.arange(-region.r_max, region.r_max - W, step):
            for y0 in np.arange(region.m_y, region.r_max - H, step):
                P = word_to_mm(sub, H, x0, y0, reader)
                if region.margin(P).min() < margin_req:
                    continue
                s2, depth = bm.lookup(P)
                if depth.min() < margin_req:
                    continue
                P0 = word_to_mm(Pt[:1], H, x0, y0, reader)[0]
                if region.margin(line(home_pen, P0, 2.0)).min() < margin_req:
                    continue
                cands.append((float(s2.min()), float(x0), float(y0), b))
    cands.sort(key=lambda c: -c[0])
    picked = []
    for c in cands:                                   # keep distinct placements (at least 10 mm apart)
        if all(np.hypot(c[1] - p[1], c[2] - p[2]) >= 10 for p in picked):
            picked.append(c)
        if len(picked) == top:
            break
    return picked


# ------------------------------------------------------------------ time law
def time_law(P, q, v_pen, a_pen, corner_deg, w_max):
    seg = np.diff(P, axis=0); ds = np.linalg.norm(seg, axis=1)
    dq = np.abs(np.diff(q, axis=0)).max(1)
    v_seg = np.minimum(v_pen, np.where(dq > 0, w_max * ds / np.maximum(dq, 1e-15), v_pen))
    n = len(P)
    v = np.full(n, v_pen)
    v[1:] = np.minimum(v[1:], v_seg); v[:-1] = np.minimum(v[:-1], v_seg)
    u = seg / np.maximum(ds[:, None], 1e-15)
    turn = np.degrees(np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1)))
    corner = np.r_[False, turn > corner_deg, False]
    # bends: the direction turns by theta over about one sample, lateral acceleration ~ v^2 theta / ds <= a_pen
    th = np.r_[0.0, np.radians(turn), 0.0]; dsv = np.r_[ds[0], (ds[:-1] + ds[1:]) / 2, ds[-1]]
    v = np.minimum(v, np.where(th > 1e-9, np.sqrt(a_pen * dsv / np.maximum(th, 1e-9)), np.inf))
    v[corner] = 0.0; v[0] = v[-1] = 0.0
    for i in range(n - 1):
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2 * a_pen * ds[i]))
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_pen * ds[i]))
    vs = v[:-1] + v[1:]
    dt = np.where(vs > 0, 2 * ds / np.maximum(vs, 1e-15), 2 * np.sqrt(ds / a_pen))
    t = np.r_[0.0, np.cumsum(dt)]
    qd = np.diff(q, axis=0) / dt[:, None]                       # per segment
    qdd = np.diff(qd, axis=0) / ((dt[:-1] + dt[1:]) / 2)[:, None]  # per interior waypoint
    return t, v, qd, qdd, int(corner.sum())


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    arm = Arm3R(); cfg = arm.cfg
    L, qmin_phys, qmax_phys = arm.L, arm.q_min, arm.q_max
    tk, tr, wa = cfg["task"], cfg["trajectory"], cfg["workspace_analysis"]
    jm_req = np.deg2rad(tk["joint_limit_margin_deg"])
    qmin, qmax = qmin_phys + jm_req, qmax_phys - jm_req              # operating limits used for planning
    m_y, thr = wa["quadrant_clearance_my_mm"], wa["near_singular_sigma2_mm_per_rad"]
    S4 = json.loads((HERE / "results" / "workspace_v4" / "summary.json").read_text())
    region = PermittedRegion(m_y, S4["facts"]["r_min_mm"], S4["facts"]["r_max_mm"])
    OUT.mkdir(parents=True, exist_ok=True)
    home_pen = K.fk(arm.q_home, L)
    ts = time.time(); bmaps = branch_maps(arm, region, qmin, qmax, tk['joint_limit_margin_deg'])
    print(f"branch maps ready ({time.time() - ts:.0f} s): q2<=0 covers {bmaps[-1].reach.sum() / 100:.0f} cm^2, "
          f"q2>=0 covers {bmaps[1].reach.sum() / 100:.0f} cm^2 of W_perm")
    l1, l2, l3 = L
    r_switch = float(np.sqrt((l1 + l2) ** 2 + l3 ** 2))   # straight elbow (q2 = 0) needs |q3| <= 90 -> r >= this
    print(f"a branch change (q2 = 0) is only possible at r >= {r_switch:.1f} mm")

    # 1 placement: ranked admissible placements, each checked with the path DP (continuity is the real test)
    Pt, parts = load_word()
    H, reader, mreq, ds = tk["cap_height_mm"], tk["reader"], tk["boundary_margin_mm"], tk["path_spacing_mm"]
    cands = place(Pt, H, reader, region, bmaps, home_pen, mreq)
    print(f"{len(cands)} admissible placements (best first): " + "; ".join(f"({c[1]:.0f},{c[2]:.0f}) br {c[3]:+d} s2 {c[0]:.1f}" for c in cands))
    tried = []
    for s2best, x0, y0, b_word in cands:
        Pw = word_to_mm(Pt, H, x0, y0, reader)
        app = line(home_pen, Pw[0], ds)
        P = np.vstack([app, Pw[1:]])
        try:
            ts = time.time()
            q, phi3, br, info = solve_path(P, L, qmin, qmax, q_start=arm.q_home, st=RIKSettings())
            t_ik = time.time() - ts
            tried.append({"x0": x0, "y0": y0, "branch": b_word, "min_best_sigma2": s2best, "continuous_IK": True})
            break
        except RuntimeError as e:
            tried.append({"x0": x0, "y0": y0, "branch": b_word, "min_best_sigma2": s2best, "continuous_IK": False, "reason": str(e)})
            print("  rejected:", tried[-1])
    else:
        raise SystemExit("no admissible placement has a continuous IK solution")
    seg_name = ["approach"] * len(app) + parts[1:]
    print(f"placement H = {H} mm: lower-left ({x0:.0f}, {y0:.0f}) mm, word on branch {b_word:+d}, "
          f"min best sigma2 {s2best:.1f} mm/rad")
    print(f"path: {len(P)} points, approach {np.linalg.norm(Pw[0] - home_pen):.1f} mm, "
          f"total pen length {np.linalg.norm(np.diff(P, axis=0), axis=1).sum():.1f} mm")
    print(f"IK: {t_ik:.1f} s, {info}")

    # largest cap height: map criterion (single branch, margin, best sigma2 >= 30), then confirmed with the path DP
    lo_h, hi_h = H, 160.0
    for _ in range(10):
        mid = (lo_h + hi_h) / 2
        c = place(Pt, mid, reader, region, bmaps, home_pen, mreq, step=2.0, top=1)
        lo_h, hi_h = (mid, hi_h) if (c and c[0][0] >= 30.0) else (lo_h, mid)
    h_dp = None
    for h_try in lo_h * np.array([1.0, 0.95, 0.9, 0.85, 0.8]):
        c = place(Pt, h_try, reader, region, bmaps, home_pen, mreq, step=2.0, top=3)
        ok = False
        for s2c, xc, yc, bc in c:
            Pc = word_to_mm(Pt, h_try, xc, yc, reader)
            Pc = np.vstack([line(home_pen, Pc[0], 0.6), Pc[1:][::4]])
            try:
                solve_path(Pc, L, qmin, qmax, q_start=arm.q_home, st=RIKSettings(max_step_fine_deg=4.0))
                ok = True; break
            except RuntimeError:
                pass
        if ok:
            h_dp = float(h_try); break
    print(f"largest cap height: map estimate {lo_h:.1f} mm; confirmed by the path IK: {h_dp} mm")

    # 4 time law
    t, v, qd, qdd, n_corner = time_law(P, q, tr["pen_speed_mm_s"], tr["pen_accel_mm_s2"], tr["corner_angle_deg"],
                                       np.deg2rad(tr["joint_speed_limit_deg_s"]))

    # 5 verification (waypoints + joint-space interpolation between them)
    Pfk = K.fk(q, L)
    err = np.linalg.norm(Pfk - P, axis=1)
    s1, s2 = K.singular_values(K.jacobian(q, L))
    jm = np.rad2deg(np.minimum(q - qmin_phys, qmax_phys - q).min(1))          # margin to the physical limits
    bm = region.margin(P)
    a = np.linspace(0, 1, 11)[1:-1]
    Qi = (q[:-1, None, :] * (1 - a)[None, :, None] + q[1:, None, :] * a[None, :, None]).reshape(-1, 3)
    Pi = K.fk(Qi, L)
    chord = P[:-1, None, :] * (1 - a)[None, :, None] + P[1:, None, :] * a[None, :, None]
    dev = np.linalg.norm(Pi - chord.reshape(-1, 2), axis=1)
    within = K.within(q, qmin_phys, qmax_phys)
    within_op = K.within(q, qmin, qmax)
    V = {"total_waypoints": int(len(P)),
         "reachable": int(len(P)), "unreachable": 0,
         "joint_limit_violations": int((~within).sum()),
         "operating_limit_violations": int((~within_op).sum()), "operating_margin_deg": tk["joint_limit_margin_deg"],
         "quadrant_violations_Y_below_m_y": int((P[:, 1] < m_y).sum()),
         "points_in_quadrant_III_IV": int((Pfk[:, 1] <= 0).sum()),
         "exact_singular_points_sigma2_lt_1e-6": int((s2 < 1e-6).sum()),
         "near_singular_points_sigma2_lt_thr": int((s2 < thr).sum()), "near_singular_threshold_mm_per_rad": thr,
         "min_sigma2_mm_per_rad": float(s2.min()), "max_condition_number": float((s1 / s2).max()),
         "max_cartesian_error_mm": float(err.max()),
         "max_joint_speed_deg_s": np.rad2deg(np.abs(qd).max(0)).round(3).tolist(),
         "joint_speed_limit_deg_s": tr["joint_speed_limit_deg_s"],
         "max_joint_accel_deg_s2": np.rad2deg(np.abs(qdd).max(0)).round(2).tolist(),
         "max_joint_step_between_waypoints_deg": np.rad2deg(np.abs(np.diff(np.r_[arm.q_home[None], q], axis=0)).max(0)).round(4).tolist(),
         "min_Y_mm": float(Pfk[:, 1].min()), "min_X_axis_clearance_mm": float(Pfk[:, 1].min()),
         "min_boundary_margin_mm": float(bm.min()), "min_joint_limit_margin_deg": float(jm.min()),
         "interpolated_points_checked": int(len(Qi)),
         "interpolated_joint_limit_violations": int((~K.within(Qi, qmin_phys, qmax_phys)).sum()),
         "interpolated_quadrant_violations": int((Pi[:, 1] < m_y).sum()),
         "interpolated_min_boundary_margin_mm": float(region.margin(Pi).min()),
         "interpolated_max_deviation_from_straight_segment_mm": float(dev.max()),
         "branch_switches": info["branch_switches"], "elbow_branch_used": sorted(set(np.sign(br).astype(int).tolist())),
         "corners_with_stop": n_corner, "duration_s": float(t[-1]),
         "ik_seconds": round(t_ik, 1), "return_to_home": "retrace (same joint path reversed; same points, no new ink)"}
    for k_, v_ in V.items():
        print(f"  {k_}: {v_}")

    placement = {"cap_height_mm": H, "word_box_mm": {"x0": float(x0), "y0": float(y0), "width": float(3.79 * H), "height": H},
                 "reader": reader, "boundary_margin_required_mm": mreq,
                 "min_best_achievable_sigma2_over_word_mm_per_rad": float(s2best),
                 "word_start_R_mm": Pw[0].round(3).tolist(), "word_end_T_mm": Pw[-1].round(3).tolist(),
                 "home_pen_mm": home_pen.round(3).tolist(), "approach_length_mm": float(np.linalg.norm(Pw[0] - home_pen)),
                 "word_elbow_branch": int(b_word), "branch_change_possible_only_at_r_ge_mm": round(r_switch, 1),
                 "largest_cap_height_map_estimate_mm": round(lo_h, 1), "largest_cap_height_confirmed_by_path_ik_mm": None if h_dp is None else round(h_dp, 1),
                 "candidates_tried": tried,
                 "selection": ("max over admissible placements of the minimum best sigma2 (word branch) over the word; "
                               "admissible = margin inside W_perm and inside one elbow-branch region; accepted only if the "
                               "path IK finds a continuous solution from home")}
    (OUT / "placement.json").write_text(json.dumps(placement, indent=2), encoding="utf-8")
    (OUT / "verification.json").write_text(json.dumps({"verification": V, "ik_info": info}, indent=2, default=float), encoding="utf-8")
    write_table(V, placement)

    with open(OUT / "robot_cartesian.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["i", "t_s", "X_mm", "Y_mm", "segment", "pen_speed_mm_s", "boundary_margin_mm"])
        for i in range(len(P)):
            w.writerow([i, f"{t[i]:.4f}", f"{P[i,0]:.4f}", f"{P[i,1]:.4f}", seg_name[i], f"{v[i]:.4f}", f"{bm[i]:.3f}"])
    qdeg = np.rad2deg(q)
    qd_pt = np.rad2deg(np.vstack([np.zeros(3), (qd[:-1] + qd[1:]) / 2, np.zeros(3)]))
    with open(OUT / "robot_joints.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["i", "t_s", "q1_deg", "q2_deg", "q3_deg", "q1dot_deg_s", "q2dot_deg_s", "q3dot_deg_s",
                    "phi3_deg", "branch", "sigma1_mm_rad", "sigma2_mm_rad", "joint_limit_margin_deg", "pen_error_mm"])
        for i in range(len(P)):
            w.writerow([i, f"{t[i]:.4f}", *[f"{x:.6f}" for x in qdeg[i]], *[f"{x:.4f}" for x in qd_pt[i]],
                        f"{np.rad2deg(phi3[i]):.4f}", int(br[i]), f"{s1[i]:.3f}", f"{s2[i]:.3f}", f"{jm[i]:.3f}", f"{err[i]:.2e}"])
    figure(arm, region, P, Pw, seg_name, q, t, qd, s2, bm, thr, tr, placement, jm)
    print(f"done in {time.time() - t0:.0f} s")


def write_table(V, pl):
    rows = [("Total waypoints", V["total_waypoints"]), ("Reachable / unreachable", f"{V['reachable']} / {V['unreachable']}"),
            ("Joint-limit violations (physical / operating limits)", f"{V['joint_limit_violations']} / {V['operating_limit_violations']}"),
            ("Quadrant violations (Y < m_y) / points with Y <= 0", f"{V['quadrant_violations_Y_below_m_y']} / {V['points_in_quadrant_III_IV']}"),
            ("Exactly singular / near-singular points", f"{V['exact_singular_points_sigma2_lt_1e-6']} / {V['near_singular_points_sigma2_lt_thr']} (sigma2 < {V['near_singular_threshold_mm_per_rad']:g} mm/rad)"),
            ("Minimum sigma2", f"{V['min_sigma2_mm_per_rad']:.1f} mm/rad"), ("Maximum condition number", f"{V['max_condition_number']:.2f}"),
            ("Maximum Cartesian error (IK, before stepper quantisation)", f"{V['max_cartesian_error_mm']:.1e} mm"),
            ("Maximum joint speed q1, q2, q3", f"{V['max_joint_speed_deg_s']} deg/s (limit {V['joint_speed_limit_deg_s']:g})"),
            ("Maximum joint acceleration q1, q2, q3", f"{V['max_joint_accel_deg_s2']} deg/s^2"),
            ("Largest joint step between waypoints", f"{V['max_joint_step_between_waypoints_deg']} deg"),
            ("Minimum Y = minimum X-axis clearance", f"{V['min_Y_mm']:.2f} mm"),
            ("Minimum distance to the W_perm boundary", f"{V['min_boundary_margin_mm']:.2f} mm"),
            ("Minimum joint-limit margin (to the physical limits)", f"{V['min_joint_limit_margin_deg']:.2f} deg (planning margin {V['operating_margin_deg']:g} deg)"),
            ("Interpolated points checked (10 per segment)", V["interpolated_points_checked"]),
            ("  joint-limit / quadrant violations", f"{V['interpolated_joint_limit_violations']} / {V['interpolated_quadrant_violations']}"),
            ("  largest deviation from the straight pen segment", f"{V['interpolated_max_deviation_from_straight_segment_mm']:.2e} mm"),
            ("Elbow branch used / branch switches", f"{V['elbow_branch_used']} / {V['branch_switches']}"),
            ("Duration (time law)", f"{V['duration_s']:.1f} s, {V['corners_with_stop']} corner stops")]
    txt = (f"# Phase B: ROBOT trajectory verification (computed, not simulated or measured)\n\n"
           f"Cap height {pl['cap_height_mm']:g} mm, word box {pl['word_box_mm']['width']:.1f} x {pl['word_box_mm']['height']:g} mm, "
           f"lower-left corner ({pl['word_box_mm']['x0']:.0f}, {pl['word_box_mm']['y0']:.0f}) mm, approach "
           f"{pl['approach_length_mm']:.1f} mm from the home pen point; word written on elbow branch {pl['word_elbow_branch']:+d}. "
           f"Largest cap height confirmed by the path IK: {pl['largest_cap_height_confirmed_by_path_ik_mm']} mm.\n\n"
           "| Check | Result |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows) + "\n")
    (OUT / "verification.md").write_text(txt, encoding="utf-8")


def figure(arm, region, P, Pw, seg_name, q, t, qd, s2, bm, thr, tr, pl, jm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Wedge
    L = arm.L
    names = np.array(seg_name)
    cols = {"approach": INK2, "R": BLUE, "O1": ORANGE, "B": AQUA, "O2": MAGENTA, "T": VIOLET}
    link = np.array([s_.startswith("link") for s_ in seg_name])
    i_start = int(np.argmax(names != "approach"))
    snaps = [(0, ORANGE, "arm at home"), (i_start, BLUE, "arm at R start"), (len(P) // 2, AQUA, "arm mid-word"),
             (len(P) - 1, VIOLET, "arm at T end")]

    def draw_path(ax, lw):
        for nm, c in cols.items():
            idx = np.where(names == nm)[0]
            ax.plot(P[idx, 0], P[idx, 1], ".", ms=lw, color=c)
        ax.plot(P[link, 0], P[link, 1], ".", ms=lw, color=YELLOW)

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.45, 1], hspace=0.12, wspace=0.28)
    # (a) full view
    ax = fig.add_subplot(gs[0, :2])
    ax.add_patch(Wedge((0, 0), region.r_max, 0, 180, width=region.r_max - region.r_min, color="#dbe9fb", lw=0))
    ax.axhspan(-60, region.m_y, color="#ffffff", lw=0); ax.axhspan(-60, 0, color=RED, alpha=0.06, lw=0)
    ax.axhline(region.m_y, color=INK2, lw=0.8, ls="--"); ax.axhline(0, color=INK2, lw=0.7)
    draw_path(ax, 1.0)
    for i, c, _ in snaps:
        J = K.joint_points(q[i], L)
        ax.plot(J[:, 0], J[:, 1], "-o", color=c, lw=1.8, ms=4, mec="white", mew=0.8, alpha=0.9)
    ax.plot(0, 0, "s", color=INK, ms=7)
    ax.set_aspect("equal"); ax.set_xlim(-290, 290); ax.set_ylim(-40, 300); ax.grid(alpha=0.2)
    ax.set_xlabel("X (mm), right"); ax.set_ylabel("Y (mm), forward")
    ax.set_title(f"Fig. 7a  ROBOT (cap height {pl['cap_height_mm']:g} mm) in the permitted workspace", fontsize=10)
    h = [Line2D([], [], color=c, lw=3, label=("approach from home" if n == "approach" else n)) for n, c in cols.items()]
    h += [Line2D([], [], color=YELLOW, lw=3, label="baseline links")]
    h += [Line2D([], [], color=c, lw=1.8, marker="o", ms=4, mec="white", label=lab) for _, c, lab in snaps]
    ax.legend(handles=h, loc="upper left", fontsize=7.5, ncol=2, frameon=True)
    # (a') zoom on the word
    axz = fig.add_subplot(gs[0, 2:])
    box = pl["word_box_mm"]
    draw_path(axz, 1.6)
    J = K.joint_points(q[i_start], L); axz.plot(J[:, 0], J[:, 1], "-o", color=BLUE, lw=1.4, ms=4, mec="white", alpha=0.7)
    axz.set_xlim(box["x0"] - 12, box["x0"] + box["width"] + 12); axz.set_ylim(box["y0"] - 12, box["y0"] + box["height"] + 12)
    axz.set_aspect("equal"); axz.grid(alpha=0.2); axz.set_xlabel("X (mm)"); axz.set_ylabel("Y (mm)")
    axz.set_title(f"Fig. 7a'  Word box {box['width']:.1f} x {box['height']:g} mm at ({box['x0']:.0f}, {box['y0']:.0f}) mm "
                  f"(pen always down)", fontsize=10)
    # (b)-(e) one quantity per chart
    tm = (t[:-1] + t[1:]) / 2
    axb = fig.add_subplot(gs[1, 0])
    for j, c in enumerate((BLUE, ORANGE, AQUA)):
        axb.plot(t, np.rad2deg(q[:, j]), color=c, lw=1.4, label=f"q{j+1} [{arm.q_min_deg[j]:.0f}, {arm.q_max_deg[j]:.0f}]")
    axb.set_title("Fig. 7b  Joint angles (deg)", fontsize=10); axb.set_xlabel("time (s)"); axb.grid(alpha=0.2)
    axb.legend(fontsize=7.5, frameon=False, loc="best")
    axc = fig.add_subplot(gs[1, 1])
    for j, c in enumerate((BLUE, ORANGE, AQUA)):
        axc.plot(tm, np.rad2deg(qd[:, j]), color=c, lw=0.9, label=f"q{j+1}")
    lim = tr["joint_speed_limit_deg_s"]
    axc.axhline(lim, color=INK2, ls="--", lw=0.8); axc.axhline(-lim, color=INK2, ls="--", lw=0.8)
    axc.set_title(f"Fig. 7c  Joint speeds (deg/s), limit {lim:g}", fontsize=10); axc.set_xlabel("time (s)"); axc.grid(alpha=0.2)
    axc.legend(fontsize=7.5, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    axd = fig.add_subplot(gs[1, 2])
    axd.plot(t, s2, color=BLUE, lw=1.3)
    axd.axhline(thr, color=RED, ls="--", lw=0.8); axd.text(t[-1] * 0.02, thr + 2, f"near-singular below {thr:g}", fontsize=8, color=RED)
    axd.set_ylim(0, max(110, s2.max() * 1.05))
    axd.set_title("Fig. 7d  sigma2 of the chosen solution (mm/rad)", fontsize=10); axd.set_xlabel("time (s)"); axd.grid(alpha=0.2)
    axe = fig.add_subplot(gs[1, 3])
    axe.plot(t, bm, color=ORANGE, lw=1.3)
    axe.axhline(pl["boundary_margin_required_mm"], color=INK2, ls="--", lw=0.8)
    axe.set_ylim(bottom=0)
    axe.set_title("Fig. 7e  Pen distance to the W_perm boundary (mm)", fontsize=10); axe.set_xlabel("time (s)"); axe.grid(alpha=0.2)
    fig.savefig(OUT / "fig7_robot_trajectory.png", dpi=150, bbox_inches="tight")
    plt.close("all")


if __name__ == "__main__":
    main()
