"""common.py -- shared loaders, metrics and output paths for Phase C / Phase D.

Everything here is COMPUTATIONAL (mathematical evaluation of joint trajectories with the nominal kinematic model).
Nothing is measured on the physical arm. Frames and signs follow robot_config.yaml (quadrant frame, clockwise positive).
"""
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import kinematics_q as K                      # noqa: E402
from arm_model import Arm3R                   # noqa: E402
from phase_b_robot import PermittedRegion     # noqa: E402

RESULTS = PROJECT / "results" / "phase_cd"


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Ref:
    """Verified Phase B ROBOT reference (read-only) plus everything the six methods need."""
    arm: Arm3R
    cfg: dict
    P: np.ndarray                 # (N,2) desired pen path, quadrant frame [mm]
    t: np.ndarray                 # (N,) time stamps [s]
    seg: list                     # segment names
    q_ref: np.ndarray             # (N,3) Phase B joint solution [rad]
    phi3_ref: np.ndarray          # (N,) Phase B absolute pen-link angle [rad]  (the redundancy parameter)
    q_home: np.ndarray
    L: np.ndarray
    qmin: np.ndarray              # operating limits [rad] (config joint_limits_deg)
    qmax: np.ndarray
    qmin_plan: np.ndarray         # operating limits shrunk by the planning margin
    qmax_plan: np.ndarray
    region: PermittedRegion
    m_y: float
    thr_near: float
    branch: int = -1


def load_ref(cfg_path=None, cartesian_csv=None, joints_csv=None) -> Ref:
    """Verified reference. cartesian_csv / joints_csv (absolute paths, same columns as the Phase B files) replace the ROBOT
    reference by another path, e.g. the circle and square of shapes.py; default behaviour (ROBOT) is unchanged."""
    arm = Arm3R() if cfg_path is None else Arm3R(cfg_path)
    cfg = arm.cfg
    pc = cfg["phase_cd"]["reference_trajectory"]
    cart = np.genfromtxt(cartesian_csv or (PROJECT / pc["cartesian_csv"]), delimiter=",", names=True, dtype=None, encoding="utf-8")
    jt = np.genfromtxt(joints_csv or (PROJECT / pc["joints_csv"]), delimiter=",", names=True)
    P = np.stack([cart["X_mm"], cart["Y_mm"]], axis=1).astype(float)
    t = np.asarray(cart["t_s"], float)
    assert np.allclose(t, jt["t_s"]), "Phase B Cartesian and joint CSV time stamps differ"
    q_ref = np.deg2rad(np.stack([jt["q1_deg"], jt["q2_deg"], jt["q3_deg"]], axis=1))
    phi3 = np.deg2rad(jt["phi3_deg"])
    S4 = json.loads((PROJECT / "results" / "workspace_v4" / "summary.json").read_text())
    wa, tk = cfg["workspace_analysis"], cfg["task"]
    region = PermittedRegion(wa["quadrant_clearance_my_mm"], S4["facts"]["r_min_mm"], S4["facts"]["r_max_mm"])
    jm = np.deg2rad(tk["joint_limit_margin_deg"])
    return Ref(arm=arm, cfg=cfg, P=P, t=t, seg=[str(s) for s in cart["segment"]], q_ref=q_ref, phi3_ref=phi3,
               q_home=arm.q_home.copy(), L=arm.L.copy(), qmin=arm.q_min.copy(), qmax=arm.q_max.copy(),
               qmin_plan=arm.q_min + jm, qmax_plan=arm.q_max - jm, region=region,
               m_y=float(wa["quadrant_clearance_my_mm"]), thr_near=float(wa["near_singular_sigma2_mm_per_rad"]))


def seg_kinematics(q, t):
    """Joint velocity per segment and acceleration per interior waypoint, exactly as the Phase B time law defines them
    (qd = dq/dt per segment, qdd = d(qd)/dt between neighbouring segments). q (N,3) rad, t (N,) s."""
    dt = np.diff(t)
    qd = np.diff(q, axis=0) / dt[:, None]
    qdd = np.diff(qd, axis=0) / ((dt[:-1] + dt[1:]) / 2)[:, None]
    return qd, qdd


def evaluate(Q, ref: Ref, method_cfg, iters=None, flagged=None):
    """Mathematical (computational) metrics of one joint trajectory Q (N,3) [rad] on the ROBOT path.
    flagged: optional bool array of waypoints the method itself declared failed (e.g. monitoring abort)."""
    ic = ref.cfg["ik_comparison"]
    tol, prac = ic["tol_pos_mm"], ic["practical_tolerance_mm"]
    sing_thr = ic["singular_sigma2_mm_per_rad"]
    N = len(ref.P)
    finite = np.all(np.isfinite(Q), axis=1)
    Qs = np.where(finite[:, None], Q, 0.0)
    Pfk = K.fk(Qs, ref.L)
    e = np.where(finite, np.linalg.norm(Pfk - ref.P, axis=1), np.inf)
    lim_ok = K.within(Qs, ref.qmin, ref.qmax) & finite
    plan_ok = K.within(Qs, ref.qmin_plan, ref.qmax_plan) & finite
    marg = ref.region.margin(Pfk)
    y_ok = Pfk[:, 1] >= ref.m_y
    ws_ok = marg >= 0.0
    s1, s2 = K.singular_values(K.jacobian(Qs, ref.L))
    cond = s1 / np.maximum(s2, 1e-12)
    br_ok = Qs[:, 1] < 0 if ref.branch < 0 else Qs[:, 1] > 0
    sgn = np.sign(Qs[:, 1])
    nz = sgn[sgn != 0]
    switches = int((np.diff(nz) != 0).sum())
    solved = (e < tol) & plan_ok & y_ok & br_ok & finite      # valid = inside the PLANNING limits (operating limits - 5 deg)
    if flagged is not None:
        solved &= ~flagged
    first_bad = int(np.argmax(~solved)) if (~solved).any() else N
    qd, qdd = seg_kinematics(Qs, ref.t)
    dq = np.abs(np.diff(Qs, axis=0))
    phi3 = np.cumsum(Qs, axis=1)[:, 2]
    jmargin = np.rad2deg(np.minimum(Qs - ref.qmin, ref.qmax - Qs).min(1))
    r = {
        "cartesian_rmse_mm": float(np.sqrt(np.mean(e[finite] ** 2))) if finite.any() else np.inf,
        "cartesian_p95_error_mm": float(np.percentile(e[finite], 95)) if finite.any() else np.inf,
        "cartesian_max_error_mm": float(e.max()), "cartesian_mean_error_mm": float(e[finite].mean()) if finite.any() else np.inf,
        "joint_limit_violations": int((~lim_ok).sum()),
        "planning_margin_violations": int((~plan_ok).sum()),
        "workspace_violations": int((~ws_ok).sum()),
        "y_below_my_violations": int((~y_ok).sum()),
        "wrong_elbow_branch_points": int((~br_ok).sum()),
        "singular_points": int((s2 < sing_thr).sum()),
        "near_singular_points": int((s2 < ref.thr_near).sum()),
        "min_sigma2_mm_per_rad": float(s2.min()),
        "max_condition_number": float(cond.max()),
        "max_joint_velocity_deg_s": np.rad2deg(np.abs(qd).max(0)).tolist(),
        "rms_joint_velocity_deg_s": np.rad2deg(np.sqrt((qd ** 2).mean(0))).tolist(),
        "max_joint_acceleration_deg_s2": np.rad2deg(np.abs(qdd).max(0)).tolist(),
        "max_consecutive_waypoint_change_deg": np.rad2deg(dq.max(0)).tolist(),
        "max_consecutive_waypoint_change_any_deg": float(np.rad2deg(dq.max())),
        "elbow_branch_switches": switches,
        "solved_pct": float(100 * solved.mean()),
        "within_practical_tolerance_pct": float(100 * (e < prac).mean()),
        "trajectory_completion_pct": float(100 * first_bad / N),
        "trajectory_completed": bool(first_bad == N),
        "min_joint_limit_margin_deg": float(jmargin.min()),
        "max_phi3_deviation_from_phaseB_deg": float(np.rad2deg(np.abs(wrap(phi3 - ref.phi3_ref)).max())),
        "max_joint_difference_from_phaseB_deg": float(np.rad2deg(np.abs(wrap(Qs - ref.q_ref)).max())),
        "min_Y_reconstructed_mm": float(Pfk[:, 1].min()),
        "min_boundary_margin_mm": float(marg.min()),
    }
    if iters is not None:
        r["iterations_mean"] = float(np.mean(iters)); r["iterations_max"] = int(np.max(iters))
    return r, e, dict(sigma2=s2, cond=cond, solved=solved, qd=qd, qdd=qdd, phi3=phi3, marg=marg)


def verify_reference(ref: Ref):
    """Recompute the Phase B numbers from the saved CSVs and compare them with the values reported in Phase B.
    Speeds and accelerations are compared with a 1 % relative tolerance: Phase B computed them from unrounded time
    stamps, the CSV stores t with 4 decimals (dt = 0.0158 s, so a 1e-4 s rounding is up to 0.6 % of dt)."""
    exp = ref.cfg["phase_cd"]["expected_phase_b"]
    Q = ref.q_ref
    Pfk = K.fk(Q, ref.L)
    err = np.linalg.norm(Pfk - ref.P, axis=1)
    s1, s2 = K.singular_values(K.jacobian(Q, ref.L))
    qd, qdd = seg_kinematics(Q, ref.t)
    dq = np.abs(np.diff(np.vstack([ref.q_home[None], Q]), axis=0))
    pj = json.loads((PROJECT / "results" / "phase_b" / "placement.json").read_text())
    vj = json.loads((PROJECT / "results" / "phase_b" / "verification.json").read_text())["verification"]
    marg = ref.region.margin(ref.P)
    rows = [
        ("waypoints", len(ref.P), exp["n_waypoints"], 0),
        ("lower-left x (mm)", pj["word_box_mm"]["x0"], exp["lower_left_mm"][0], 0.51),   # Phase B prints -115.5, summary rounds to -116
        ("lower-left y (mm)", pj["word_box_mm"]["y0"], exp["lower_left_mm"][1], 0.01),
        ("word width (mm)", pj["word_box_mm"]["width"], exp["word_box_mm"][0], 0.06),
        ("approach length (mm)", pj["approach_length_mm"], exp["approach_length_mm"], 0.06),
        ("elbow branch", pj["word_elbow_branch"], exp["branch"], 0),
        ("min sigma2 (mm/rad)", float(s2.min()), exp["min_sigma2_mm_rad"], 0.06),
        ("min Y (mm)", float(Pfk[:, 1].min()), exp["min_y_mm"], 0.006),
        ("min boundary margin (mm)", float(marg.min()), exp["min_boundary_margin_mm"], 0.006),
        ("max speed q1 (deg/s)", float(np.rad2deg(np.abs(qd[:, 0]).max())), exp["max_joint_speed_deg_s"][0], 0.01 * exp["max_joint_speed_deg_s"][0]),
        ("max speed q2 (deg/s)", float(np.rad2deg(np.abs(qd[:, 1]).max())), exp["max_joint_speed_deg_s"][1], 0.01 * exp["max_joint_speed_deg_s"][1]),
        ("max speed q3 (deg/s)", float(np.rad2deg(np.abs(qd[:, 2]).max())), exp["max_joint_speed_deg_s"][2], 0.01 * exp["max_joint_speed_deg_s"][2]),
        ("max accel q1 (deg/s^2)", float(np.rad2deg(np.abs(qdd[:, 0]).max())), exp["max_joint_acc_deg_s2"][0], 0.01 * exp["max_joint_acc_deg_s2"][0]),
        ("max accel q2 (deg/s^2)", float(np.rad2deg(np.abs(qdd[:, 1]).max())), exp["max_joint_acc_deg_s2"][1], 0.01 * exp["max_joint_acc_deg_s2"][1]),
        ("max accel q3 (deg/s^2)", float(np.rad2deg(np.abs(qdd[:, 2]).max())), exp["max_joint_acc_deg_s2"][2], 0.01 * exp["max_joint_acc_deg_s2"][2]),
        ("duration (s)", float(ref.t[-1]), exp["duration_s"], 0.06),
        ("interpolated points checked (Phase B)", vj["interpolated_points_checked"], exp["interpolated_points_checked"], 0),
        ("CSV pen error vs FK of CSV joints (mm, max)", float(err.max()), 0.0, 1e-3),
    ]
    out = []
    for name, got, want, tol in rows:
        out.append({"check": name, "recomputed": got, "reported": want, "abs_diff": abs(got - want), "tolerance": tol,
                    "ok": bool(abs(got - want) <= tol + 1e-12)})
    return out


def write_csv(path, header, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def jdump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)), encoding="utf-8")
