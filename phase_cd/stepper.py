"""stepper.py -- transparent step-command model (Phase D, layer 1): joint trajectory -> half-step commands.

Everything here is SIMULATED/COMPUTED from configurable parameters; no physical stepper behaviour is reproduced:
no missed steps, no friction/torque model, no resonance. Unmeasured values (backlash, step-rate and acceleration
limits) are configurable and labelled ASSUMED in robot_config.yaml.

Conventions (config: stepper.direction_sign = [1,1,1]):
  motor angle theta_j = direction_sign_j * (q_j - q_home_j);   step count n_j = round(theta_j / delta), delta = 2*pi/4096
  positive step count = positive motor command = CLOCKWISE = positive joint angle (user convention).
  Counts are CUMULATIVE FROM THE HOME POSE (home = 0); absolute steps from the straight pose = cumulative + home_steps_from_straight.
  Row k of the command table holds the steps executed during the interval (t_{k-1}, t_k] ; row 0 is the home pose (no steps).
  Within an interval the m-th of N steps of a motor occurs at t_{k-1} + (m - 0.5)/N * (t_k - t_{k-1}) ('centred' spacing),
  identical to the Arduino scheduler, so simulation and hardware execute the same step times.
"""
from dataclasses import dataclass

import numpy as np

from .common import K, Ref, seg_kinematics


@dataclass
class StepPlan:
    delta: float                  # rad per half-step
    q_cmd: np.ndarray             # (N,3) planned joint angles [rad] (input)
    n_cum: np.ndarray             # (N,3) cumulative half-steps from home
    n_inc: np.ndarray             # (N,3) signed incremental half-steps in (t_{k-1}, t_k]
    dir_sign: np.ndarray          # (3,) direction_sign
    q_quant: np.ndarray           # (N,3) joint angle represented by the step counts (waypoint times, no backlash)
    ev_t: np.ndarray              # (E,) step event times [s]
    ev_m: np.ndarray              # (E,) motor index 0..2
    ev_d: np.ndarray              # (E,) +1 / -1 (sign of the step in step-count space)
    ev_k: np.ndarray              # (E,) waypoint interval index k (event in (t_{k-1}, t_k])
    ev_n: np.ndarray              # (E,3) cumulative counts after the event
    ev_q: np.ndarray              # (E,3) joint angles after the event WITH backlash (q_out)
    ev_qideal: np.ndarray         # (E,3) joint angles after the event without backlash
    backlash_rad: np.ndarray


def make_plan(Q, ref: Ref, cfg: dict, backlash_deg=None) -> StepPlan:
    ss = cfg["stepper_sim"]
    delta = 2 * np.pi / ss["half_steps_per_rev"]
    ds = np.asarray(cfg["stepper"]["direction_sign"], float)
    N = len(Q)
    th = ds * (Q - ref.q_home)
    n_cum = np.rint(th / delta).astype(np.int64)
    n_cum[0] = 0                                              # the arm starts at home
    n_inc = np.zeros_like(n_cum); n_inc[1:] = np.diff(n_cum, axis=0)
    q_quant = ref.q_home + ds * n_cum * delta
    t = ref.t
    bl = np.deg2rad(np.asarray(ss["backlash_deg"] if backlash_deg is None else backlash_deg, float))
    ev = []
    for j in range(3):
        for k in np.nonzero(n_inc[:, j])[0]:
            Nn = abs(int(n_inc[k, j])); s = int(np.sign(n_inc[k, j]))
            m = np.arange(1, Nn + 1)
            te = t[k - 1] + (m - 0.5) / Nn * (t[k] - t[k - 1])
            ev.append(np.c_[te, np.full(Nn, j), np.full(Nn, s), np.full(Nn, k)])
    ev = np.vstack(ev) if ev else np.zeros((0, 4))
    order = np.lexsort((ev[:, 1], ev[:, 0]))
    ev = ev[order]
    E = len(ev)
    ev_n = np.zeros((E, 3), np.int64)
    cur = np.zeros(3, np.int64)
    y = ref.q_home.copy()                                     # backlash output state (starts centred on the motor)
    ev_q = np.zeros((E, 3)); ev_qi = np.zeros((E, 3))
    for i in range(E):
        j = int(ev[i, 1]); cur[j] += int(ev[i, 2])
        ev_n[i] = cur
        theta_m = ref.q_home[j] + ds[j] * cur[j] * delta     # motor-side joint angle
        y[j] = min(max(y[j], theta_m - bl[j] / 2), theta_m + bl[j] / 2)   # play (dead-zone) operator
        ev_q[i] = y
        ev_qi[i] = ref.q_home + ds * cur * delta
    return StepPlan(delta, Q.copy(), n_cum, n_inc, ds, q_quant, ev[:, 0], ev[:, 1].astype(int), ev[:, 2].astype(int),
                    ev[:, 3].astype(int), ev_n, ev_q, ev_qi, bl)


def joint_timeline(plan: StepPlan, ref: Ref, with_backlash=True):
    """Piecewise-constant joint angles after each event: times (E+1,), q (E+1,3), starting at home, t = 0."""
    q = plan.ev_q if with_backlash else plan.ev_qideal
    return np.r_[0.0, plan.ev_t], np.vstack([ref.q_home[None], q])


def q_at(plan: StepPlan, ref: Ref, tq, with_backlash=True):
    """Joint angles (len(tq),3) of the stepped, piecewise-constant joint motion at times tq."""
    tt, qq = joint_timeline(plan, ref, with_backlash)
    idx = np.searchsorted(tt, tq, side="right") - 1
    return qq[np.clip(idx, 0, len(tt) - 1)]


def feasibility(plan: StepPlan, ref: Ref, cfg: dict):
    """Motor step feasibility and joint-movement-limit checks of the command stream (simulation level)."""
    ss = cfg["stepper_sim"]
    t = ref.t
    dt = np.diff(t)
    fmax, amax = ss["max_step_rate_hz"], ss["max_step_accel_hz_s"]
    out = {}
    # (1) steps that fit into each interval at the maximum step rate (all motors independently)
    cap = np.floor(dt * fmax + 1e-9)
    over = np.abs(plan.n_inc[1:]) > cap[:, None]
    out["intervals_exceeding_max_step_rate"] = int(over.any(axis=1).sum())
    out["max_steps_in_one_interval"] = int(np.abs(plan.n_inc).max())
    # (2) minimum time between consecutive steps of the same motor
    mins = []
    for j in range(3):
        tj = plan.ev_t[plan.ev_m == j]
        mins.append(float(np.diff(tj).min()) if len(tj) > 1 else np.inf)
    out["min_step_interval_ms"] = [1e3 * m for m in mins]
    out["min_allowed_step_interval_ms"] = 1e3 / fmax
    out["step_interval_violations"] = int(sum((np.diff(plan.ev_t[plan.ev_m == j]) < 1.0 / fmax - 1e-12).sum() for j in range(3)))
    # (3) planned (continuous) step rate and step-rate acceleration from the joint trajectory
    qd, qdd = seg_kinematics(plan.q_cmd, t)
    rate = np.abs(qd) / plan.delta
    acc = np.abs(qdd) / plan.delta
    out["max_planned_step_rate_hz"] = rate.max(0).tolist()
    out["max_planned_step_accel_hz_s"] = acc.max(0).tolist()
    out["step_rate_limit_hz"], out["step_accel_limit_hz_s"] = fmax, amax
    out["planned_rate_violations"] = int((rate > fmax).any(axis=1).sum())
    out["planned_accel_violations"] = int((acc > amax).any(axis=1).sum())
    # (4) joint movement limits in step space (operating limits; absolute steps from the straight pose)
    home = np.asarray(ss["home_steps_from_straight"], np.int64)
    ab = plan.n_cum + home
    lo = np.ceil(ref.qmin / plan.delta - 1e-9); hi = np.floor(ref.qmax / plan.delta + 1e-9)
    sign = plan.dir_sign
    absq = (plan.q_quant - 0.0)                                  # joint angle from the straight pose
    out["step_count_limit_violations"] = int((~K.within(absq, ref.qmin, ref.qmax)).sum())          # operating limits
    out["step_count_planning_limit_violations"] = int((~K.within(absq, ref.qmin_plan, ref.qmax_plan)).sum())   # operating - 5 deg
    out["max_abs_steps_from_straight"] = np.abs(ab).max(0).tolist()
    out["direction_reversals"] = [int((np.diff(np.sign(plan.ev_d[plan.ev_m == j])) != 0).sum()) for j in range(3)]
    out["total_steps_per_motor"] = [int((plan.ev_m == j).sum()) for j in range(3)]
    out["steps_total"] = int(len(plan.ev_t))
    out["quantisation_error_max_deg"] = np.rad2deg(np.abs(plan.q_quant - plan.q_cmd).max(0)).tolist()
    return out


def event_checks(plan: StepPlan, ref: Ref, with_backlash=True):
    """Per-step-event reconstruction of the pen (FK of the stepped joint angles) and all geometric checks.
    The desired pen position at an event is the Phase B path interpolated linearly in time."""
    q = plan.ev_q if with_backlash else plan.ev_qideal
    Pf = K.fk(q, ref.L)
    Pd = np.stack([np.interp(plan.ev_t, ref.t, ref.P[:, 0]), np.interp(plan.ev_t, ref.t, ref.P[:, 1])], axis=1)
    err = np.linalg.norm(Pf - Pd, axis=1)
    s1, s2 = K.singular_values(K.jacobian(q, ref.L))
    marg = ref.region.margin(Pf)
    return {"events": int(len(q)), "max_pen_error_mm": float(err.max()), "rms_pen_error_mm": float(np.sqrt((err ** 2).mean())),
            "joint_limit_violations": int((~K.within(q, ref.qmin, ref.qmax)).sum()),
            "y_below_my_violations": int((Pf[:, 1] < ref.m_y).sum()), "workspace_violations": int((marg < 0).sum()),
            "min_Y_mm": float(Pf[:, 1].min()), "min_boundary_margin_mm": float(marg.min()),
            "min_sigma2_mm_per_rad": float(s2.min()), "near_singular_events": int((s2 < ref.thr_near).sum()),
            "singular_events": int((s2 < ref.cfg["ik_comparison"]["singular_sigma2_mm_per_rad"]).sum())}, err, Pf
