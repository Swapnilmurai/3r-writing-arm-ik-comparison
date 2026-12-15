"""exec_aware.py -- PILOT: execution-aware redundancy resolution for an open-loop stepper arm.   COMPUTATIONAL ONLY.

Idea. For a planar 3R arm and a pen position task the redundancy is one number per waypoint, phi3 = q1+q2+q3. For ANY phi3 the
closed form returns joint angles that put the pen exactly on the path, so the pen error stays at rounding level whatever
phi3 is. The offline planner (redundancy_ik.solve_path) picks phi3 by a dynamic programme over joint travel, conditioning
and joint-limit margin. Its cost has no term for what an open-loop stepper drive has to execute: step-rate acceleration, step
rate, direction reversals. This module adds those terms and re-solves phi3 as a smooth correction x(s) on top of the planner's
phi3, starting from the same home pose.

Nothing here is measured. The step-rate and step-acceleration limits are ASSUMED (robot_config.yaml, stepper_sim); the pilot
reports ratios against those assumed limits, never absolute speeds.

Time stamps are kept fixed: the Phase B time law depends on the joint path only through the joint-speed cap (30 deg/s), which
is far from active (peak about 9 deg/s); `check_time_law` verifies that the stamps are unchanged.
"""
import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

import phase_b_robot as PB
from . import stepper as ST
from .common import K, Ref, seg_kinematics

DELTA = 2 * np.pi / 4096
GRID = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0)


# ------------------------------------------------------------------ settings
@dataclass
class EASettings:
    acc_target_hz_s: float = 375.0      # peak step-rate acceleration the plan may not exceed (soft hinge)
    rate_target_hz: float = 0.0         # 0 -> do not exceed the baseline peak step rate
    margin_floor_deg: float = 0.0       # 0 -> baseline smallest margin to the operating limits minus margin_slack_deg
    margin_slack_deg: float = 0.5
    sigma_floor_frac: float = 0.9       # keep sigma2 >= this fraction of the baseline smallest sigma2
    max_dev_deg: float = 30.0           # bound on |x| (phi3 correction)
    w_acc: float = 1.0 / 25.0           # hinge weight per Hz/s
    w_rate: float = 1.0 / 5.0           # hinge weight per Hz
    w_margin: float = 3.0               # per degree
    w_sigma: float = 1.0 / 5.0          # per mm/rad
    w_acc_l2: float = 1.0 / 400.0       # weight on all accelerations (minimum-acceleration regulariser), per Hz/s
    w_travel: float = 0.04              # per half-step of joint increment (keeps total travel close to the planner's)
    w_rev: float = 0.0                  # direction-reversal proxy weight (0 = off)
    w_stay: float = 0.0                 # penalty on x itself, per degree
    max_nfev: int = 60


# ------------------------------------------------------------------ helpers
def planned_rate_acc(Q, t):
    qd, qdd = seg_kinematics(Q, t)
    return np.abs(qd) / DELTA, np.abs(qdd) / DELTA            # (N-1,3) per segment, (N-2,3) per interior waypoint


def margin_deg(Q, ref):
    return np.rad2deg(np.minimum(Q - ref.qmin, ref.qmax - Q).min(1))


def _q_of_x(x, P, ph0, ref):
    Q, ok = K.ik_given_phi3(P, ph0 + x, ref.branch, ref.L)
    return Q, ok


def reversal_signs(Q, win=40):
    """Per joint: target direction pattern = sign of the increment, with direction runs shorter than `win` waypoints merged
    into their neighbours (a short run is a wiggle, not geometry). Used only by the optional reversal proxy."""
    d = np.diff(Q, axis=0)
    out = np.zeros_like(d)
    for j in range(Q.shape[1]):
        s = np.sign(d[:, j]); s[s == 0] = 1
        runs = []
        a = 0
        for i in range(1, len(s) + 1):
            if i == len(s) or s[i] != s[a]:
                runs.append([a, i, s[a]]); a = i
        changed = True
        while changed and len(runs) > 1:
            changed = False
            lens = [r[1] - r[0] for r in runs]
            k = int(np.argmin(lens))
            if lens[k] >= win:
                break
            if k == 0:
                runs[1][0] = runs[0][0]; runs.pop(0)
            elif k == len(runs) - 1:
                runs[-2][1] = runs[-1][1]; runs.pop()
            else:
                runs[k - 1][1] = runs[k + 1][1]; runs.pop(k + 1); runs.pop(k)   # merge both neighbours across the wiggle
            changed = True
            merged = [runs[0]]
            for r in runs[1:]:
                if r[2] == merged[-1][2]:
                    merged[-1][1] = r[1]
                else:
                    merged.append(r)
            runs = merged
        for a, b, sg in runs:
            out[a:b, j] = sg
    return out


# ------------------------------------------------------------------ the optimiser
def optimise(ref: Ref, st: EASettings, x0=None, verbose=0):
    """Smooth phi3 correction x (x[0] = 0, so the arm still starts at the home pose). Returns Q, phi3, info."""
    P, t, N = ref.P, ref.t, len(ref.P)
    ph0 = np.unwrap(ref.phi3_ref)
    Q0, ok0 = _q_of_x(np.zeros(N), P, ph0, ref)
    assert ok0.all()
    r0, a0 = planned_rate_acc(Q0, t)
    m0 = margin_deg(Q0, ref)
    s20 = K.singular_values(K.jacobian(Q0, ref.L))[1]
    A_t = st.acc_target_hz_s
    R_t = st.rate_target_hz or float(r0.max())
    m_floor = st.margin_floor_deg or float(m0.min() - st.margin_slack_deg)
    s_floor = st.sigma_floor_frac * float(s20.min())
    sgn = reversal_signs(Q0) if st.w_rev > 0 else None
    dt = np.diff(t)
    inv = 1.0 / ((dt[:-1] + dt[1:]) / 2)

    def resid(xv):
        x = np.r_[0.0, xv]
        Q, ok = _q_of_x(x, P, ph0, ref)
        dQ = np.diff(Q, axis=0)
        qd = dQ / dt[:, None]
        acc = np.abs(np.diff(qd, axis=0) * inv[:, None]) / DELTA
        rate = np.abs(qd) / DELTA
        m = margin_deg(Q, ref)
        s2 = K.singular_values(K.jacobian(Q, ref.L))[1]
        parts = [st.w_acc * np.maximum(acc - A_t, 0.0).ravel(),
                 st.w_rate * np.maximum(rate - R_t, 0.0).ravel(),
                 st.w_margin * np.maximum(m_floor - m, 0.0),
                 st.w_sigma * np.maximum(s_floor - s2, 0.0),
                 st.w_acc_l2 * acc.ravel(),
                 st.w_travel * (np.abs(dQ) / DELTA).ravel(),
                 100.0 * (~ok).astype(float)]
        if st.w_rev > 0:
            parts.append(st.w_rev * np.maximum(-sgn * dQ / DELTA, 0.0).ravel())
        if st.w_stay > 0:
            parts.append(st.w_stay * np.rad2deg(xv))
        return np.concatenate(parts)

    xin = np.zeros(N - 1) if x0 is None else np.asarray(x0, float)[1:].copy()
    nres = len(resid(xin))
    # sparsity: every term at waypoint k depends on x_{k-1}, x_k, x_{k+1}; stay term on x_k only
    S = lil_matrix((nres, N - 1), dtype=int)
    off = 0
    n_acc = 3 * (N - 2)
    for blk, (n, kind) in enumerate([(n_acc, "acc"), (3 * (N - 1), "rate"), (N, "m"), (N, "s"), (n_acc, "acc"), (3 * (N - 1), "tr"), (N, "ok")]
                                    + ([(3 * (N - 1), "rev")] if st.w_rev > 0 else []) + ([(N - 1, "stay")] if st.w_stay > 0 else [])):
        rows = np.arange(n)
        if kind in ("acc",):
            wp = rows // 3 + 1                               # interior waypoint index 1..N-2
            cols = [wp - 2, wp - 1, wp]                      # x index = waypoint-1 (x_full[0] is fixed)
        elif kind in ("rate", "tr", "rev"):
            seg = rows // 3                                  # segment k between waypoints k and k+1
            cols = [seg - 1, seg]
        elif kind in ("m", "s", "ok"):
            cols = [rows - 1]
        else:
            cols = [rows]
        for c in cols:
            okc = (c >= 0) & (c < N - 1)
            S[off + rows[okc], c[okc]] = 1
        off += n
    assert off == nres, (off, nres)
    lim = np.deg2rad(st.max_dev_deg)
    sol = least_squares(resid, xin, jac_sparsity=S, bounds=(-lim, lim), method="trf", tr_solver="lsmr", x_scale=0.02,
                        max_nfev=st.max_nfev, verbose=verbose, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    x = np.r_[0.0, sol.x]
    Q, ok = _q_of_x(x, P, ph0, ref)
    assert ok.all(), "unreachable wrist position in the optimised plan"
    info = {"cost0": float(0.5 * (resid(xin) ** 2).sum()), "cost": float(sol.cost), "nfev": int(sol.nfev), "status": int(sol.status),
            "A_target": A_t, "R_target": R_t, "margin_floor_deg": m_floor, "sigma_floor": s_floor, "max_dev_deg": float(np.rad2deg(np.abs(x).max()))}
    return Q, ph0 + x, info


# ------------------------------------------------------------------ evaluation with the authoritative step model
def gates(Q, ref: Ref, cfg: dict, speed=1.0, k_lo=0, k_hi=None):
    """Assumed step gates at a speed multiple (times scaled by 1/speed). Whole path: exactly stepper.feasibility.
    k_lo/k_hi restrict the planned rate/acceleration checks to waypoints and the step-interval checks to intervals in [k_lo, k_hi]."""
    refs = dataclasses.replace(ref, t=ref.t / speed) if speed != 1.0 else ref
    plan = ST.make_plan(Q, refs, cfg)
    feas = ST.feasibility(plan, refs, cfg)
    ss = cfg["stepper_sim"]
    fmax, amax = ss["max_step_rate_hz"], ss["max_step_accel_hz_s"]
    N = len(Q)
    k_hi = N - 1 if k_hi is None else k_hi
    if k_lo == 0 and k_hi == N - 1:
        rate_ok = not (feas["planned_rate_violations"] or feas["intervals_exceeding_max_step_rate"] or feas["step_interval_violations"])
        acc_ok = not feas["planned_accel_violations"]
        return rate_ok, acc_ok, feas, plan
    t = refs.t
    rate, acc = planned_rate_acc(plan.q_cmd, t)
    seg_sel = np.zeros(N - 1, bool); seg_sel[k_lo:k_hi] = True            # segment k joins waypoints k and k+1
    wp_sel = np.zeros(N - 2, bool); wp_sel[max(k_lo - 1, 0):k_hi - 1] = True   # interior waypoint k -> index k-1
    dt = np.diff(t)
    cap = np.floor(dt * fmax + 1e-9)
    over = (np.abs(plan.n_inc[1:]) > cap[:, None]).any(1)
    bad_int = bool((over & seg_sel).any())
    bad_rate = bool(((rate > fmax).any(1) & seg_sel).any())
    sel_ev = (plan.ev_k >= k_lo + 1) & (plan.ev_k <= k_hi)
    bad_si = 0
    for j in range(3):
        m = (plan.ev_m == j) & sel_ev
        tj = plan.ev_t[m]
        bad_si += int((np.diff(tj) < 1.0 / fmax - 1e-12).sum())
    rate_ok = not (bad_rate or bad_int or bad_si)
    acc_ok = not bool(((acc > amax).any(1) & wp_sel).any())
    return rate_ok, acc_ok, feas, plan


def headroom(Q, ref, cfg, k_lo=0, k_hi=None, grid=GRID):
    """Largest tested speed multiple passing the assumed step-rate and step-acceleration gates (0 if none), and the
    first failing multiple of each gate (a non-monotone gate would show as a pass above its first failure)."""
    res = {}
    for s in grid:
        r_ok, a_ok, _, _ = gates(Q, ref, cfg, s, k_lo, k_hi)
        res[s] = (r_ok, a_ok)
    best = lambda idx: max([s for s in grid if res[s][idx]] or [0.0])
    first_fail = lambda idx: next((s for s in grid if not res[s][idx]), None)
    both = max([s for s in grid if all(res[s])] or [0.0])
    return {"rate": best(0), "accel": best(1), "both": both, "first_fail_rate": first_fail(0), "first_fail_accel": first_fail(1)}


def evaluate_plan(Q, ref, cfg, i0=None, backlash=(0.0, 0.25, 0.5, 1.0)):
    """Everything the pilot compares, from the authoritative step model."""
    N = len(Q)
    out = {}
    Pfk = K.fk(Q, ref.L)
    out["pen_error_max_mm"] = float(np.linalg.norm(Pfk - ref.P, axis=1).max())
    out["inside_planning_limits"] = bool(K.within(Q, ref.qmin_plan, ref.qmax_plan).all())
    out["min_margin_to_operating_limit_deg"] = float(margin_deg(Q, ref).min())
    out["min_sigma2_mm_per_rad"] = float(K.singular_values(K.jacobian(Q, ref.L))[1].min())
    out["max_phi3_dev_deg"] = float(np.rad2deg(np.abs(np.unwrap(np.cumsum(Q, 1)[:, 2]) - np.unwrap(ref.phi3_ref)).max()))
    out["joint_travel_deg"] = float(np.rad2deg(np.abs(np.diff(Q, axis=0)).sum()))
    rate, acc = planned_rate_acc(Q, ref.t)
    out["peak_rate_hz"] = float(rate.max()); out["peak_accel_hz_s"] = float(acc.max())
    if i0 is not None:
        out["peak_rate_shape_hz"] = float(rate[i0:].max()); out["peak_accel_shape_hz_s"] = float(acc[i0 - 1:].max())
        out["peak_accel_approach_hz_s"] = float(acc[:i0 - 1].max())
    plan = ST.make_plan(Q, ref, cfg)
    feas = ST.feasibility(plan, ref, cfg)
    out["reversals"] = feas["direction_reversals"]; out["reversals_total"] = int(sum(feas["direction_reversals"]))
    out["steps_total"] = int(feas["steps_total"])
    ev, err, _ = ST.event_checks(plan, ref)
    out["step_model_rms_mm"] = ev["rms_pen_error_mm"]; out["step_model_max_mm"] = ev["max_pen_error_mm"]
    bl = {}
    for b in backlash:
        pb = ST.make_plan(Q, ref, cfg, backlash_deg=[b] * 3)
        e2, er2, _ = ST.event_checks(pb, ref)
        bl[b] = (e2["rms_pen_error_mm"], e2["max_pen_error_mm"])
    out["backlash_step_model_rms_max_mm"] = bl
    out["headroom_whole"] = headroom(Q, ref, cfg)
    if i0 is not None:
        out["headroom_shape"] = headroom(Q, ref, cfg, k_lo=i0)
        out["headroom_approach"] = headroom(Q, ref, cfg, k_lo=0, k_hi=i0)
    return out


def check_time_law(Q, ref, cfg):
    """The baseline time stamps must be what the Phase B time law gives for the new joint path."""
    tr = cfg["trajectory"]
    t, *_ = PB.time_law(ref.P, Q, tr["pen_speed_mm_s"], tr["pen_accel_mm_s2"], tr["corner_angle_deg"], np.deg2rad(tr["joint_speed_limit_deg_s"]))
    return float(np.abs(t - ref.t).max())
