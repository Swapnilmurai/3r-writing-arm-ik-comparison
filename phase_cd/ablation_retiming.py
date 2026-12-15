"""ablation_retiming.py -- the obvious alternative to the execution-aware phi3: keep the planner's phi3 and retime.   COMPUTATIONAL.

A reviewer will say: "the start-up peak is a time-law artefact; slow the start down instead of touching phi3". This module gives
that alternative its best chance. For a joint path Q and a speed multiple s it builds the Phase B time law at s (10 s mm/s,
50 s^2 mm/s^2, same corner rule), then lowers the pen acceleration limit LOCALLY, segment by segment, until the step-rate
acceleration of the whole path is under the assumed limit. Only the places that violate are slowed, so the extra drawing time is
the smallest this local retiming gives. The comparison is the extra time each phi3 plan needs to pass the assumed gates.

Assumed (not measured): step-rate limit 341.33 Hz, step-acceleration limit 1500 Hz/s (robot_config.yaml, stepper_sim).
"""
import dataclasses

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

import phase_b_robot as PB
from . import exec_aware as EA
from .common import seg_kinematics

DELTA = EA.DELTA


def time_law_var(P, q, v_pen, a_pen, a_seg, corner_deg, w_max):
    """phase_b_robot.time_law with a per-segment acceleration limit a_seg (n-1,). With a_seg == a_pen it is the same law."""
    seg = np.diff(P, axis=0); ds = np.linalg.norm(seg, axis=1)
    dq = np.abs(np.diff(q, axis=0)).max(1)
    v_seg = np.minimum(v_pen, np.where(dq > 0, w_max * ds / np.maximum(dq, 1e-15), v_pen))
    n = len(P)
    v = np.full(n, v_pen)
    v[1:] = np.minimum(v[1:], v_seg); v[:-1] = np.minimum(v[:-1], v_seg)
    u = seg / np.maximum(ds[:, None], 1e-15)
    turn = np.degrees(np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1)))
    corner = np.r_[False, turn > corner_deg, False]
    th = np.r_[0.0, np.radians(turn), 0.0]; dsv = np.r_[ds[0], (ds[:-1] + ds[1:]) / 2, ds[-1]]
    v = np.minimum(v, np.where(th > 1e-9, np.sqrt(a_pen * dsv / np.maximum(th, 1e-9)), np.inf))
    v[corner] = 0.0; v[0] = v[-1] = 0.0
    for i in range(n - 1):
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2 * a_seg[i] * ds[i]))
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_seg[i] * ds[i]))
    vs = v[:-1] + v[1:]
    dt = np.where(vs > 0, 2 * ds / np.maximum(vs, 1e-15), 2 * np.sqrt(ds / a_seg))
    return np.r_[0.0, np.cumsum(dt)]


def law_at_speed(P, Q, tr, s, f=None):
    a = tr["pen_accel_mm_s2"] * s * s
    a_seg = np.full(len(P) - 1, a) if f is None else a * f
    return time_law_var(P, Q, tr["pen_speed_mm_s"] * s, a, a_seg, tr["corner_angle_deg"], np.deg2rad(tr["joint_speed_limit_deg_s"]))


def retime(P, Q, tr, s, cap_hz_s, iters=120, win=10, safety=0.985):
    """Smallest local slow-down (per-segment acceleration factor f <= 1) that keeps the planned step acceleration <= cap.
    Returns t (n,), f, number of iterations, converged flag."""
    n = len(P)
    f = np.ones(n - 1)
    target = safety * cap_hz_s
    for it in range(iters):
        t = law_at_speed(P, Q, tr, s, f)
        _, qdd = seg_kinematics(Q, t)
        acc = np.abs(qdd).max(1) / DELTA                         # interior waypoint k -> index k-1
        bad = np.nonzero(acc > cap_hz_s * 0.999)[0]
        if len(bad) == 0:
            return t, f, it, True
        for b in bad:
            k = b + 1                                            # waypoint index
            r = max(target / acc[b], 0.6)
            lo, hi = max(k - 1 - win, 0), min(k + win, n - 1)    # segments around waypoint k
            f[lo:hi] = np.minimum(f[lo:hi], r)
    t = law_at_speed(P, Q, tr, s, f)
    _, qdd = seg_kinematics(Q, t)
    return t, f, iters, bool(np.abs(qdd).max() / DELTA <= cap_hz_s)


def retime_scale(P, Q, tr, s, cap_hz_s, iters=300, win=12, safety=0.985):
    """Smooth local time scaling: dt_i -> lambda_i dt_i with lambda >= 1 varying slowly. A smooth stretch by lambda divides the local
    joint acceleration by about lambda^2 whatever its cause (pen acceleration, curvature, corner), so the same rule serves the
    start-up and the shape. lambda is raised only around waypoints that exceed the cap, spread over +-win segments (max filter,
    then a box filter, so lambda never drops under the requested value at the violator). Heuristic: an upper bound on the minimum
    extra time, applied identically to every plan compared."""
    n = len(P)
    dt0 = np.diff(law_at_speed(P, Q, tr, s))
    lam = np.ones(n - 1)
    target = safety * cap_hz_s
    for it in range(iters):
        t = np.r_[0.0, np.cumsum(dt0 * lam)]
        _, qdd = seg_kinematics(Q, t)
        acc = np.abs(qdd).max(1) / DELTA                        # interior waypoint k -> index k-1
        bad = np.nonzero(acc > cap_hz_s * 0.999)[0]
        if len(bad) == 0:
            return t, lam, it, True
        req = np.ones(n - 1)
        for b in bad:
            k = b + 1
            r = np.sqrt(acc[b] / target)
            req[k - 1] = max(req[k - 1], r); req[k] = max(req[k], r)
        req = uniform_filter1d(maximum_filter1d(req, size=2 * win + 1), size=win, mode="nearest")
        lam = lam * np.maximum(req, 1.0)
    t = np.r_[0.0, np.cumsum(dt0 * lam)]
    _, qdd = seg_kinematics(Q, t)
    return t, lam, iters, bool(np.abs(qdd).max() / DELTA <= cap_hz_s)


def evaluate_retimed(Q, ref, cfg, s, retime_it=True):
    """Gates and duration for plan Q at speed multiple s, optionally after local retiming."""
    tr = cfg["trajectory"]
    amax = cfg["stepper_sim"]["max_step_accel_hz_s"]
    t_ideal = ref.t / s                                          # plain uniform speed-up, as in every other headroom number
    r_ok0, a_ok0, _, _ = EA.gates(Q, ref, cfg, s)
    out = {"speed_factor": s, "duration_uniform_s": float(t_ideal[-1]), "rate_gate_ok_uniform": bool(r_ok0), "accel_gate_ok_uniform": bool(a_ok0)}
    if not retime_it:
        return out
    if a_ok0:
        t, f, nit, conv = t_ideal, np.ones(len(Q) - 1), 0, True
    else:
        t, f, nit, conv = retime_scale(ref.P, Q, tr, s, amax)
    refr = dataclasses.replace(ref, t=t)
    r_ok, a_ok, _, _ = EA.gates(Q, refr, cfg, 1.0)
    _, acc = EA.planned_rate_acc(Q, t)
    out.update({"duration_retimed_s": float(t[-1]), "extra_time_pct": float(100 * (t[-1] / t_ideal[-1] - 1)),
                "segments_slowed": int((f > 1.001).sum()), "retime_iterations": nit, "retime_converged": bool(conv),
                "rate_gate_ok_retimed": bool(r_ok), "accel_gate_ok_retimed": bool(a_ok), "both_ok_retimed": bool(r_ok and a_ok),
                "peak_accel_retimed_hz_s": float(acc.max())})
    return out


def main():
    """python -m phase_cd.ablation_retiming  -> results/phase_cd/exec_aware_pilot/ablation_retiming.csv"""
    import csv

    from . import shapes as SH
    from .common import K, RESULTS, load_ref, write_csv
    out = RESULTS / "exec_aware_pilot"
    rows = []
    for name in ("circle", "square", "ROBOT"):
        if name == "ROBOT":
            ref = load_ref(); Qb = K.ik_given_phi3(ref.P, ref.phi3_ref, ref.branch, ref.L)[0]
        else:
            ref = SH.load_shape_ref(name); Qb = np.load(SH.OUT / name / "solutions_all.npz")["Analytic"]
        pl = list(csv.DictReader(open(out / "plans" / f"{name}_exec_aware_joints.csv")))
        Qo = np.deg2rad(np.array([[float(r["q1_deg"]), float(r["q2_deg"]), float(r["q3_deg"])] for r in pl]))
        for plan, Q in (("planner phi3", Qb), ("execution-aware phi3", Qo)):
            for s in (1.5, 2.0, 2.5, 3.0):
                rows.append({"task": name, "plan": plan, **evaluate_retimed(Q, ref, ref.cfg, s)})
    cols = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(out / "ablation_retiming.csv", cols, [[r.get(c, "") for c in cols] for r in rows])
    return rows


if __name__ == "__main__":
    main()
