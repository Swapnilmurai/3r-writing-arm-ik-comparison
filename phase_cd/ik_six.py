"""ik_six.py -- the six IK methods of Phase C, all in the QUADRANT frame (X right, Y forward, clockwise-positive joint
angles, mm / rad), all solving the SAME waypoint list from the SAME home configuration, branch and joint limits.

TASK AND REDUNDANCY RESOLUTION (how each method picks one of the infinitely many solutions for a pen position)
  The pen position has 2 constraints and the arm has 3 joints, so every pen point has a one-parameter family of IK
  solutions (parameter: absolute pen-link angle phi3 = q1+q2+q3, plus the elbow branch). Methods differ in HOW they pick
  the member of the family; the elbow branch is the same for all (sign q2 = -1, start at home).

  class A  pose-based, need phi3 as an extra input.  The input is the Phase B planned phi3(s): an OFFLINE path-level
           optimum (dynamic programme: continuity, conditioning and joint-limit margin; planned once, read-only here).
           1 Analytic IK      exact closed form for (p, phi3), branch -1.
           5 ANN              learned map (X, Y, phi3) -> (q1, q2, q3).
           6 ANN + FABRIK     ANN gives the starting configuration, FABRIK removes the residual (see fabrik_refine).
  class B  position-only, no phi3 input; redundancy is resolved ONLINE by the method itself, by continuation from the
           previous waypoint (start: home).
           2 DLS, adaptive damping   damped minimum-norm joint step: lambda^2 = lambda_max^2 max(0, 1-(sigma2/eps)^2).
           3 Pseudoinverse           undamped minimum-norm joint step with monitoring (abort + flag if sigma2 < threshold).
           4 Null-space method       minimum-norm step + projection (I - J+J) of the gradient of H(q) = ln sigma2 -
                                     joint-limit barrier; the self-motion does not move the pen.
  So class A inherits the offline planner's choice of phi3, class B decides locally. This is stated in every table.

  No method ever clips a solution to the joint limits or to Y >= m_y: an invalid solution is returned as computed and
  FLAGGED by the evaluation (metrics.evaluate); a method's own monitoring (pinv) can additionally flag a point.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .common import K, Ref, wrap

METHODS = ["Analytic", "DLS_adaptive", "Pseudoinverse", "NullSpace", "ANN", "ANN_FABRIK"]
FORMULATION = {
    "Analytic": ("pose (p, phi3)", "phi3 from Phase B planner (offline DP); closed form, branch -1"),
    "DLS_adaptive": ("position (2x3 J)", "online: damped minimum-norm step from previous waypoint"),
    "Pseudoinverse": ("position (2x3 J)", "online: minimum-norm step from previous waypoint, sigma2 monitoring"),
    "NullSpace": ("position (2x3 J) + secondary task", "online: min-norm step + null-space gradient of ln sigma2 and joint-limit barrier"),
    "ANN": ("pose (p, phi3)", "phi3 from Phase B planner; learned map, no correction"),
    "ANN_FABRIK": ("pose (p, phi3)", "phi3 from Phase B planner; ANN start, FABRIK correction"),
}


@dataclass
class Result:
    name: str
    Q: np.ndarray
    iters: np.ndarray
    flagged: np.ndarray                 # waypoints the method itself flagged (monitoring abort, unreachable)
    info: dict = field(default_factory=dict)


# ------------------------------------------------------------------ 1 analytic
def solve_analytic(ref: Ref, ctx=None):
    N = len(ref.P)
    Q = np.zeros((N, 3)); flagged = np.zeros(N, bool)
    for k in range(N):
        q, ok = K.ik_given_phi3(ref.P[k], ref.phi3_ref[k], ref.branch, ref.L)
        Q[k] = q; flagged[k] = not ok
    return Result("Analytic", Q, np.zeros(N, int), flagged)


# ------------------------------------------------------------------ Jacobian family (position task, redundant)
def _newton_position(q, p_t, L, tol, max_it, step_lim, lam2_fn, abort_s2):
    """Iterate dq = J^T (J J^T + lambda^2 I)^-1 e until |e| < tol. lam2_fn(sigma2) -> lambda^2 (0 = pseudoinverse).
    Returns q, iterations, converged, aborted_by_monitor."""
    for it in range(max_it + 1):
        e = p_t - K.fk(q, L)
        if np.hypot(e[0], e[1]) < tol:
            return q, it, True, False
        if it == max_it:
            break
        J = K.jacobian(q, L)
        s2 = K.singular_values(J)[1]
        if abort_s2 is not None and s2 < abort_s2:
            return q, it, False, True
        A = J @ J.T
        lam2 = lam2_fn(s2)
        A[0, 0] += lam2; A[1, 1] += lam2
        dq = J.T @ np.linalg.solve(A, e)
        n = np.linalg.norm(dq)
        if n > step_lim:
            dq *= step_lim / n
        q = q + dq
    return q, max_it, False, False


def _continuation(ref: Ref, name, lam2_fn, abort_s2, ic, pre_step=None):
    """Path-following by continuation from the home configuration. pre_step(q, k) -> predicted q before the Newton polish."""
    N = len(ref.P)
    Q = np.zeros((N, 3)); iters = np.zeros(N, int); flagged = np.zeros(N, bool)
    q = ref.q_home.copy()
    tol, mx, sl = ic["tol_pos_mm"], ic["max_iterations"], ic["step_limit_rad"]
    for k in range(N):
        if pre_step is not None and k > 0:
            q = pre_step(q, k)
        q, iters[k], ok, ab = _newton_position(q, ref.P[k], ref.L, tol, mx, sl, lam2_fn, abort_s2)
        Q[k] = q; flagged[k] = ab
    return Result(name, Q, iters, flagged)


def solve_dls(ref: Ref, ctx=None):
    ic = ref.cfg["ik_comparison"]; d = ic["dls"]
    lmax2, eps = d["lambda_max_mm"] ** 2, d["eps_sigma2_mm_per_rad"]
    lam2 = lambda s2: lmax2 * max(0.0, 1.0 - (s2 / eps) ** 2)
    return _continuation(ref, "DLS_adaptive", lam2, None, ic)


def solve_pinv(ref: Ref, ctx=None):
    ic = ref.cfg["ik_comparison"]
    return _continuation(ref, "Pseudoinverse", lambda s2: 0.0, ic["pinv"]["abort_sigma2_mm_per_rad"], ic)


def grad_H(q, ref: Ref, nc, h=1e-5):
    """Gradient of H(q) = w_sigma ln sigma2(q) - w_limit * sum(max(0, d0 - d)^2)/2 over both planning limits of every joint."""
    d0 = np.deg2rad(nc["limit_margin_deg"])

    def H(x):
        s2 = K.singular_values(K.jacobian(x, ref.L))[1]
        dl, dh = x - ref.qmin_plan, ref.qmax_plan - x       # distance to the PLANNING limits (the domain every method must respect)
        pen = 0.5 * (np.maximum(0, d0 - dl) ** 2 + np.maximum(0, d0 - dh) ** 2).sum()
        return nc["w_sigma"] * np.log(max(s2, 1e-9)) - nc["w_limit"] * pen
    g = np.zeros(3)
    for j in range(3):
        e = np.zeros(3); e[j] = h
        g[j] = (H(q + e) - H(q - e)) / (2 * h)
    return g


def solve_nullspace(ref: Ref, ctx=None, gain_factor=1.0):
    ic = ref.cfg["ik_comparison"]; nc = ic["nullspace"]
    gain = nc["gain_rad_per_mm"] * gain_factor
    abort = ic["pinv"]["abort_sigma2_mm_per_rad"]
    P = ref.P

    def pre(q, k):
        J = K.jacobian(q, ref.L)
        Jp = J.T @ np.linalg.inv(J @ J.T)
        Nproj = np.eye(3) - Jp @ J
        dx = P[k] - K.fk(q, ref.L)
        ds = np.hypot(*(P[k] - P[k - 1]))
        z = gain * ds * grad_H(q, ref, nc)
        dq = Jp @ dx + Nproj @ z
        n = np.linalg.norm(dq)
        if n > ic["step_limit_rad"]:                         # same per-step norm clip as every Jacobian method
            dq *= ic["step_limit_rad"] / n
        return q + dq
    r = _continuation(ref, "NullSpace", lambda s2: 0.0, abort, ic, pre_step=pre)
    r.info["gain_factor"] = gain_factor
    return r


# ------------------------------------------------------------------ FABRIK (wrist-target form, quadrant frame)
def _unit(v):
    return v / max(np.hypot(v[0], v[1]), 1e-300)


def _bearing(v):
    return np.arctan2(v[0], v[1])          # clockwise angle from +Y


def fabrik_refine(p, phi3, q0, L, branch, tol, max_it):
    """FABRIK on the base-wrist two-link chain; the wrist target t = p - l3 u(phi3) makes the pen-link angle exact:
    q3 = phi3 - q1 - q2. Starts from the configuration q0 (the ANN output). Convergence: |w - t| < tol (mm) or max_it
    forward/backward sweeps. Branch -1 is enforced by reflecting the elbow across the base-wrist line (exact; keeps both
    link lengths). Joint limits are NOT enforced here (FABRIK has none): the evaluation checks them.
    Returns q (3,), sweeps used, converged, reachable."""
    l1, l2, l3 = L
    t = p - l3 * np.array([np.sin(phi3), np.cos(phi3)])
    e1 = l1 * np.array([np.sin(q0[0]), np.cos(q0[0])])
    w = e1 + l2 * np.array([np.sin(q0[0] + q0[1]), np.cos(q0[0] + q0[1])])
    it, ok, reach = 0, False, True
    if np.hypot(*t) >= l1 + l2:                              # unreachable: stretch toward the target and flag
        e1 = l1 * _unit(t); w = e1 + l2 * _unit(t); reach = False
    else:
        for it in range(max_it + 1):
            if np.hypot(*(w - t)) < tol:
                ok = True
                break
            if it == max_it:
                break
            w = t.copy()                                     # backward reach: wrist onto the target
            e1 = w + l2 * _unit(e1 - w)
            e1 = l1 * _unit(e1)                              # forward reach: base fixed at the origin
            w = e1 + l2 * _unit(w - e1)
    q1 = _bearing(e1); q2 = wrap(_bearing(w - e1) - q1)
    if branch * q2 < 0:                                      # wrong elbow side: reflect the elbow across the base-wrist line
        u = _unit(w); e1 = 2 * (e1 @ u) * u - e1
        q1 = _bearing(e1); q2 = wrap(_bearing(w - e1) - q1)
    return np.array([wrap(q1), q2, wrap(phi3 - q1 - q2)]), it, ok, reach


def solve_ann(ref: Ref, ctx):
    model = ctx["ann"]
    N = len(ref.P)
    Q = np.zeros((N, 3))
    for k in range(N):
        Q[k] = model.predict_q(ref.P[k:k + 1], ref.phi3_ref[k:k + 1])[0]
    return Result("ANN", Q, np.zeros(N, int), np.zeros(N, bool), {"model": model.path.name})


def solve_ann_fabrik(ref: Ref, ctx):
    model = ctx["ann"]; ic = ref.cfg["ik_comparison"]
    N = len(ref.P)
    Q = np.zeros((N, 3)); iters = np.zeros(N, int); flagged = np.zeros(N, bool)
    for k in range(N):
        q0 = model.predict_q(ref.P[k:k + 1], ref.phi3_ref[k:k + 1])[0]
        Q[k], iters[k], ok, reach = fabrik_refine(ref.P[k], ref.phi3_ref[k], q0, ref.L, ref.branch,
                                                  ic["tol_pos_mm"], ic["fabrik"]["max_iterations"])
        flagged[k] = not reach
    return Result("ANN_FABRIK", Q, iters, flagged, {"model": model.path.name})


SOLVERS = {"Analytic": solve_analytic, "DLS_adaptive": solve_dls, "Pseudoinverse": solve_pinv, "NullSpace": solve_nullspace,
           "ANN": solve_ann, "ANN_FABRIK": solve_ann_fabrik}


def timed(fn, ref, ctx, repeats):
    """Wall time of fn(ref, ctx) over `repeats` runs after one warm-up. Returns mean, sd [s], last Result."""
    res = fn(ref, ctx)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); res = fn(ref, ctx); ts.append(time.perf_counter() - t0)
    return float(np.mean(ts)), float(np.std(ts, ddof=1)) if len(ts) > 1 else 0.0, res
