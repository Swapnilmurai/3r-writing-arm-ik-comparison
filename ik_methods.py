"""ik_methods.py -- IK solvers compared in the paper, all solving the SAME pose task.

Task for every waypoint: pen position (x, y) and tool angle theta_d = atan2(y, x) (polar policy), elbow-down
branch (q2 < 0), joint limits from robot_config.yaml. Units: mm and rad.

  analytic_ik  closed form (reference); vectorised
  DLSSolver    damped least squares, adapted from the published JCDE solver (Zenodo 10.5281/zenodo.23126494,
               dextros_pipeline.py): update J^T (J J^T + lambda^2 I)^-1 e, step-norm clip 0.15 rad,
               joint-limit clip after every step, 250-update budget, best-state tracking.
               Changes: 3x3 pose Jacobian (orientation row weighted by w_theta, mm/rad); damping scaled from
               0.05 m at 1 m reach to this arm's reach; no obstacle repulsion (no obstacles in this task);
               asymmetric joint limits from the config; warm start from the previous waypoint.
  FABRIKSolver forward and backward reaching IK on the base-wrist 2-link chain; the wrist target follows from
               the pen pose (w = p - l3 [cos theta_d, sin theta_d]), so the pen angle is exact by construction.
               FABRIK has no native joint limits: the elbow-down branch is enforced by reflecting the elbow
               across the base-wrist line (exact, keeps both link lengths); q1 and q3 limits are only checked.
  (ANN and ANN+FABRIK are added in step 4b.)
"""
import time
from dataclasses import dataclass

import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def fk_pose(q, L):
    """q (N,3) -> pen (N,2) and tool angle (N,)."""
    q = np.atleast_2d(q)
    a = np.cumsum(q, axis=1)
    p = np.stack([(L * np.cos(a)).sum(1), (L * np.sin(a)).sum(1)], axis=1)
    return p, a[:, 2]


def pose_jacobian(q, L, w_theta):
    """3x3 Jacobian of (x, y, w_theta * theta) for one configuration q (3,)."""
    a = np.cumsum(q)
    s, c = L * np.sin(a), L * np.cos(a)
    Jx = -np.cumsum(s[::-1])[::-1]          # d x / d q_k = -sum_{i>=k} l_i sin(a_i)
    Jy = np.cumsum(c[::-1])[::-1]
    return np.vstack([Jx, Jy, np.full(3, w_theta)])


# ------------------------------------------------------------------ analytic
def analytic_ik(P, L):
    """Closed-form polar-policy elbow-down IK. P (N,2) -> q (N,3), reachable mask."""
    l1, l2, l3 = L
    th = np.arctan2(P[:, 1], P[:, 0])
    wx, wy = P[:, 0] - l3 * np.cos(th), P[:, 1] - l3 * np.sin(th)
    c2r = (wx**2 + wy**2 - l1**2 - l2**2) / (2 * l1 * l2)
    q2 = -np.arccos(np.clip(c2r, -1, 1))
    q1 = wrap(np.arctan2(wy, wx) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2)))
    q3 = wrap(th - q1 - q2)
    return np.stack([q1, q2, q3], axis=1), np.abs(c2r) <= 1


# ------------------------------------------------------------------ DLS
@dataclass
class DLSSettings:
    damping_mm: float = 14.07          # 0.05 m per 1 m reach (JCDE) x 281.4 mm reach
    w_theta_mm_per_rad: float = 100.0  # orientation weight (about one link length)
    step_limit_rad: float = 0.15       # JCDE
    max_updates: int = 250             # JCDE max_updates_per_start
    tol_pos_mm: float = 1e-2
    tol_theta_rad: float = 1e-4


class DLSSolver:
    name = "DLS"

    def __init__(self, L, lo, hi, settings=DLSSettings()):
        self.L, self.lo, self.hi, self.s = np.asarray(L, float), lo, hi, settings

    def solve_point(self, p, th_d, q0):
        s, q = self.s, q0.copy()
        lam2 = s.damping_mm**2
        best = (np.inf, q.copy())
        for it in range(s.max_updates + 1):
            pc, thc = fk_pose(q, self.L)
            e = np.array([p[0] - pc[0, 0], p[1] - pc[0, 1], s.w_theta_mm_per_rad * wrap(th_d - thc[0])])
            ep, et = np.hypot(e[0], e[1]), abs(e[2]) / s.w_theta_mm_per_rad
            score = ep + s.w_theta_mm_per_rad * et
            if score < best[0]:
                best = (score, q.copy())
            if ep < s.tol_pos_mm and et < s.tol_theta_rad:
                return q, it, True
            if it == s.max_updates:
                break
            J = pose_jacobian(q, self.L, s.w_theta_mm_per_rad)
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(3), e)
            n = np.linalg.norm(dq)
            if n > s.step_limit_rad:
                dq *= s.step_limit_rad / n
            q = np.clip(q + dq, self.lo, self.hi)
        return best[1], s.max_updates, False

    def solve_path(self, P, q_start, max_updates=None):
        if max_updates is not None:
            self.s = DLSSettings(**{**self.s.__dict__, "max_updates": max_updates})
        th = np.arctan2(P[:, 1], P[:, 0])
        Q, its, ok, q = np.zeros((len(P), 3)), np.zeros(len(P), int), np.zeros(len(P), bool), q_start.copy()
        for i in range(len(P)):
            q, its[i], ok[i] = self.solve_point(P[i], th[i], q)
            Q[i] = q
        return Q, its, ok


# ------------------------------------------------------------------ FABRIK
@dataclass
class FABRIKSettings:
    max_iterations: int = 250
    tol_pos_mm: float = 1e-2


class FABRIKSolver:
    name = "FABRIK"

    def __init__(self, L, lo, hi, settings=FABRIKSettings()):
        self.L, self.lo, self.hi, self.s = np.asarray(L, float), lo, hi, settings

    @staticmethod
    def _unit(v):
        return v / max(np.hypot(*v), 1e-300)

    def solve_point(self, p, th_d, q0):
        l1, l2, l3 = self.L
        t = np.array([p[0] - l3 * np.cos(th_d), p[1] - l3 * np.sin(th_d)])      # wrist target
        e1 = np.array([l1 * np.cos(q0[0]), l1 * np.sin(q0[0])])                 # elbow from start pose
        w = e1 + l2 * np.array([np.cos(q0[0] + q0[1]), np.sin(q0[0] + q0[1])])
        it, ok = 0, False
        if np.hypot(*t) >= l1 + l2:                                              # unreachable: stretch
            e1 = l1 * self._unit(t); w = e1 + l2 * self._unit(t)
        else:
            for it in range(self.s.max_iterations + 1):
                if np.hypot(*(w - t)) < self.s.tol_pos_mm:
                    ok = True
                    break
                if it == self.s.max_iterations:
                    break
                w = t.copy()                                   # backward pass
                e1 = w + l2 * self._unit(e1 - w)
                e1 = l1 * self._unit(e1)                       # forward pass (base fixed at origin)
                w = e1 + l2 * self._unit(w - e1)
        q1 = np.arctan2(e1[1], e1[0])
        q2 = wrap(np.arctan2(w[1] - e1[1], w[0] - e1[0]) - q1)
        if q2 > 0:                                             # elbow-down branch: reflect elbow across base-wrist line
            u = self._unit(w)
            e1 = 2 * (e1 @ u) * u - e1
            q1 = np.arctan2(e1[1], e1[0])
            q2 = wrap(np.arctan2(w[1] - e1[1], w[0] - e1[0]) - q1)
        q = np.array([wrap(q1), q2, wrap(th_d - q1 - q2)])
        return q, it, ok

    def solve_path(self, P, q_start, max_iterations=None):
        if max_iterations is not None:
            self.s = FABRIKSettings(**{**self.s.__dict__, "max_iterations": max_iterations})
        th = np.arctan2(P[:, 1], P[:, 0])
        Q, its, ok, q = np.zeros((len(P), 3)), np.zeros(len(P), int), np.zeros(len(P), bool), q_start.copy()
        for i in range(len(P)):
            q, its[i], ok[i] = self.solve_point(P[i], th[i], q)
            Q[i] = q
        return Q, its, ok


def time_call(fn, repeats=5):
    """Wall time of fn() over `repeats` runs (after one warm-up): (mean, sd) in seconds, last result."""
    out = fn()
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter(); out = fn(); t.append(time.perf_counter() - t0)
    return float(np.mean(t)), float(np.std(t, ddof=1)), out
