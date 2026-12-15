"""online_lookahead.py -- NEW method 7: ONLINE LIMIT-AWARE CLOSED-FORM IK ("OLA").

Same task and frame as ik_six.py (quadrant frame, branch q2 < 0, planning limits = operating limits - 5 deg, start at home).
It is a class-A style method (pen position + phi3 -> exact closed form) whose phi3 is chosen ONLINE, without the offline
dynamic programme that produces the Phase B plan. It uses only a short preview of the path (the next H waypoints):

  at every waypoint k, given the previous phi3 (state) and a rate cap r per waypoint,
    1. feasibility mask F_j(phi) on a phi3 grid for the waypoints j = k..k+H: exact closed form, q inside the PLANNING limits,
       q2 < 0 (the elbow branch cannot switch because q2 = 0 is excluded);
    2. VIABILITY (backward): V_H = F_H,  V_j = F_j and dilate(V_{j+1}, r)   -> every phi3 in V_j has a rate-limited, feasible
       continuation over the whole preview;  this is what keeps the method from steering into a dead end;
    3. REACHABLE set (forward) from the previous phi3:  R_0 = band(phi_prev, r) and V_0,  R_j = dilate(R_{j-1}, r) and V_j;
    4. target c_j = the point of R_j with the largest joint-limit margin (margin saturated at m_ref, then the point closest
       to c_{j-1}, so c is piecewise smooth);
    5. phi3_k = exponentially weighted mean of c_0..c_H (time constant tau waypoints), clipped to R_0;
    6. exact closed-form IK for (P_k, phi3_k): the pen position is exact for ANY phi3.
  H = 0 is the greedy ablation (no preview).

Nothing is clipped afterwards: if no viable continuation exists the method returns the feasible point nearest to phi_prev
(or keeps phi_prev) and FLAGS the waypoint; the common evaluation (common.evaluate) then reports the violation as for every
other method.  Computational method only; nothing here is measured on the arm.
"""
from dataclasses import dataclass
from collections import deque

import numpy as np
from scipy.ndimage import maximum_filter1d

from .common import K, Ref
from .ik_six import Result


@dataclass
class OLAParams:
    horizon: int = 150               # preview length H [waypoints] (0.16 mm each)
    grid_deg: float = 0.1            # phi3 grid
    rate_deg: float = 0.4            # cap on |phi3_k - phi3_(k-1)| per waypoint (Phase B plan uses <= 0.1)
    tau: float = 40.0                # weighting time constant of the look-ahead mean [waypoints]
    margin_ref_deg: float = 10.0     # joint-limit margin (to the planning limits) beyond which more margin is not preferred
    margin_tol_deg: float = 0.5      # margin plateau tolerance
    smooth_T: float = 30.0           # time constant [waypoints] of the critically damped 2nd-order filter on phi3 (0 = off)


class _Grid:
    def __init__(self, p: OLAParams):
        self.g = np.deg2rad(np.arange(-180.0, 180.0, p.grid_deg))
        self.d = np.deg2rad(p.grid_deg)
        self.B = max(1, int(round(p.rate_deg / p.grid_deg)))


def _wp(P, ref: Ref, grid: _Grid):
    """Feasibility mask and joint-limit margin [rad, to the planning limits] over the phi3 grid for one pen position."""
    Q, ok = K.ik_given_phi3(P, grid.g, ref.branch, ref.L)
    feas = ok & K.within(Q, ref.qmin_plan, ref.qmax_plan) & (ref.branch * Q[:, 1] > 1e-6)
    marg = np.minimum(Q - ref.qmin_plan, ref.qmax_plan - Q).min(-1)
    return feas, marg


def _dil(b, B):
    return maximum_filter1d(b.astype(np.uint8), size=2 * B + 1, mode="constant", cval=0).astype(bool)


def solve_ola(ref: Ref, ctx=None, params: OLAParams = None, name="OLA"):
    p = params or OLAParams()
    grid = _Grid(p)
    N = len(ref.P)
    B, d = grid.B, grid.d
    m_ref, m_tol = np.deg2rad(p.margin_ref_deg), np.deg2rad(p.margin_tol_deg)
    cache = {}                                              # waypoint index -> (feas, margin); only the preview window is kept
    Q = np.zeros((N, 3)); flagged = np.zeros(N, bool); iters = np.zeros(N, int)
    phi_prev = float(np.sum(ref.q_home))                    # state: previous pen-link angle (start: home)
    vel = 0.0                                               # state: phi3 rate [rad/waypoint] of the smoothing filter
    n_clip = 0
    n_fallback = 0
    phis = np.zeros(N)
    dbg = []

    def get(j):
        if j not in cache:
            cache[j] = _wp(ref.P[j], ref, grid)
        return cache[j]

    for k in range(N):
        h = min(p.horizon, N - 1 - k)
        F = [get(k + j)[0] for j in range(h + 1)]
        M = [get(k + j)[1] for j in range(h + 1)]
        for old in [i for i in cache if i < k]:
            del cache[old]
        # backward viability
        V = [None] * (h + 1)
        V[h] = F[h]
        for j in range(h - 1, -1, -1):
            V[j] = F[j] & _dil(V[j + 1], B)
        i0 = int(np.clip(round((phi_prev - grid.g[0]) / d), 0, len(grid.g) - 1))
        band = np.zeros(len(grid.g), bool); band[max(0, i0 - B):i0 + B + 1] = True
        R = band & V[0]
        if not R.any():                                     # no viable continuation: nearest feasible point, flagged
            n_fallback += 1
            R = band & F[0]
            if not R.any():
                R = F[0]
            flagged[k] = True
            h_use = 0
        else:
            h_use = h
        # forward reach and margin-plateau targets
        c = np.zeros(h_use + 1)
        prev_c = phi_prev
        Rj = R
        for j in range(h_use + 1):
            if j > 0:
                Rj = _dil(Rj, B) & V[j]
            mj = M[j]
            top = min(mj[Rj].max(), m_ref)
            good = Rj & (mj >= top - m_tol)
            idx = np.flatnonzero(good)
            ic = idx[np.argmin(np.abs(grid.g[idx] - prev_c))]
            prev_c = grid.g[ic]
            c[j] = prev_c
            if j == 0:
                R0 = R
        w = np.exp(-np.arange(h_use + 1) / p.tau)
        phi = float(np.sum(w * c) / np.sum(w)); phi_star = phi
        if p.smooth_T > 0:                                  # causal critically damped filter: bounded phi3 acceleration
            om = 1.0 / p.smooth_T
            acc = om * om * (phi_star - phi_prev) - 2.0 * om * vel
            vel = vel + acc
            phi = phi_prev + vel
        idx0 = np.flatnonzero(R0)
        lo, hi = grid.g[idx0[0]], grid.g[idx0[-1]]
        # clip to the (single) interval of R0 that contains the target; R0 can in principle have several components
        if R0[min(max(int(round((phi - grid.g[0]) / d)), 0), len(R0) - 1)]:
            pass
        else:
            phi = float(grid.g[idx0[np.argmin(np.abs(grid.g[idx0] - phi))]])
        phi_c = float(np.clip(phi, lo, hi))
        if abs(phi_c - phi) > 1e-12:
            n_clip += 1
        phi = phi_c
        q, ok = K.ik_given_phi3(ref.P[k], phi, ref.branch, ref.L)
        if not (ok and K.within(q, ref.qmin_plan, ref.qmax_plan) and ref.branch * q[1] > 1e-6):
            phi = float(grid.g[idx0[np.argmin(np.abs(grid.g[idx0] - phi))]])      # snap to a grid point that is feasible
            q, ok = K.ik_given_phi3(ref.P[k], phi, ref.branch, ref.L)
        Q[k] = q; phis[k] = phi; iters[k] = h_use
        vel = phi - phi_prev
        dbg.append((phi_star, lo, hi, phi))
        phi_prev = phi
    return Result(name, Q, iters, flagged, {"params": p.__dict__, "fallbacks": n_fallback, "clips": n_clip, "phi3": phis, "dbg": dbg})
