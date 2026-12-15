"""redundancy_ik.py -- Phase B, step 1: redundancy-resolved IK along a whole pen path (quadrant frame).

The planar 3R pen arm is redundant for a 2-D pen position: for every pen point P there is a one-parameter family of
exact IK solutions, parameterised by the absolute link-3 angle phi3 and the elbow branch (sign of q2).
kinematics_q.ik_given_phi3 gives each of them in closed form, so the pen position is exact (about 1e-13 mm) for ANY
choice of (phi3, branch). Path-level IK is therefore the choice of one state (phi3_t, branch_t) per path point.

Selection (no fixed policy, no predefined branch, no orientation rule):
  minimise   sum_t |q_t - q_(t-1)|                         total joint motion (rad), and smoothness
           + lam * sum_t ds_t * c(sigma2_t, margin_t)       conditioning and joint-limit penalty per mm of path
  subject to q_t inside the joint box (hard), no jump: max_k |q_t,k - q_(t-1),k| <= max_step (hard), and the pen point
  inside W_perm (checked by the caller, a point property). A branch change is only possible continuously, through q2 = 0.
  c = ((s_ref - sigma2)/s_ref)^2 for sigma2 < s_ref,  + ((m_ref - margin)/m_ref)^2 for margin < m_ref, else 0.
Solved exactly on a state grid by dynamic programming (Viterbi):
  pass 1: phi3 on a 2 deg grid over the full circle, both branches (360 states per point);
  pass 2: phi3 within +-3 deg of the current state at 0.1 deg (61 states per point, pass-1 branch), re-centred
          and repeated until no optimum sits on the window edge (the cost never increases between rounds);
  pass 3: Gaussian smoothing of phi3 along the path (default 4 mm) to remove the 0.1 deg grid jitter, accepted only if
          every smoothed pose is inside the limits and obeys the jump limit (otherwise the smoothing is halved).
The first state can be fixed to a given configuration (the home pose).

Functions: candidates, viterbi, solve_path.  Dependencies: numpy, kinematics_q.
"""
from dataclasses import dataclass

import numpy as np

import kinematics_q as K


@dataclass
class RIKSettings:
    coarse_step_deg: float = 2.0
    fine_half_window_deg: float = 3.0
    fine_step_deg: float = 0.1
    sigma_ref_mm_per_rad: float = 30.0      # 3x the near-singular threshold (10 mm/rad)
    margin_ref_deg: float = 10.0
    lam_rad_per_mm: float = 0.02            # a fully penalised state costs 0.02 rad (1.1 deg) of joint motion per mm
    max_recentre: int = 40
    max_step_coarse_deg: float = 8.0        # hard jump limit between neighbouring points, pass 1 (2 deg phi3 grid)
    max_step_fine_deg: float = 2.0          # hard jump limit, pass 2 (0.1 deg phi3 grid)
    smooth_mm: float = 4.0                  # Gaussian smoothing of phi3 along the path (removes the 0.1 deg grid jitter)


def candidates(P, phi3, branch, L, qmin, qmax):
    """P (N,2); phi3, branch (N,S) -> Q (N,S,3), feasible (N,S), sigma2 (N,S), margin (N,S) [rad]."""
    Q, ok = K.ik_given_phi3(P[:, None, :], phi3, branch, L)
    feas = ok & K.within(Q, qmin, qmax)
    _, s2 = K.singular_values(K.jacobian(Q, L))
    marg = np.minimum(Q - qmin, qmax - Q).min(-1)
    return Q, feas, s2, marg


def state_cost(s2, marg, st: RIKSettings):
    a = np.clip((st.sigma_ref_mm_per_rad - s2) / st.sigma_ref_mm_per_rad, 0, None) ** 2
    m_ref = np.deg2rad(st.margin_ref_deg)
    b = np.clip((m_ref - marg) / m_ref, 0, None) ** 2
    return a + b


def viterbi(Q, feas, c_state, ds, lam, q_start=None, max_step=np.inf):
    """Exact minimiser of sum |q_t - q_(t-1)| + lam * ds_t * c_state over one state per point, with the HARD
    continuity constraint max_k |q_t,k - q_(t-1),k| <= max_step (rad) between neighbouring points (no jumps).
    Q (N,S,3), feas (N,S), c_state (N,S), ds (N,) mm (ds[0] = 0). Returns state index per point and the cost."""
    N, S, _ = Q.shape
    INF = np.inf
    node = np.where(feas, lam * ds[:, None] * c_state, INF)
    if q_start is not None:
        d0 = Q[0] - q_start
        acc = np.where(np.abs(d0).max(1) <= max_step, np.linalg.norm(d0, axis=1), INF) + node[0]
    else:
        acc = node[0].copy()
    back = np.zeros((N, S), np.int32)
    for t in range(1, N):
        dQ = Q[t][:, None, :] - Q[t - 1][None, :, :]                             # (S_t, S_{t-1}, 3)
        D = np.where(np.abs(dQ).max(2) <= max_step, np.linalg.norm(dQ, axis=2), INF)
        tot = D + acc[None, :]
        j = np.argmin(tot, axis=1)
        acc = tot[np.arange(S), j] + node[t]
        back[t] = j
        if not np.isfinite(acc).any():
            raise RuntimeError(f"no continuous IK solution reaches path point {t} (joint limits or the jump limit)")
    idx = np.zeros(N, np.int64); idx[-1] = int(np.argmin(acc))
    for t in range(N - 1, 0, -1):
        idx[t - 1] = back[t, idx[t]]
    return idx, float(acc[idx[-1]])


def solve_path(P, L, qmin, qmax, q_start=None, st: RIKSettings = RIKSettings()):
    """P (N,2) pen path in mm (quadrant frame). Returns q (N,3) rad, phi3 (N,), branch (N,), info dict."""
    P = np.asarray(P, float)
    N = len(P)
    ds = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1)]
    # pass 1: full circle, both branches
    g = np.deg2rad(np.arange(-180.0, 180.0, st.coarse_step_deg))
    phi1 = np.tile(np.r_[g, g], (N, 1)); br1 = np.tile(np.r_[np.ones_like(g), -np.ones_like(g)], (N, 1))
    Q, feas, s2, marg = candidates(P, phi1, br1, L, qmin, qmax)
    i1, c1 = viterbi(Q, feas, state_cost(s2, marg, st), ds, st.lam_rad_per_mm, q_start, np.deg2rad(st.max_step_coarse_deg))
    phi_c, br_c = phi1[np.arange(N), i1], br1[np.arange(N), i1]
    # pass 2: fine window around the current state (pass-1 branch), re-centred until the optimum is inside it
    off = np.deg2rad(np.arange(-st.fine_half_window_deg, st.fine_half_window_deg + 1e-9, st.fine_step_deg))
    r = np.arange(N)
    history = []
    for it in range(st.max_recentre):
        phi2 = phi_c[:, None] + off[None, :]; br2 = np.repeat(br_c[:, None], len(off), axis=1)
        Q2, feas2, s22, marg2 = candidates(P, phi2, br2, L, qmin, qmax)
        i2, c2 = viterbi(Q2, feas2, state_cost(s22, marg2, st), ds, st.lam_rad_per_mm, q_start, np.deg2rad(st.max_step_fine_deg))
        edge = int((((i2 == 0) | (i2 == len(off) - 1)) & feas2[r, np.clip(i2 + np.where(i2 == 0, -1, 1), 0, len(off) - 1)]).sum())
        history.append((round(c2, 6), edge))
        phi_c = phi2[r, i2]
        if edge == 0 or (len(history) > 1 and history[-2][0] - c2 < 1e-9):
            break
    q = Q2[r, i2]
    phi_sel, br_sel = phi2[r, i2], br2[r, i2]
    # pass 3: smooth phi3 (the redundancy parameter) along the path; the pen stays exact for any phi3, so only the joint
    # limits and the jump limit need re-checking. Halve the smoothing until the smoothed path is feasible.
    jitter = lambda qq: float(np.abs(np.diff(qq, 2, axis=0)).max())
    smooth_used, jit_before = 0.0, jitter(q)
    if st.smooth_mm > 0:
        from scipy.ndimage import gaussian_filter1d
        sig = st.smooth_mm / max(np.median(ds[1:]), 1e-9)
        ph0 = np.unwrap(phi_sel)

        def smooth(x, sg):
            if q_start is None:
                return gaussian_filter1d(x, sg, mode="nearest")
            # pin the start: smooth the deviation from the home phi3 with an odd (point) reflection, so the first pose
            # stays the home pose exactly and there is no step from q_start
            ph_home = ph0[0] + np.angle(np.exp(1j * (np.sum(q_start) - ph0[0])))
            e = x - ph_home; e[0] = 0.0
            pad = min(int(4 * sg) + 1, len(e) - 1)
            ext = np.r_[-e[1:pad + 1][::-1], e]
            return ph_home + gaussian_filter1d(ext, sg, mode="nearest")[pad:]
        for _ in range(6):
            ph = smooth(ph0, sig)
            Qs, ok = K.ik_given_phi3(P, ph, br_sel, L)
            prev = np.r_[q_start[None] if q_start is not None else Qs[:1], Qs[:-1]]
            good = (ok & K.within(Qs, qmin, qmax)).all() and np.abs(Qs - prev).max() <= np.deg2rad(st.max_step_fine_deg)
            if good:
                q, phi_sel, smooth_used = Qs, ph, sig * np.median(ds[1:])
                break
            sig /= 2
    info = {"cost_pass1": c1, "cost_pass2": c2, "states_pass1": int(Q.shape[1]), "states_pass2": int(Q2.shape[1]),
            "feasible_fraction_pass1": float(feas.mean()), "branch_switches": int((np.diff(br_sel) != 0).sum()),
            "pass2_iterations": len(history), "pass2_cost_history": [h[0] for h in history],
            "smoothing_mm_used": round(float(smooth_used), 3),
            "joint_motion_rad": float(np.linalg.norm(np.diff(np.r_[q_start[None], q] if q_start is not None else q, axis=0), axis=1).sum()),
            "max_second_difference_deg_before_after": [round(np.rad2deg(jit_before), 5), round(np.rad2deg(jitter(q)), 5)],
            "points_at_window_edge_final": history[-1][1]}
    return q, phi_sel, br_sel, info


if __name__ == "__main__":
    # self-test: a 60 mm circle in the middle of W_perm, started from the home pose
    from arm_model import Arm3R
    arm = Arm3R()
    t = np.linspace(0, 2 * np.pi, 600)
    P = np.c_[30 * np.cos(t), 160 + 30 * np.sin(t)]
    home_pen = K.fk(arm.q_home, arm.L)
    n_app = int(np.ceil(np.linalg.norm(P[0] - home_pen) / 0.2))
    approach = home_pen + np.linspace(0, 1, n_app + 1)[:, None] * (P[0] - home_pen)
    path = np.vstack([approach, P[1:]])
    import time
    t0 = time.time()
    q, phi3, br, info = solve_path(path, arm.L, arm.q_min, arm.q_max, q_start=arm.q_home)
    err = np.linalg.norm(K.fk(q, arm.L) - path, axis=1).max()
    _, s2 = K.singular_values(K.jacobian(q, arm.L))
    dq = np.abs(np.diff(np.r_[arm.q_home[None], q], axis=0)).max(0)
    steps = np.abs(np.diff(np.r_[arm.q_home[None], q], axis=0)).max(1)
    print("largest step at index", int(np.argmax(steps)), "of", len(steps))
    print(f"{len(path)} points in {time.time() - t0:.1f} s | max pen error {err:.2e} mm | inside limits: "
          f"{bool(K.within(q, arm.q_min, arm.q_max).all())} | min sigma2 {s2.min():.1f} mm/rad | "
          f"largest joint step {np.rad2deg(dq).round(3)} deg | {info}")
