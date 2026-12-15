"""kinematics_q.py -- kinematics in the QUADRANT frame (master prompt v3), vectorised.

Frame: origin at the joint-1 axis, X right, Y forward (straight arm along +Y), seen from above.
Joint angles relative to the preceding link, clockwise positive; phi_i = q_1 + ... + q_i.

  FK        X = sum_i L_i sin(phi_i),  Y = sum_i L_i cos(phi_i)
  Jacobian  dX/dq_k =  sum_{i>=k} L_i cos(phi_i),   dY/dq_k = -sum_{i>=k} L_i sin(phi_i)        (2 x 3)
            Column k is the vector from joint k to the pen tip, rotated by -90 deg (same length).
  Singular values of J (2x3): sigma_{1,2}^2 = eigenvalues of J J^T (2x2), closed form.
  Manipulability w = sqrt(det(J J^T)) = sigma_1 sigma_2;  condition number kappa = sigma_1 / sigma_2.

  Rank(J) < 2  <=>  the three columns are parallel  <=>  joint 1, joint 2, joint 3 and the pen tip are collinear
               <=>  sin q3 = 0 and sin q2 = 0.  Inside [-45, 45]^3 this is exactly q2 = q3 = 0 (straight elbow and
               wrist), for any q1: the pen tip is then on the arc of radius L1+L2+L3 (proof in workspace_full.py).

  Redundancy: for a pen position p and a chosen absolute pen-link angle phi3, the wrist is w = p - L3 (sin phi3, cos phi3)
  and the 2-link problem has two branches (elbow sign s = +1 / -1). Every IK solution of the 3R arm for p is one
  (phi3, s) pair, so scanning phi3 over its full range and both branches covers ALL solutions.
Units: mm, rad.
"""
import numpy as np

L_PEN = np.array([120.0, 100.0, 57.5])


def fk(Q, L=L_PEN):
    Q = np.asarray(Q, float)
    phi = np.cumsum(Q, axis=-1)
    return np.stack([(L * np.sin(phi)).sum(-1), (L * np.cos(phi)).sum(-1)], axis=-1)


def joint_points(q, L=L_PEN):
    """Base, joint 2, joint 3, pen tip for one configuration, (4, 2)."""
    phi = np.cumsum(q)
    pts = [np.zeros(2)]
    for Li, f in zip(L, phi):
        pts.append(pts[-1] + Li * np.array([np.sin(f), np.cos(f)]))
    return np.array(pts)


def jacobian(Q, L=L_PEN):
    """(..., 2, 3) Jacobian of (X, Y) with respect to (q1, q2, q3)."""
    Q = np.asarray(Q, float)
    phi = np.cumsum(Q, axis=-1)
    c, s = L * np.cos(phi), L * np.sin(phi)
    JX = np.flip(np.cumsum(np.flip(c, -1), -1), -1)      # sum_{i>=k} L_i cos phi_i
    JY = -np.flip(np.cumsum(np.flip(s, -1), -1), -1)
    return np.stack([JX, JY], axis=-2)


def singular_values(J):
    """sigma1 >= sigma2 >= 0 of (..., 2, 3) Jacobians, closed form from J J^T."""
    a = (J[..., 0, :] ** 2).sum(-1)
    b = (J[..., 0, :] * J[..., 1, :]).sum(-1)
    c = (J[..., 1, :] ** 2).sum(-1)
    tr, det = a + c, np.maximum(a * c - b * b, 0.0)
    root = np.sqrt(np.maximum(tr * tr / 4 - det, 0.0))
    s1 = np.sqrt(tr / 2 + root)
    s2 = np.sqrt(np.maximum(tr / 2 - root, 0.0))
    return s1, s2


def ik_given_phi3(P, phi3, branch, L=L_PEN):
    """All-branch analytic IK. P (..., 2) pen positions, phi3 (...) absolute link-3 angle (clockwise from +Y),
    branch +1 / -1 = sign of q2. Returns q (..., 3) and a reachability mask (wrist inside the 2-link annulus)."""
    l1, l2, l3 = L
    X, Y = P[..., 0], P[..., 1]
    wX, wY = X - l3 * np.sin(phi3), Y - l3 * np.cos(phi3)
    c2 = (wX**2 + wY**2 - l1**2 - l2**2) / (2 * l1 * l2)
    ok = np.abs(c2) <= 1.0
    q2 = branch * np.arccos(np.clip(c2, -1.0, 1.0))
    # clockwise angles from +Y: the wrist bearing is atan2(X, Y)
    q1 = np.arctan2(wX, wY) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
    q3 = (phi3 - q1 - q2 + np.pi) % (2 * np.pi) - np.pi
    return np.stack([q1, q2, q3], axis=-1), ok


def within(Q, qmin, qmax):
    return np.all((Q >= qmin) & (Q <= qmax), axis=-1)


def membership(P, qmin, qmax, phi3_grid, L=L_PEN, chunk=4000, want_best=True):
    """Classify pen positions P (N, 2) as reachable inside the joint box by scanning phi3_grid and both branches.
    Returns reachable (N,), and (if want_best) the best achievable sigma2 and the best joint-limit margin (rad)
    over all feasible solutions found, plus the number of feasible (phi3, branch) samples."""
    N = len(P)
    reach = np.zeros(N, bool)
    best_s2 = np.full(N, np.nan)
    best_margin = np.full(N, np.nan)
    n_feas = np.zeros(N, int)
    for a in range(0, N, chunk):
        Pc = P[a:a + chunk][:, None, :]
        r_any = np.zeros(len(Pc), bool)
        s2b = np.full(len(Pc), -np.inf)
        mb = np.full(len(Pc), -np.inf)
        nf = np.zeros(len(Pc), int)
        for br in (+1.0, -1.0):
            Q, ok = ik_given_phi3(Pc, phi3_grid[None, :], br, L)
            feas = ok & within(Q, qmin, qmax)
            r_any |= feas.any(1)
            nf += feas.sum(1)
            if want_best:
                _, s2 = singular_values(jacobian(Q, L))
                s2 = np.where(feas, s2, -np.inf)
                s2b = np.maximum(s2b, s2.max(1))
                m = np.minimum(Q - qmin, qmax - Q).min(-1)
                mb = np.maximum(mb, np.where(feas, m, -np.inf).max(1))
        reach[a:a + chunk] = r_any
        n_feas[a:a + chunk] = nf
        if want_best:
            best_s2[a:a + chunk] = np.where(r_any, s2b, np.nan)
            best_margin[a:a + chunk] = np.where(r_any, mb, np.nan)
    return reach, best_s2, best_margin, n_feas
