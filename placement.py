"""LEGACY (version 1b: CAD clearance limits, polar policy). Superseded by workspace45.py under the master prompt
(every joint in [-45, 45] deg, equal-curl policy). Kept for reference; results moved to results/legacy_cad_limits_polar/.
Rerunning it now reads the +/-45 deg config and the polar policy.

placement.py -- Step 2 + 3b: certified placement of the word ROBOT on the new arm.

1. Search (differential evolution, as in task_placement.py of the published package) for the largest
   axis-aligned rectangle with ROBOT's aspect ratio in which every sampled point is admissible under the
   polar policy. The search only proposes candidates.
2. Shrink each candidate about its centre until the interval certificate (cert_core.py) accepts it:
     nominal : nominal link lengths, no joint offset
     robust  : all link lengths in the configured intervals AND every joint offset within +/- bound
3. Place ROBOT in the robust rectangle by a uniform similarity with a 10 % inset (shape exact by
   construction); margin m = delta * min(rectangle width, height).
4. Check the placed path with the float analytic IK: joint limits and FK residual.

Outputs (results/placement/ and results/trajectory/):
  placement.json                 rectangles, certificates, scale, margin, word size
  robot_word_placed_mm.csv       placed ROBOT path: i, x_mm, y_mm, s_mm, part, q1..q3 (rad, nominal IK)
  placement.png                  admissible region, certified rectangles, placed word, arm at the start pose

Dependencies: numpy, scipy, mpmath, pyyaml, matplotlib       Run: python placement.py   (about 1-3 min)
"""
import itertools
import json
import time
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

from arm_model import Arm3R
from cert_core import ArmSpec, Fr, certify, rect, replay, with_links
from robot_word import build_word

HERE = Path(__file__).parent
OUT_P = HERE / "results" / "placement"
OUT_T = HERE / "results" / "trajectory"


# ---------------------------------------------------------------- float IK (polar policy, elbow down)
def ik_polar(x, y, L):
    l1, l2, l3 = L
    th = np.arctan2(y, x)
    wx, wy = x - l3 * np.cos(th), y - l3 * np.sin(th)
    c2r = (wx**2 + wy**2 - l1**2 - l2**2) / (2 * l1 * l2)
    reach = np.abs(c2r) < 1
    q2 = -np.arccos(np.clip(c2r, -1, 1))
    q1 = np.arctan2(wy, wx) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
    q3 = (th - q1 - q2 + np.pi) % (2 * np.pi) - np.pi
    return np.stack([q1, q2, q3], axis=-1), reach


def feasible(x, y, L, lo, hi):
    q, reach = ik_polar(x, y, L)
    hi2 = np.minimum(hi[1], 0.0)
    return (reach & (q[..., 0] > lo[0]) & (q[..., 0] < hi[0]) & (q[..., 1] > lo[1]) & (q[..., 1] < hi2)
            & (q[..., 2] > lo[2]) & (q[..., 2] < hi[2]))


def feasible_robust(x, y, L_corners, lo, hi):
    ok = np.ones_like(x, dtype=bool)
    for L in L_corners:
        ok &= feasible(x, y, L, lo, hi)
    return ok


# ---------------------------------------------------------------- search + certify
def search(W, H, L_corners, lo, hi, reach_max, n=21, seed=42):
    g = np.linspace(-0.5, 0.5, n)
    gx, gy = (a.ravel() for a in np.meshgrid(g, g))

    def obj(v):
        cx, cy, z = v
        bad = (~feasible_robust(cx + z * W * gx, cy + z * H * gy, L_corners, lo, hi)).sum()
        return -z + 1000.0 * bad / gx.size

    b = reach_max
    res = differential_evolution(obj, [(-b, b), (-b, b), (1.0, 2 * b / W)], seed=seed, popsize=20,
                                 maxiter=300, tol=1e-12, polish=False)
    return res.x


def shrink_until_certified(c, W, H, spec, link_box=None, max_leaves=200000, dps=30):
    cx, cy, z = c
    shrink, t0 = 0.999, time.time()
    for it in range(400):
        hw, hh = shrink * z * W / 2, shrink * z * H / 2
        r = [float(round(v, 3)) for v in (cx - hw + 5e-4, cx + hw - 5e-4, cy - hh + 5e-4, cy + hh - 5e-4)]
        box = rect(*r) if link_box is None else with_links(rect(*r), link_box)
        ok, leaves, depth = certify(box, spec, dps=dps, max_depth=60, max_leaves=max_leaves)
        if ok:
            rp = replay(box, leaves, spec, dps=40)
            return {"rect_mm": r, "certified": True, "replay_dps40": rp, "leaves": len(leaves), "depth": depth,
                    "shrink_from_search": round(shrink, 4), "seconds": round(time.time() - t0, 1)}
        shrink *= 0.997
    return {"rect_mm": None, "certified": False}


def place(Pw, r, delta):
    x0, x1, y0, y1 = r
    xl, xu = x0 + delta * (x1 - x0), x1 - delta * (x1 - x0)
    yl, yu = y0 + delta * (y1 - y0), y1 - delta * (y1 - y0)
    s = min((xu - xl) / np.ptp(Pw[:, 0]), (yu - yl) / np.ptp(Pw[:, 1]))
    cx_t, cy_t = (Pw[:, 0].min() + Pw[:, 0].max()) / 2, (Pw[:, 1].min() + Pw[:, 1].max()) / 2
    return np.stack([s * (Pw[:, 0] - cx_t) + (xl + xu) / 2, s * (Pw[:, 1] - cy_t) + (yl + yu) / 2], axis=1), s


def main():
    arm = Arm3R()
    cfg = arm.cfg["certification"]
    L_nom = tuple(arm.L)
    link_box = [tuple(v) for v in cfg["link_intervals_mm"]]
    off = cfg["joint_offset_bound_deg"]
    delta = cfg["inset_delta"]

    spec_nom = ArmSpec.from_config(arm.cfg)
    spec_rob = ArmSpec.from_config(arm.cfg, offset_deg=off)
    lo_nom, hi_nom = arm.q_min.copy(), arm.q_max.copy()
    lo_rob, hi_rob = lo_nom + np.deg2rad(off), hi_nom - np.deg2rad(off)
    corners = [tuple(c) for c in itertools.product(*link_box)]

    P_task, s_task, parts = build_word()
    W, H = np.ptp(P_task[:, 0]), np.ptp(P_task[:, 1])
    reach = float(sum(L_nom))
    print(f"ROBOT task extents {W:.3f} x {H:.3f} (aspect {W/H:.3f}),  reach {reach:.1f} mm")

    out = {"word_extent_task_units": [W, H], "policy": "polar, elbow down", "inset_delta": delta,
           "nominal_links_mm": list(L_nom), "link_intervals_mm": link_box, "joint_offset_bound_deg": off,
           "joint_limits_deg": {"lo": np.rad2deg(lo_nom).tolist(), "hi": np.rad2deg(hi_nom).tolist()}}

    for tag, spec, Lc, lo, hi, lb in (("nominal", spec_nom, [L_nom], lo_nom, hi_nom, None),
                                      ("robust", spec_rob, corners + [L_nom], lo_rob, hi_rob, link_box)):
        c = search(W, H, Lc, lo, hi, reach)
        res = shrink_until_certified(c, W, H, spec, lb)
        r = res["rect_mm"]
        res["search_centre_mm"] = [round(float(c[0]), 3), round(float(c[1]), 3)]
        if r:
            wr, hr = r[1] - r[0], r[3] - r[2]
            res.update({"width_mm": round(wr, 3), "height_mm": round(hr, 3), "area_mm2": round(wr * hr, 1),
                        "margin_m_mm": round(delta * min(wr, hr), 3),
                        "scale_mm_per_task_unit": round((1 - 2 * delta) * min(wr / W, hr / H), 4)})
        out[tag] = res
        print(f"{tag:8s} rect {r}  certified={res['certified']} replay={res.get('replay_dps40')} "
              f"leaves={res.get('leaves')} depth={res.get('depth')}  ({res.get('seconds')} s)")

    # ---- place ROBOT in the robust rectangle (fall back to nominal if robust failed)
    tag = "robust" if out["robust"]["certified"] else "nominal"
    r = out[tag]["rect_mm"]
    Pmm, s = place(P_task, r, delta)
    q, reach_ok = ik_polar(Pmm[:, 0], Pmm[:, 1], L_nom)
    p_fk, _ = arm.fk(q)
    resid = np.linalg.norm(p_fk - Pmm, axis=1).max()
    inside = np.all(arm.within_limits(q, strict=True)) and reach_ok.all()
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Pmm, axis=0), axis=1))]
    out["placed_word"] = {
        "placed_in": tag, "scale_mm_per_task_unit": round(float(s), 4),
        "letter_height_mm": round(float(s * H), 3), "word_width_mm": round(float(s * W), 3),
        "path_length_mm": round(float(seg[-1]), 2), "n_points": int(len(Pmm)),
        "max_point_spacing_mm": round(float(np.diff(seg).max()), 4),
        "joint_range_deg": {f"q{k+1}": [round(float(np.rad2deg(q[:, k].min())), 3),
                                        round(float(np.rad2deg(q[:, k].max())), 3)] for k in range(3)},
        "all_points_within_joint_limits": bool(inside), "max_fk_residual_mm": float(resid),
        "start_mm": Pmm[0].round(4).tolist(), "end_mm": Pmm[-1].round(4).tolist()}
    print(json.dumps(out["placed_word"], indent=1))

    OUT_P.mkdir(parents=True, exist_ok=True); OUT_T.mkdir(parents=True, exist_ok=True)
    (OUT_P / "placement.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(OUT_T / "robot_word_placed_mm.csv", "w", encoding="utf-8") as f:
        f.write("i,x_mm,y_mm,s_mm,part,q1_rad,q2_rad,q3_rad\n")
        for i in range(len(Pmm)):
            f.write(f"{i},{Pmm[i,0]:.6f},{Pmm[i,1]:.6f},{seg[i]:.6f},{parts[i]},"
                    f"{q[i,0]:.9f},{q[i,1]:.9f},{q[i,2]:.9f}\n")
    plot(arm, out, Pmm, q, lo_nom, hi_nom)
    return out


def plot(arm, out, Pmm, q, lo, hi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    R = float(arm.L.sum())
    xs, ys = np.linspace(-R, R, 700), np.linspace(-R, R, 700)
    GX, GY = np.meshgrid(xs, ys)
    adm = feasible(GX, GY, tuple(arm.L), lo, hi)
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.contourf(GX, GY, adm.astype(float), levels=[0.5, 1.5], colors=["#dceaf7"])
    ax.contour(GX, GY, adm.astype(float), levels=[0.5], colors=["#6b9bd1"], linewidths=0.8)
    ax.add_patch(Circle((0, 0), 77.2, color="0.75", zorder=1))
    ax.text(0, 0, "base", ha="center", va="center", fontsize=8)
    for tag, style in (("nominal", dict(ls="--", ec="#888888")), ("robust", dict(ls="-", ec="#d62728"))):
        r = out[tag]["rect_mm"]
        if r:
            ax.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2], fill=False, lw=1.6, **style,
                                   label=f"{tag} certified ({r[1]-r[0]:.0f} x {r[3]-r[2]:.0f} mm)"))
    ax.plot(Pmm[:, 0], Pmm[:, 1], color="k", lw=1.2, label="ROBOT (placed, single stroke)")
    J = arm.joint_positions(q[0])
    ax.plot(J[:, 0], J[:, 1], "-o", color="#2ca02c", lw=2.5, ms=4, label="arm at start of R")
    ax.set_aspect("equal"); ax.set_xlim(-R - 10, R + 10); ax.set_ylim(-60, R + 15)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.set_title("Admissible set (polar policy, CAD joint limits) and certified placement of ROBOT", fontsize=10)
    ax.legend(loc="lower left", fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT_P / "placement.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"done in {time.time() - t:.0f} s")
