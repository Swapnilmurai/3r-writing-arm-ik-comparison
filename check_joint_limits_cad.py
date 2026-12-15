"""check_joint_limits_cad.py -- self-collision angles of the arm from the CAD meshes.

Uses horizontal slices of the part meshes and the CAD assembly heights (robot_config.yaml -> assembly):
  * motor 3 (hangs under link 2 at joint 3) vs the base ring/lid   -> limit on q2 (worst case over q1)
  * motor 3 vs the link-1 plate                                     -> limit on q2
  * pen (diameter from config) vs the link-2 plate                  -> limit on q3
Result: the joint angle at which the parts first touch. Joint limits in the config should stay below these.
This is a CAD estimate: confirm on the arm by jogging each joint slowly.

Dependencies: numpy, pyyaml, shapely      Run: python check_joint_limits_cad.py
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union

from arm_model import Arm3R

HERE = Path(__file__).parent
MOTOR_PARTS = ["motor_flange", "motor_gearbox", "motor_stator", "motor_connector_block"]


def load_obj(path):
    V, F = [], []
    for line in open(path, encoding="utf-8"):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return np.array(V), F


def outer_outline(V, F, z):
    """Largest closed outline of the mesh cut by the plane at height z (part frame, mm)."""
    segs = []
    for face in F:
        for k in range(1, len(face) - 1):
            tri = V[[face[0], face[k], face[k + 1]]]
            s = tri[:, 2] - z
            pts = [tri[a, :2] + s[a] / (s[a] - s[b]) * (tri[b, :2] - tri[a, :2])
                   for a, b in ((0, 1), (1, 2), (2, 0)) if (s[a] < 0) != (s[b] < 0)]
            if len(pts) == 2:
                segs.append(pts)
    S = np.array(segs)
    key = lambda p: (round(p[0], 4), round(p[1], 4))
    adj = defaultdict(list)
    for i, (a, b) in enumerate(S):
        adj[key(a)].append((i, 1)); adj[key(b)].append((i, 0))
    used, loops = np.zeros(len(S), bool), []
    for i in range(len(S)):
        if used[i]:
            continue
        used[i] = True; loop = [S[i, 0], S[i, 1]]; cur = key(S[i, 1])
        while True:
            nxt = [(j, e) for j, e in adj[cur] if not used[j]]
            if not nxt:
                break
            j, e = nxt[0]; used[j] = True; loop.append(S[j, e]); cur = key(S[j, e])
        if len(loop) >= 4:
            loops.append(Polygon(loop).buffer(0))
    return Polygon(max(loops, key=lambda p: p.area).exterior)


def footprint(name, z_lo, z_hi, n=6):
    V, F = load_obj(HERE / "meshes" / f"{name}.obj")
    zs = np.linspace(max(z_lo, V[:, 2].min() + 0.2), min(z_hi, V[:, 2].max() - 0.2), n)
    return unary_union([outer_outline(V, F, z) for z in zs])


def first_contact(clearance, lo, hi, iters=16):
    """Smallest |angle| in [lo, hi] (deg) at which clearance(angle) <= 0, by bisection."""
    if clearance(hi) > 0:
        return None
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if clearance(mid) > 0 else (lo, mid)
    return lo


def main():
    arm = Arm3R()
    a = arm.cfg["assembly"]
    l1, l2, _ = arm.L
    z_j3 = a["joint1_z_mm"] + 2 * a["link_step_z_mm"]          # world height of motor-3 flange face
    base_top = 36.0 + load_obj(HERE / "meshes" / "Base_Lid.obj")[0][:, 2].max()

    # motor-3 parts below base_top, each with the base outline over its own height band
    motor3 = []
    for name in MOTOR_PARTS:
        V, _ = load_obj(HERE / "meshes" / f"{name}.obj")
        z0, z1 = z_j3 + V[:, 2].min(), z_j3 + V[:, 2].max()
        fp = MultiPoint(V[:, :2]).convex_hull
        if z0 < base_top:
            parts = []
            if z0 < 36.0:
                parts.append(footprint("Base_Ring", z0, min(z1, 36.0)))
            if z1 > 36.0:
                parts.append(footprint("Base_Lid", max(z0 - 36.0, 0.0), z1 - 36.0, 3))
            motor3.append((fp, unary_union(parts)))
    motor3_all = MultiPoint(np.vstack([load_obj(HERE / "meshes" / f"{n}.obj")[0][:, :2] for n in MOTOR_PARTS])).convex_hull
    link1 = footprint("Link1", 0, 8, 3)
    link2 = footprint("Link2", 0, 8, 3)

    def motor3_in_link1(fp, q2):
        r = np.deg2rad(q2)
        return affinity.translate(affinity.rotate(fp, q2, origin=(0, 0)), l1 + l2 * np.cos(r), l2 * np.sin(r))

    def clear_base(q2):
        return min(affinity.rotate(motor3_in_link1(fp, s * q2), q1, origin=(0, 0)).distance(base)
                   for fp, base in motor3 for s in (1, -1) for q1 in range(0, 360, 3))

    def clear_link1(q2):
        return min(motor3_in_link1(motor3_all, s * q2).distance(link1) for s in (1, -1))

    pen_r = a["pen_diameter_mm"] / 2
    L3_pen = 60.0                                                # pen-bore centre in the Link3 mesh

    def clear_pen(q3):
        return min(Point(l2 + L3_pen * np.cos(np.deg2rad(s * q3)), L3_pen * np.sin(np.deg2rad(s * q3)))
                   .buffer(pen_r).distance(link2) for s in (1, -1))

    results = {
        "q2: motor 3 touches base": first_contact(clear_base, 90, 179),
        "q2: motor 3 touches link 1": first_contact(clear_link1, 90, 179),
        "q3: pen touches link 2": first_contact(clear_pen, 90, 179),
    }
    print("First contact angles from CAD (|angle|, deg):")
    for k, v in results.items():
        print(f"  {k:28s} {'none' if v is None else f'{v:6.1f}'}")
    lim = np.rad2deg(arm.q_max)
    print("Config limits (deg):", lim)
    q2_hit = min(v for k, v in results.items() if k.startswith("q2") and v)
    q3_hit = results["q3: pen touches link 2"]
    ok = lim[1] < q2_hit and (q3_hit is None or lim[2] < q3_hit)
    print("CONFIG LIMITS BELOW FIRST CONTACT:", "YES" if ok else "NO")
    for name, q, clr in (("q2", lim[1], clear_base), ("q3", lim[2], clear_pen)):
        print(f"  clearance at config limit {name} = {q:.0f} deg: {clr(q):.1f} mm")


if __name__ == "__main__":
    main()
