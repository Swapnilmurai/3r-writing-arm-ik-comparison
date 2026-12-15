"""cert_core.py -- whole-region interval certificate for the polar policy, configurable arm.

Adapted from interval_cert.py of the published package (Zenodo 10.5281/zenodo.24333358).
Changes from the original:
  * link lengths, joint limits and the elbow branch come from an ArmSpec (no hard-coded 18/12/7 cm);
  * joint limits are general intervals (q1_lo, q1_hi), (q2_lo, 0), (q3_lo, q3_hi), converted to radians
    with outward rounding;
  * optional joint zero-offset bound: limits are tightened by +/- offset, so the ACTUAL joint angle
    (commanded + offset) stays inside the mechanical limits for every offset in the bound;
  * policies: polar (theta_d = atan2(y, x), the published one) and equal_curl (q3 = q2, negative curl), the one
    needed under the +/-45 deg operating limits;
  * optional rotated placement: the box is given in the word frame (u, v) and mapped to the base frame by an
    EXACT rational rotation (cos = (1-t^2)/(1+t^2), sin = 2t/(1+t^2), t rational) plus a rational centre.

A closed box B (Cartesian rectangle, optionally times link-length intervals) is accepted only if interval
enclosures satisfy, strictly,
    [c2](B) in (-1, 1),  [q1](B) in limits1,  [q2](B) in (q2_lo, 0) (elbow down),  [q3](B) in limits3.
Unresolved boxes are bisected at the exact rational midpoint of their widest coordinate. A depth or
leaf-count limit returns failure, never acceptance. replay() re-checks every leaf at higher precision and
verifies exact coverage of the initial box.

Units: whatever the ArmSpec link lengths use (mm for the new arm, cm for the regression test).
Dependencies: mpmath
"""
from dataclasses import dataclass
from fractions import Fraction as F

from mpmath import iv


def Fr(v):
    """Exact Fraction from a number or decimal string (via str, so 61.4 -> 307/5)."""
    return v if isinstance(v, F) else F(str(v))


def I(lo, hi=None):
    """Exact rational endpoints -> outward-rounded mpmath interval."""
    hi = lo if hi is None else hi
    a = iv.mpf(lo.numerator) / lo.denominator
    b = iv.mpf(hi.numerator) / hi.denominator
    return iv.mpf([a.a, b.b])


def strictly_inside(v, lo, hi):
    return v.a > lo and v.b < hi


def sq(v):
    """Tight enclosure of v^2 (handles intervals containing 0)."""
    a, b = v.a, v.b
    if a >= 0:
        return v * v
    if b <= 0:
        return (-v) * (-v)
    m = max(-a, b)
    return iv.mpf([0, (iv.mpf(m) * iv.mpf(m)).b])


def deg2rad(d):
    """Outward-rounded enclosure of d degrees in radians (d exact Fraction)."""
    return I(d) * iv.pi / 180


@dataclass
class ArmSpec:
    L: tuple                     # nominal link lengths, Fractions
    q_lo_deg: tuple              # lower joint limits (deg), Fractions
    q_hi_deg: tuple              # upper joint limits (deg), Fractions
    offset_deg: tuple = (F(0), F(0), F(0))   # zero-offset bound per joint (deg)

    @classmethod
    def from_config(cls, cfg, offset_deg=None):
        r = cfg["robot"]
        lim = r["joint_limits_deg"]
        L = list(r["link_lengths_mm"])
        if "pen_tip_offset_mm" in r:                 # drawing kinematics use the pen-tip chain
            L[2] = r["pen_tip_offset_mm"]
        return cls(L=tuple(Fr(v) for v in L),
                   q_lo_deg=tuple(Fr(lim[k][0]) for k in ("q1", "q2", "q3")),
                   q_hi_deg=tuple(Fr(lim[k][1]) for k in ("q1", "q2", "q3")),
                   offset_deg=tuple(Fr(v) for v in (offset_deg or (0, 0, 0))))

    def limits(self):
        """Tightened limits as (lo_interval, hi_interval) per joint, radians. Elbow down: q2 < 0."""
        out = []
        for k in range(3):
            lo = deg2rad(self.q_lo_deg[k] + self.offset_deg[k])
            hi_deg = self.q_hi_deg[k] - self.offset_deg[k]
            if k == 1:
                hi_deg = min(hi_deg, -self.offset_deg[k])          # elbow-down branch: q2 < 0
            out.append((lo, deg2rad(hi_deg)))
        return out


def joints_polar(x, y, l1, l2, l3):
    """Polar policy theta_d = atan2(y, x), radial form: q1 = theta - beta(r), q2 = q2(r), q3 = beta(r) - q2(r)."""
    r = iv.sqrt(sq(x) + sq(y))
    if not r.a > l3.b:
        return None
    u = r - l3
    c2 = (sq(u) - sq(l1) - sq(l2)) / (2 * l1 * l2)
    if not strictly_inside(c2, -1, 1):
        return None
    s2 = iv.sqrt(1 - sq(c2))
    q2 = -iv.atan2(s2, c2)
    beta = iv.atan2(-l2 * s2, l1 + l2 * c2)
    q1 = iv.atan2(y, x) - beta
    q3 = beta - q2
    return c2, q1, q2, q3


def joints_curl(x, y, l1, l2, l3):
    """Equal-curl policy q3 = q2 <= 0: |p|^2 = A + B cos q2 + C cos 2q2, solved for c = cos q2 (closed form)."""
    A = sq(l1) + sq(l2) + sq(l3)
    B = 2 * l2 * (l1 + l3)
    C = 2 * l1 * l3
    disc = sq(B) + 8 * C * (sq(x) + sq(y) - A + C)
    if not disc.a > 0:
        return None
    c = (-B + iv.sqrt(disc)) / (4 * C)
    if not strictly_inside(c, -1, 1):
        return None
    s = iv.sqrt(1 - sq(c))
    q2 = -iv.atan2(s, c)
    X = l1 + l2 * c + l3 * (2 * sq(c) - 1)
    Y = -l2 * s - 2 * l3 * s * c
    q1 = iv.atan2(y, x) - iv.atan2(Y, X)
    return c, q1, q2, q2


POLICIES = {"polar": joints_polar, "equal_curl": joints_curl}


def rational_rotation(psi_deg, digits=6):
    """Exact rational (cos, sin) close to angle psi via t = tan(psi/2) rounded to `digits` decimals."""
    import math
    t = F(str(round(math.tan(math.radians(psi_deg) / 2), digits)))
    return (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)


def to_base(box, frame):
    """Word-frame box (u, v) -> enclosure of base-frame (x, y). frame = (cx, cy, cos, sin), all exact Fractions."""
    u, v = I(*box[0]), I(*box[1])
    if frame is None:
        return u, v
    cx, cy, cs, sn = frame
    return I(cx) + I(cs) * u - I(sn) * v, I(cy) + I(sn) * u + I(cs) * v


def accept(box, spec: ArmSpec, lims=None, policy="polar", frame=None):
    x, y = to_base(box, frame)
    if len(box) == 5:
        l1, l2, l3 = (I(*b) for b in box[2:])
    else:
        l1, l2, l3 = (I(v) for v in spec.L)
    j = POLICIES[policy](x, y, l1, l2, l3)
    if j is None:
        return False
    c, q1, q2, q3 = j
    lims = lims or spec.limits()
    ok = strictly_inside(c, -1, 1)
    for q, (lo, hi) in zip((q1, q2, q3), lims):
        ok = ok and q.a > lo.b and q.b < hi.a
    return ok


def certify(box, spec: ArmSpec, dps=30, max_depth=60, max_leaves=200000, policy="polar", frame=None):
    """Return (ok, leaves, deepest). leaves: list of (box, depth)."""
    iv.dps = dps
    lims = spec.limits()
    stack = [(tuple(box), 0)]
    leaves, deepest = [], 0
    while stack:
        b, d = stack.pop()
        deepest = max(deepest, d)
        if accept(b, spec, lims, policy, frame):
            leaves.append((b, d))
            if len(leaves) > max_leaves:
                return False, leaves, deepest
            continue
        if d >= max_depth:
            return False, leaves, deepest
        k = max(range(len(b)), key=lambda i: b[i][1] - b[i][0])
        lo, hi = b[k]
        mid = (lo + hi) / 2
        left = list(b); left[k] = (lo, mid)
        right = list(b); right[k] = (mid, hi)
        stack.append((tuple(right), d + 1))
        stack.append((tuple(left), d + 1))
    return True, leaves, deepest


def volume(b):
    v = F(1)
    for lo, hi in b:
        v *= hi - lo
    return v


def replay(box, leaves, spec: ArmSpec, dps=40, policy="polar", frame=None):
    """Re-check every leaf at higher precision and verify exact coverage of the initial box."""
    iv.dps = dps
    lims = spec.limits()
    ok = all(accept(b, spec, lims, policy, frame) for b, _ in leaves)
    inside = all(all(B[0] <= lo and hi <= B[1] for (lo, hi), B in zip(b, box)) for b, _ in leaves)
    covered = sum(volume(b) for b, _ in leaves) == volume(box)
    return ok and inside and covered


def rect(x0, x1, y0, y1):
    return [(Fr(x0), Fr(x1)), (Fr(y0), Fr(y1))]


def with_links(r, link_intervals):
    """Append link-length intervals [(lo, hi), ...] to a Cartesian box."""
    return list(r) + [(Fr(lo), Fr(hi)) for lo, hi in link_intervals]
