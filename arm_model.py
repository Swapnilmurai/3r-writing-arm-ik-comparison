"""arm_model.py -- kinematic model of the planar 3R drawing arm, read from robot_config.yaml.

All lengths in mm, all angles in rad unless a name ends in _deg.
Frames
  * QUADRANT frame (standard, used for ALL reported coordinates, files and figures): origin at the joint-1 axis
    (base centre), X to the RIGHT of the arm, Y FORWARD along the straight arm, seen from above.
    Joint angles: relative to the preceding link, clockwise positive, zero = straight along +Y (user and motor
    convention; home (-45,-45,-45) curls the arm to the left, into quadrant II).
    Forward kinematics: X = sum l_i sin(phi_i), Y = sum l_i cos(phi_i), phi_i = q_1 + ... + q_i.
  * internal arm frame (computation only; verified kinematics and certificates): x = Y (forward), y = X (right),
    z down; in it the same joint angles are the usual counter-clockwise-about-+z angles, so x = sum l cos, y = sum l sin.
    to_quadrant() / from_quadrant() convert. MuJoCo world: x = Y, y = -X, z up, q_mujoco = -q.
Two end points on link 3 are kept separate:
  * CAD tool frame   at link_lengths_mm[2] (60 mm, pen-bore centre)   -> fk_tool()
  * pen tip          at pen_tip_offset_mm (57.5 mm, provisional)      -> fk()  (used for drawing)
"""
from pathlib import Path

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).with_name("robot_config.yaml")


class Arm3R:
    def __init__(self, config_path=CONFIG_PATH):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        r = self.cfg["robot"]
        self.L_tool = np.asarray(r["link_lengths_mm"], dtype=float)                  # CAD chain
        pen = r.get("pen_tip_offset_mm", self.L_tool[2])
        self.L = np.array([self.L_tool[0], self.L_tool[1], float(pen)])              # pen-tip chain (drawing)
        lim = r["joint_limits_deg"]
        self.q_min_deg = np.array([lim["q1"][0], lim["q2"][0], lim["q3"][0]], float)
        self.q_max_deg = np.array([lim["q1"][1], lim["q2"][1], lim["q3"][1]], float)
        self.q_min, self.q_max = np.deg2rad(self.q_min_deg), np.deg2rad(self.q_max_deg)
        self.q_home = np.deg2rad(r["home_pose_deg"])
        self.mujoco_sign = np.asarray(r.get("mujoco_sign", [1, 1, 1]), float)

    # ---------- forward kinematics ----------
    @staticmethod
    def _fk(q, L):
        q = np.atleast_2d(q)
        a = np.cumsum(q, axis=1)
        return np.stack([(L * np.cos(a)).sum(axis=1), (L * np.sin(a)).sum(axis=1)], axis=1), a[:, 2]

    def fk(self, q):
        """Pen tip: q (3,) or (N,3) [rad] -> (N,2) [mm], tool angle (N,) [rad]."""
        return self._fk(q, self.L)

    def fk_tool(self, q):
        """CAD tool frame (pen-bore centre)."""
        return self._fk(q, self.L_tool)

    def joint_positions(self, q, tool=False):
        """Base, joint 2, joint 3 and pen tip (or CAD tool frame) for one configuration -> (4, 2) [mm]."""
        L = self.L_tool if tool else self.L
        a = np.cumsum(q)
        pts = [np.zeros(2)]
        for Li, ai in zip(L, a):
            pts.append(pts[-1] + Li * np.array([np.cos(ai), np.sin(ai)]))
        return np.array(pts)

    # ---------- quadrant (reporting) frame ----------
    @staticmethod
    def to_quadrant(P):
        """Internal arm frame (x forward, y right) -> quadrant frame (X right, Y forward). P (...,2)."""
        P = np.asarray(P, float)
        return P[..., ::-1].copy()

    @staticmethod
    def from_quadrant(PQ):
        """Quadrant frame (X right, Y forward) -> internal arm frame (x forward, y right)."""
        PQ = np.asarray(PQ, float)
        return PQ[..., ::-1].copy()

    def fk_quadrant(self, q):
        """Pen tip in the quadrant frame: X = sum l sin(phi), Y = sum l cos(phi), phi cumulative clockwise angle."""
        q = np.atleast_2d(q)
        phi = np.cumsum(q, axis=1)
        return np.stack([(self.L * np.sin(phi)).sum(axis=1), (self.L * np.cos(phi)).sum(axis=1)], axis=1)

    # ---------- limits ----------
    def within_limits(self, q, strict=True):
        q = np.atleast_2d(q)
        if strict:
            return np.all((q > self.q_min) & (q < self.q_max), axis=1)
        return np.all((q >= self.q_min) & (q <= self.q_max), axis=1)

    def validate_joint_angles(self, q_deg):
        """Central joint-limit check (master prompt, section 13): True only if EVERY angle is inside
        [JOINT_MIN_DEG, JOINT_MAX_DEG] for its joint. Accepts (3,) or (N,3) in degrees; returns bool or bool array."""
        q_deg = np.asarray(q_deg, float)
        ok = np.all((q_deg >= self.q_min_deg) & (q_deg <= self.q_max_deg), axis=-1) & np.all(np.isfinite(q_deg), axis=-1)
        return bool(ok) if ok.ndim == 0 else ok

    # ---------- redundancy policies (closed-form IK, pen tip) ----------
    def ik_equal_curl(self, P):
        """Equal-curl policy q3 = q2, negative curl branch (q2 <= 0). P (N,2) mm -> q (N,3), reachable mask.
        |p|^2 = A + B cos q2 + C cos 2q2 with A = l1^2+l2^2+l3^2, B = 2 l2 (l1+l3), C = 2 l1 l3  -> quadratic in cos q2."""
        l1, l2, l3 = self.L
        P = np.atleast_2d(P)
        A, B, C = l1**2 + l2**2 + l3**2, 2 * l2 * (l1 + l3), 2 * l1 * l3
        r2 = (P**2).sum(axis=1)
        disc = B * B + 8 * C * (r2 - A + C)
        c = (-B + np.sqrt(np.maximum(disc, 0))) / (4 * C)
        reach = (disc >= 0) & (c <= 1) & (c >= -1)
        q2 = -np.arccos(np.clip(c, -1, 1))
        X = l1 + l2 * np.cos(q2) + l3 * np.cos(2 * q2)
        Y = l2 * np.sin(q2) + l3 * np.sin(2 * q2)
        q1 = np.arctan2(P[:, 1], P[:, 0]) - np.arctan2(Y, X)
        q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
        return np.stack([q1, q2, q2], axis=1), reach

    def ik_polar(self, P):
        """Polar policy theta_d = atan2(y, x), elbow-negative branch (q2 <= 0)."""
        l1, l2, l3 = self.L
        P = np.atleast_2d(P)
        th = np.arctan2(P[:, 1], P[:, 0])
        wx, wy = P[:, 0] - l3 * np.cos(th), P[:, 1] - l3 * np.sin(th)
        c2 = (wx**2 + wy**2 - l1**2 - l2**2) / (2 * l1 * l2)
        q2 = -np.arccos(np.clip(c2, -1, 1))
        q1 = np.arctan2(wy, wx) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
        q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
        q3 = (th - q1 - q2 + np.pi) % (2 * np.pi) - np.pi
        return np.stack([q1, q2, q3], axis=1), np.abs(c2) <= 1

    # ---------- workspace summary ----------
    def polar_radial_interval(self):
        """Pen radii admissible under the polar policy, negative elbow (generalised Lemma 1; see step 2)."""
        l1, l2, l3 = self.L
        assert l1 >= l2, "radial form assumes l1 >= l2"
        q2_min, q3_max = self.q_min[1], self.q_max[2]
        bounds = {
            "reach": l1 - l2,
            "q2 limit": np.sqrt(max(l1**2 + l2**2 + 2 * l1 * l2 * np.cos(q2_min), 0.0)),
            "q3 limit": l2 * np.cos(q3_max) + np.sqrt((l2 * np.cos(q3_max))**2 + l1**2 - l2**2),
        }
        binding = max(bounds, key=bounds.get)
        return (l3 + bounds[binding], l1 + l2 + l3), binding, bounds

    def equal_curl_radial_interval(self):
        """Pen radii under the equal-curl policy with q2 = q3 in [max(q2_min, q3_min), 0]."""
        l1, l2, l3 = self.L
        qmin = max(self.q_min[1], self.q_min[2])
        r = lambda q: abs(l1 + l2 * np.exp(1j * q) + l3 * np.exp(2j * q))
        return (r(qmin), l1 + l2 + l3)

    def workspace_summary(self):
        (r_lo, r_hi), binding, _ = self.polar_radial_interval()
        return {
            "max_reach_mm": float(self.L.sum()),
            "polar_radial_interval_mm": (r_lo, r_hi),
            "polar_inner_bound_set_by": binding,
            "equal_curl_radial_interval_mm": self.equal_curl_radial_interval(),
        }


if __name__ == "__main__":
    arm = Arm3R()
    print("CAD chain (mm):", arm.L_tool, "  pen-tip chain (mm):", arm.L)
    print("joint limits (deg):", arm.q_min_deg, arm.q_max_deg)
    for name, q in (("reference (0,0,0)", np.zeros(3)), ("home", arm.q_home), ("(45,45,45)", np.full(3, np.pi / 4))):
        p, th = arm.fk(q); t, _ = arm.fk_tool(q)
        PQ, TQ = arm.to_quadrant(p[0]), arm.to_quadrant(t[0])
        assert np.allclose(PQ, arm.fk_quadrant(q)[0], atol=1e-9)
        print(f"{name:18s} q(deg) {np.rad2deg(q)}  pen (X,Y) {np.round(PQ, 3)}  CAD tool (X,Y) {np.round(TQ, 3)}  "
              f"valid {arm.validate_joint_angles(np.rad2deg(q))}")
    for k, v in arm.workspace_summary().items():
        print(f"{k}: {v if isinstance(v, str) else np.round(v, 3)}")
