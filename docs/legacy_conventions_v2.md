> Superseded in parts: the joint limits and l3 (60 mm CAD value, now 57.5 mm pen tip) changed later; see MODEL_CORRECTION_REPORT.md and robot_config.yaml.

# ROBOT handwriting on a planar 3R stepper arm — project code (version 2, master prompt)

One task throughout: the word **ROBOT**, written by the 3D-printed planar 3R arm (Arduino Mega 2560,
3 x 28BYJ-48 + ULN2003, open loop, no pen lift), with **every joint in [-45, +45] deg** and the run starting
from **home (-45, -45, -45)**.

## Dependencies
Python 3.10+:  `pip install numpy scipy mpmath pyyaml mujoco shapely matplotlib`

## Conventions (robot_config.yaml, used by every script) — confirmed from photos of (0,0,0), home and (45,45,45)
- Joint angles are relative to the preceding link; (0, 0, 0) = straight line. Positive = CLOCKWISE seen from above
  (user and motor convention). Home (-45, -45, -45) curls the arm to the LEFT; (45, 45, 45) curls it to the right.
  Limits [-45, 45] on each joint, independently.
- **Quadrant frame (standard; all reported coordinates, CSV, JSON, figures)**: origin at the joint-1 axis (base
  centre), **X to the right** of the arm, **Y forward** along the straight arm, seen from above. Zero angles = arm along
  +Y. FK: X = sum l_i sin(phi_i), Y = sum l_i cos(phi_i), phi_i = q1 + ... + qi. Home and ROBOT lie in quadrant II;
  (45, 45, 45) is in quadrant I; nothing the arm can reach within +/-45 deg has Y < 0.
- Internal arm frame (computation only, verified kinematics and certificates): x = Y, y = X, z down.
  `Arm3R.to_quadrant()` / `from_quadrant()` convert; `Arm3R.fk_quadrant()` gives the quadrant FK directly.
- Motors: q_motor = q (direction_sign = +1, verify each joint). Home = -512 half-steps per joint from the straight
  reference (4096 half-steps per turn). MuJoCo world (x = Y, y = -X, z up, CCW positive): q_mujoco = -q.
- The internal frame turns clockwise seen from above, so the word is reflected about its baseline before placement;
  on the table it reads correctly (checked numerically). The certified box is symmetric, so the certificate holds.
- Link 3 has two separate points: CAD tool frame (pen-bore centre) at 60.0 mm, pen tip at 57.5 mm (provisional,
  half-circle chord test). Drawing kinematics use the pen tip; MuJoCo has sites `tool0_cad` and `pen_tip`.
- Redundancy: equal-curl policy q3 = q2 with q2 <= 0 (closed-form IK). Home lies on it. The published polar policy
  is kept for comparison only (under +/-45 deg it leaves a 16.6 mm band).

## Files
| File | Purpose |
|---|---|
| `robot_config.yaml` | Single source of truth (v2). Previous configs: `robot_config_v1.yaml.bak`, `robot_config_v2_cadlimits.yaml.bak` |
| `arm_model.py` | `Arm3R`: FK for pen tip and CAD tool frame, `validate_joint_angles()` (central check), equal-curl and polar IK |
| `make_mujoco_model.py` -> `arm3r.xml` | MuJoCo model generated from the config (CAD meshes in `meshes/`, limits +/-45 deg) |
| `test_step1_consistency.py` | MuJoCo vs Python FK (pen tip and CAD tool frame), reference and home poses |
| `check_joint_limits_cad.py` | CAD self-collision angles; shows the +/-45 deg limits are far from any contact |
| `robot_word.py` | Single-stroke ROBOT path in task units (no pen lift) |
| `cert_core.py` | Interval certificate (from `interval_cert.py`, Zenodo 10.5281/zenodo.24333358): polar and equal-curl policies, exact rational rotation of the word |
| `test_cert_regression.py` | Must reproduce the published Table 1 exactly |
| `workspace45.py` | Verification + certified ROBOT placement under +/-45 deg with the equal-curl policy -> `results/ws45/` |
| `kinematics_q.py`, `workspace_full.py` | Master prompt v3, Phase A (complete workspace, quadrants, singularities) -> `results/workspace_full/` |
| `ik_methods.py` | Analytic, DLS (from the JCDE solver, Zenodo 10.5281/zenodo.23126494), FABRIK — to be switched to the equal-curl task in the IK step |
| `placement.py`, `compare_ik.py` | LEGACY (CAD limits, polar policy); results in `results/legacy_cad_limits_polar/` |


## Master prompt v3 — Phase A: complete workspace, quadrants, Jacobian, singularities
Files: `kinematics_q.py` (quadrant-frame FK, analytic 2x3 Jacobian, closed-form singular values, IK over BOTH elbow
branches for any link-3 angle), `workspace_full.py` (analysis, report and Figures 1-6 -> `results/workspace_full/`).
Run: `python workspace_full.py` (~2 min). Checked against `arm_model` FK (0 difference), finite-difference Jacobian
(4e-8 mm/rad), NumPy SVD (1e-12), IK round trip on both branches (2e-10 rad).
No joint relationship, orientation rule or branch is imposed; no image filling is used anywhere.
Key results (pen tip, every joint in [-45, 45] deg):
- Radius 229.801-277.500 mm (exact); min Y = 44.194 mm (exact) -> the joint limits alone keep the pen in quadrants I
  and II; Y >= m_y (20 mm) excludes nothing. Area 29 267 mm^2 (14 633.5 per quadrant), 1 component, 0 holes.
- Boundary: estimated (0.5 mm) boundary lies within 0.26 mm of the exact analytic candidate curves.
- Singular set: exactly q2 = q3 = 0 (outer arc r = 277.5 mm). Every IK solution is near-singular (sigma2 < 10 mm/rad)
  only in a 0.8 mm band at the outer arc (376.5 mm^2).
- Restrictions lose workspace: polar 24 %, equal curl (one sign) 65 %, one elbow branch 72 %, equal curl (both signs) 97 %.

## Run
```
python arm_model.py
python make_mujoco_model.py
python test_step1_consistency.py
python test_cert_regression.py
python robot_word.py
python workspace45.py            # ~10 min (robust certificate); add --reuse to re-place and redraw only
```

## Expected output (tested: Python 3.13, MuJoCo 4.0.1)
```
arm_model.py   (X, Y) pen: reference (0, 277.5), home (-225.511, 44.194), (45,45,45) (225.511, 44.194); CAD tool frame 2.5 mm further
               equal_curl_radial_interval_mm [229.801 277.5]   polar_radial_interval_mm [260.898 277.5]
test_step1     pen-tip and CAD-tool mismatch ~1e-13 mm (10 000 configs, reference, home) -> PASS
test_cert_regression   R0 86/13, RL 45/9, RL +/-1% 14619/35 -> PASS
workspace45.py  largest ROBOT-aspect rectangle (any position and rotation):
  free orientation, sampled upper bound   147.6 x 38.9 mm   (not a certificate)
  polar policy, certified                  57.25 x 15.10 mm (738 leaves, depth 22, replay OK)
  equal-curl, certified (nominal)         144.36 x 38.09 mm (638 leaves, depth 22, replay OK)
  equal-curl, certified (robust)          129.57 x 34.19 mm (58 223 leaves, depth 32, replay OK)
     robust = all link lengths L1 119.5-120.5, L2 99.5-100.5, pen 57.0-58.0 mm AND joint offsets up to +/-1 deg
  ROBOT placed in the robust rectangle: 103.7 x 27.35 mm, 4213 points, spacing <= 0.11 mm, letters' tops away from the base
     q1 -27.0..10.1, q2 = q3 -41.4..-18.4 deg; 0 violations, 0 unreachable; min margin to limits 3.6 deg;
     80 028 joint-space interpolated points checked, 0 violations; FK residual ~1e-13 mm; margin m = 3.42 mm
     quadrant frame: start of R (X, Y) = (-163.51, 178.94) mm, end of T (-87.51, 254.55) mm, both in quadrant II;
     word spans X -177.2..-80.9, Y 178.9..254.5 mm; robust rectangle centre (-125.51, 216.74), long side 30.07 deg from +X
     home -> start: pen 148.3 mm, joints +31.7/+6.7/+6.7 deg
```

## What is and is not established
- Certified (interval arithmetic, outward rounding, exact rational boxes and rotation, replayed at 40 digits with
  exact coverage): every point of the rectangle has an equal-curl IK solution with all three joints strictly
  inside [-45, 45] deg (robust case: inside [-44, 44] deg for every link length in the intervals).
- Joint-space linear interpolation between valid waypoints stays valid because the joint box is convex
  (checked numerically too). Cubic splines can overshoot and must be re-checked.
- Not yet: approach from home and return (trajectory step), IK comparison under the new task, MuJoCo actuator-level
  simulation, Arduino commands, physical runs. Nothing here is a physical result.

## Still to confirm on the arm
- Each motor's direction separately with a small jog (positive = clockwise seen from above). Home curling left is
  confirmed by photo.
- Table space: everything is in quadrant II (left of the arm): home pen at X = -225.5 mm; word X -177..-81, Y 179..255 mm.
  Keep at least ~250 mm of flat table to the left of the base centre. Marking the base centre and the X, Y axes on the
  table lets the sheet be placed with a ruler (no camera).
- Pen-tip offset (57.5 mm, provisional); link tolerance (+/-0.5 mm assumed); joint offset after homing (+/-1 deg assumed).
- No pen lift: the 148.3 mm approach from home to the start of R is drawn. Slide the sheet in after the arm reaches
  the start, or accept the approach line (it does not cross the word).

## v4 (28 Nov 2026): wide joint limits, Quadrants I-II, Phase B
Decisions: the +/-45 deg limit is removed (general writing robot, any letter or shape). Operating limits q1 [-90, 90],
q2 [-125, 125], q3 [-90, 90] deg (CAD-EST, confirm by jogging); planning keeps 5 deg inside them. The pen must stay in
quadrants I and II with Y >= 20 mm (hard rule, not guaranteed by the limits any more).

Run order:
1. `python workspace_v4.py` (about 10 min) -> results/workspace_v4/ (Phase A: W_full, W_perm, singularities, Figs 1-6).
   W_perm = {Y >= 20, 51.34 <= r <= 277.5 mm}, 1 077 cm^2.
2. `python redundancy_ik.py` -> self-test of the path-level redundancy IK (DP over phi3 and both elbow branches,
   no-jump constraint, phi3 smoothing; pen exact to 1e-13 mm).
3. `python phase_b_robot.py` (about 2 min) -> results/phase_b/: placement.json, verification.md/.json,
   robot_cartesian.csv, robot_joints.csv, fig7_robot_trajectory.png.

Key Phase B finding: point-wise reachability is not enough. A branch change (q2 = 0) is only possible at r >= 227.4 mm,
so a word written closer to the base must lie entirely inside ONE elbow branch region; placements are screened with the
branch maps and accepted only after the path IK finds a continuous solution from home.
