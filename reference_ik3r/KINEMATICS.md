# Kinematics of the IK3R arm

## Frames

`base_link` sits on the table directly under joint 1: x to the right, y forward, z up. All three joint
axes are parallel to z, so the arm is a planar 3R manipulator and only (x, y) of the pen tip changes.

| URDF joint | parent → child | origin (mm) | axis | limits |
|---|---|---|---|---|
| `joint1` | base_link → link1 | (0, 0, 41) | z | 0 … 180° |
| `joint2` | link1 → link2 | (120, 0, 9) | z | −135 … 0° |
| `joint3` | link2 → link3 | (100, 0, 9) | z | −90 … 90° |
| `pen_tip_joint` (fixed) | link3 → pen_tip | (60, 0, −59) | | |

Each link frame sits on its joint axis at the underside of the printed link, with the link pointing
along its own +x. The z offsets are the printed stack heights; the pen tip is at z = 0 (the paper).

**Standard DH parameters** (planar part):

| i | a<sub>i</sub> (mm) | α<sub>i</sub> | d<sub>i</sub> (mm) | θ<sub>i</sub> |
|---|---|---|---|---|
| 1 | 120 | 0 | 41 | θ1 |
| 2 | 100 | 0 | 9 | θ2 |
| 3 | 60 | 0 | 9 | θ3 |

Tool: the pen tip is 59 mm below frame 3 (−59 mm along z3), which puts it on the table.

## Forward kinematics

With φ = θ1 + θ2 + θ3 the pen orientation (the "wrist angle" θe):

    x = L1 cos θ1 + L2 cos(θ1 + θ2) + L3 cos φ
    y = L1 sin θ1 + L2 sin(θ1 + θ2) + L3 sin φ

Home pose (90°, −90°, 0°) gives (160, 120) mm. `tools/build_robot_files.py` checks the URDF against
these equations on 2,000 random poses (largest difference 1e-13 mm).

## Closed-form inverse kinematics (reference)

For a target (x, y) and a chosen wrist angle θe:

    wx = x − L3 cos θe,   wy = y − L3 sin θe                      (joint-3 position)
    c2 = (wx² + wy² − L1² − L2²) / (2 L1 L2)                       (needs |c2| ≤ 1)
    θ2 = −arccos(c2)                                               (elbow-right branch, θ2 ≤ 0)
    θ1 = atan2(wy, wx) − atan2(L2 sin θ2, L1 + L2 cos θ2)
    θ3 = θe − θ1 − θ2

The arm is redundant for (x, y), so θe is chosen once per drawing: the controller scans θe from −180° to
179° and keeps the value that leaves the largest margin to every joint limit while |sin θ2| ≥ 0.05
(away from the stretched-out singularity θ2 = 0). Typical values: circle 7°, star 5°, ROBOT −7°.

**Jacobian** (for speed or singularity checks), with s1 = sin θ1, s12 = sin(θ1+θ2), s123 = sin φ and the same for cos:

    J = [ −L1 s1 − L2 s12 − L3 s123   −L2 s12 − L3 s123   −L3 s123 ]
        [  L1 c1 + L2 c12 + L3 c123    L2 c12 + L3 c123    L3 c123 ]

## Workspace used for writing

- Square writing area x, y ∈ [28, 205.3] mm: the paper's normalised [0.3, 2.2] square scaled to the
  280 mm reach.
- The pen stays at least 90 mm from joint 1 (the base is 70 mm in radius).
- Each line is cut into points at most 1 mm apart.

## Mechanical limits found from the CAD

| Interference | Where | Limit |
|---|---|---|
| Joint-3 motor (under link 2) hits the base | body 8 mm in from joint 3, base radius 70 mm | θ2 ≥ −135° |
| Joint-3 motor hits link 1 | link 2 folded back over link 1 | θ2 ≥ −161° |
| Pen hits the base | pen closer than 76 mm to joint 1 | planner keeps ≥ 90 mm |

The URDF and MuJoCo models therefore stop joint 2 at −135°. The dataset and the paper use the full
−180…0° range; real drawings use −122° to −58°.

## Neural IK (as in the paper)

- Data: 150,000 exact (x, y, θe) → (θ1, θ2, θ3) samples inside the writing area (`ik/dataset/gen_dataset.py`,
  seed 42; train / validation / test = 105,000 / 22,500 / 22,500).
- Inputs chosen by round-robin feature selection: S* = {x, y, θe, sin θe, wx}, with wx = x − L3 cos θe.
- Network: 5 → 100 ReLU → 100 ReLU → 3, standardised inputs and outputs, weights in `ik_mlp.json` / `ik_mlp.npz`.
- Test set: mean joint error 0.0028 rad; pen-tip error 0.42 mm mean, 0.90 mm at the 95th percentile.
- At run time the predicted angles are clamped to the joint limits and rounded to whole half-steps
  (0.088°), and all three motors step together so each line segment is straight in joint space.
