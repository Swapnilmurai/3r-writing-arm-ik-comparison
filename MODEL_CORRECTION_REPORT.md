# MuJoCo model correction: IK3R repository model and lalitkumar790/3R-manipulator model

**Status of everything below: SIMULATED (MuJoCo, assumed servo values). Nothing here was measured on hardware. No physical validation exists. Nothing was pushed to GitHub or deployed to Vercel.**

## 1. What was wrong and what was done

The first Phase D model was my own surrogate built from a CAD OBJ package. It was not your model. You shared two sources of the real one:

| Source | What it contains | Used as |
|---|---|---|
| `IK3R_Writing_Arm.zip` (CAD, URDF, MuJoCo `arm3r.xml`, firmware, ROS 2) | STL meshes, CAD masses and inertia tensors, kp 300, armature 0.01, damping 2.0, 1 ms step | **Model A, "ik3r"**: now the model behind the browser page |
| `github.com/lalitkumar790/3R-manipulator` (`scene.xml`, URDF, firmware, audit docs) | capsule proxies, CAD link masses plus 2 x 32 g motor housings and 18 g pen, kp 0.7/0.5/0.3, torque limit 34.3 mN m, 2 ms step | **Model B, "lalit"**: a second Phase D variant, computed, not shown in the page |

The original Phase D results (`results/phase_cd/phase_d/`) are untouched. Re-runs are in `phase_d_ik3r/` and `phase_d_lalit/`. Every one of the 14 runs was repeated on both models.

All files of the second repository were fetched without problems (61 files, commit in `reference_lalit/SOURCE_COMMIT.txt`). Its meshes are stored in a lightweight derived form (`public/cad/*.txt`), so its MJCF uses capsule proxies; only the IK3R zip has the full-resolution STL meshes.

## 2. What was changed in each model (and only this)

Both variants take your XML unchanged except for:

1. **Joint and actuator ranges** set to this project's operating limits (±90° / ±125° / ±90°). Your IK3R repository limits joint 2 to [−135°, 0], one elbow branch. The ROBOT path of Phase B is on the other branch, so the repository range cannot hold it. Your lalit file has ±180°.
2. **Pen position 57.5 mm**, the calibrated pen-tip offset, instead of the CAD pen-bore centre at 60.0 mm. `--pen-tip-mm 60` reproduces your repository exactly.
3. **Lalit model only: time step 1 ms** instead of 2 ms, so half-step events resolve at 1 kHz as in the other variants.
4. Visual only: paper box, home keyframe (hinge = −q), repository cameras dropped.

Frame checks, both passed: home pen tip is (−225.5115, 44.1942) mm, matching Phase B, and the pen site agrees with forward kinematics of the logged joint angles to 1.5e-13 mm.

## 3. How the three models differ

| | Original (my surrogate) | **A: IK3R** | **B: lalit scene.xml** |
|---|---|---|---|
| Geometry | OBJ meshes | STL, 152,618 triangles | capsules, 4th DOF = virtual pen-lift slide |
| Moving mass from link 1 | 172.6 g | 139.6 g (motors folded into link masses) | 190.1 g (links + 2 x 32 g motors + 18 g pen) |
| Servo | set per run: ωn 300 rad/s, ζ = 1 | kp 300 N m/rad | kp 0.7 / 0.5 / 0.3 N m/rad |
| Torque limit | none | none | ±34.3 mN m (28BYJ-48 datasheet figure) |
| Joint damping | 0.05 | 2.0 N m s/rad | 0.002 / 0.0015 / 0.001 |
| Armature | 0.001 | 0.01 | 2e-5 / 2e-5 / 1e-5 |
| Effective inertia at home (J1/J2/J3) | n/a | 13.9 / 10.9 / 10.1 g m² (armature-dominated) | 5.48 / 1.43 / 0.15 g m² |
| Natural frequency | 300 rad/s | 147 / 166 / 173 rad/s | 11 / 19 / 45 rad/s |
| Damping ratio | 1.0 | 0.49 / 0.55 / 0.58 | 0.016 / 0.028 / 0.075 (strongly under-damped) |
| Pen height at lift 0 | n/a | tip site on paper plane | 1 mm above desk (no contact) |

The two repository servos disagree by about three orders of magnitude in stiffness. **Neither value is a measurement of the 28BYJ-48.** The repository's own README calls its damping "provisional and unmeasured".

## 4. Results (all SIMULATED)

Waypoint RMS error against the desired path, in mm:

| Run | Original | **A: IK3R** | **B: lalit** | Gates |
|---|---|---|---|---|
| Analytic | 0.084 | 0.097 | 0.239 | pass on all three |
| Null-space | 0.082 | 0.096 | 0.268 | pass on all three |
| ANN, 5 seeds | 1.55 to 2.29 | 1.54 to 2.29 | 1.58 to 2.31 | seeds 0, 2, 4 pass; seeds 1, 3 fail (step acceleration) on all three |
| ANN + FABRIK, 5 seeds | 0.084 | 0.097 | 0.236 to 0.243 | pass on all three |
| DLS / pseudoinverse | 13.73 | 13.73 | 13.74 | fail on all three (joint limits) |

* **The gate outcome is identical on all three models for all 14 runs.** The ranking of methods does not depend on which model is used.
* The servo model changes the small errors (Analytic 0.08 to 0.24 mm). It does not change the large ones, which come from the IK solutions themselves (ANN 1.5 to 2.3 mm, DLS 13.7 mm).
* DLS and pseudoinverse hit the joint limits, and MuJoCo clamps them there. That is why their error is 13.7 mm in every variant.
* **Torque in the lalit model:** peak actuator torque was 3.5 to 5.4 mN m at J1, 2.3 to 4.1 at J2 and 1.0 to 2.2 at J3. That is at most about 16% of the 34.3 mN m limit, and the limit was never reached. This is free-air motion only. **Pen-paper contact and friction are not simulated.** Your own audit estimates 31 mN m at J1 for 0.1 N pen drag, so the contact load, not the free-air load, is the open question. This result does not show the motors can write.
* Planned step rate peaks at 84 half-steps/s for Analytic, ANN+FABRIK and null-space (69 to 84), below the 100 half-steps/s limit of your buffered firmware and the 120 Hz datasheet test point. The ANN runs are higher: seed 3 reaches 115 half-steps/s and seed 2 reaches 96.

## 5. Verified / simulated / synthetic / pending

| Item | Status |
|---|---|
| Frame mapping, pen-vs-FK agreement, home pen tip | **Verified computationally** (1.5e-13 mm) |
| Browser MuJoCo WASM equals the Python MuJoCo logs (all 5 page runs) | **Verified computationally** (identical at stored float32 precision; joint angles within 7e-6°) |
| Phase C IK results; Phase D runs on the three models | **Simulated** |
| Servo stiffness, damping, armature, torque limit | **Assumed** (modelling choices from your repositories, not measured) |
| Synthetic telemetry package (`3R_Synthetic_Illustrative_Package`) | **Synthetic / illustrative.** Left unchanged. It was generated from my original-model Phase D logs, so it does not reflect these corrected models. |
| Hardware measurements (steps per revolution on all three motors, backlash, lost steps, torque vs. rate, pen-contact load, repeatability) | **Pending. None exist.** |

## 6. Conflicts between your two repositories that I could not resolve from the files

These are open until you decide or measure them. I used the defaults shown.

| Item | IK3R zip | lalit repo | Used here |
|---|---|---|---|
| Pen offset from joint 3 | 60 mm CAD bore (57.5 mm calibrated in the project) | 60 mm | 57.5 mm |
| Joint 2 range | [−135°, 0] | ±180° | ±125° (project) |
| Half-steps per revolution | 4075.77 | 4096, "some ~4076" | 4096 (measured on one motor) |
| Step timing | 2 ms drawing, 1.6 ms travel (500 to 625 Hz) | 400 Hz, buffered ≤100 Hz | project assumption 341 Hz max; planned rates stay below 85 Hz |
| Servo | kp 300, armature 0.01 | kp 0.7, armature 2e-5, ±34.3 mN m | model A used for the page; model B as a computed variant |
| Link stack heights | 41 / +9 / +9 mm | 55 / +14 / +14 mm | each model's own |
| Link masses | include the motors (57.2 / 54.2 / 28.3 g) | STL volume x 1.24 g/cm³ solid PLA (40.3 / 35.5 / 32.4 g) + separate motors | each model's own |

**One decision for you:** which model is the model of record for the paper. Both are consistent with the results above, so the paper's conclusions do not depend on it, but the servo and torque numbers quoted in the Methods section do.

## 7. Files

* Models: `arm3r_ik3r.xml`, `arm3r_lalit.xml`, `meshes_ik3r/`, generators `make_mujoco_model_ik3r.py` and `make_mujoco_model_lalit.py`.
* Code: `phase_cd/mujoco_exec.py`, `run_phase_d.py` (`--variant original|ik3r|lalit`), `compare_models.py`, `export_web_replay.py`.
* Results: `results/phase_cd/phase_d_ik3r/` and `phase_d_lalit/` (summary CSVs, 1 kHz logs of the 4 hardware candidates, `comparison_three_models.csv`, `model_parameter_differences_three_models.json`).
* Your originals, unchanged, for provenance: `reference_ik3r/` and `reference_lalit/`.
