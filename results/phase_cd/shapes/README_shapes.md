# Circle and square tasks for the six IK methods (3R stepper drawing arm)

Prepared 2026-12-08. Nothing in this folder was measured on the arm. There is no hardware data here.

## Evidence classes
| Class | What it covers | Files |
|---|---|---|
| COMPUTATIONAL | Planner output, the six IK methods evaluated with the nominal forward kinematics (links 120 / 100 / 57.5 mm) on the Phase B time stamps | `<shape>/cartesian.csv`, `joints.csv`, `verification.json`, `IK_comparison_results.csv`, `solutions_all.npz`, `ann_models/` |
| SIMULATED | Step-command model plus MuJoCo record model `lalit` (free air, no pen contact, 1 ms step) | `<shape>/phase_d_summary.csv`, `phase_d_sensitivity.csv`, `pen_paths.npz` |
| ASSUMED values | Backlash 0 / 0.25 / 0.5 / 1.0 deg per joint; step-rate limit 341.33 Hz; step-acceleration limit 1500 Hz/s; the soft, lightly damped servo of the `lalit` model (torque limit 34.3 mN m). These are sensitivity values, not measurements. | `speed_headroom.csv` and the sensitivity files |

## Tasks
* Circle: radius 20 mm, centre (-60, 120) mm, start at the west point, clockwise. Shape length 125.66 mm.
* Square: side 20 mm, centre (-60, 120) mm, start at the lower-left corner, clockwise. Shape length 80 mm.
* The pen is not lifted: the arm first draws a straight line from the home pose (-225.5, 44.2) mm to the shape start (approach), then the shape. Shape metrics use the shape part only.
* Same planner (offline DP over phi3), time law (10 mm/s, 50 mm/s^2, stop at turns > 30 deg, joint speed limit 30 deg/s), validity rule (error < 0.001 mm, inside planning limits, Y >= m_y, branch -1) and six methods as the ROBOT study.
* ANN and ANN+FABRIK: retrained per task, 5 seeds (0-4), same hyperparameters as for ROBOT; training and validation samples within 1 mm of that task's path are removed.
* The circle spans 40 mm and the square 20 mm, so the two tasks are not size-matched. One placement only.

## Files
* `Figure_shapes_circle_square.png/.pdf` - traced outlines, distance to outline over time, backlash sensitivity (representative runs: Analytic, Null-space, median-RMSE seed of ANN and of ANN+FABRIK).
* `shapes_vs_ROBOT_summary.csv` - per method and task: IK error, completion, limit violations, MuJoCo error, shape metrics, gates passed (ANN rows are means over 5 seeds).
* `speed_headroom.csv` - largest tested speed multiple (grid 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5) at which the assumed step-rate and step-acceleration gates still pass, for the whole path, the approach and the shape, and for ROBOT (whole path).
* `<shape>/IK_comparison_results.csv` - 14 runs per shape (4 single methods + 5 ANN seeds + 5 ANN+FABRIK seeds), computational.
* `<shape>/phase_d_summary.csv` - the same 14 runs through the step model and MuJoCo, backlash 0, speed 1x.
* `<shape>/phase_d_sensitivity.csv` - baseline rows plus backlash (0.25, 0.5, 1.0 deg) and speed (2x-5x) for the four representative runs.
* `<shape>/pen_paths.npz` - 1 kHz pen paths of the shape part (mm, quadrant frame) for the representative runs.
* `code/` - `shapes.py`, `run_shapes.py`, `common.py` (load_ref accepts alternative reference CSVs; ROBOT behaviour unchanged).

## Metric definitions
* Distance to outline: exact distance to the ideal circle (|r - R|) or to the nearest side of the square. Shape RMS / max are over the shape part.
* Roundness: range of the radial deviation about the least-squares circle fitted to the traced points (compare ISO 230-4 circular error G). Closure gap: distance between the first and last traced point.
* Width / height error: extent of the traced square minus 20 mm.
* In the MuJoCo log the shape window runs from the shape start to the end of the run plus the 0.4 s tail. The closure gap in MuJoCo includes servo settling at the start, so it is not a clean measure of the IK method.

## Caveats
* The square's 1.0 / 1.2 mm width / height error in MuJoCo comes with the assumed servo's overshoot at the four corner stops. The step-command reconstruction without servo dynamics gives 0.08 mm RMS distance to the outline on the same run.
* The speed headroom depends on the assumed 341.33 Hz and 1500 Hz/s. Accelerations scale with the square of the speed factor, rates linearly.
* Median ANN seeds differ between tasks (circle seed 0, square seed 4), so the ANN rows of the representative runs are not the same network.
* DLS and pseudoinverse give identical results here, as on ROBOT: the damping stays inactive far from singularities (minimum sigma2 71.8 mm/rad, the home pose, for the exact methods).
