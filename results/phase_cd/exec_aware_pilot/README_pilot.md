# Execution-aware redundancy resolution: pilot (2026-12-08)

Evidence class: COMPUTATIONAL (step model) and SIMULATED (MuJoCo record model `lalit`). Nothing is measured on the arm.
The step-rate limit (341.33 Hz), the step-acceleration limit (1500 Hz/s) and the backlash values are ASSUMED, so every
speed number below is a ratio against those assumed limits, not an absolute speed.

## What was done

For the planar 3R arm, phi3 = q1+q2+q3 is the one free number per waypoint. For any phi3 the closed form puts the pen exactly
on the path. The existing offline planner chooses phi3 by joint travel, conditioning and joint-limit margin; its cost has no
term for the step acceleration an open-loop stepper has to execute.

`phase_cd/exec_aware.py` keeps the planner's phi3 as the starting point and solves for a smooth correction x(s) (x = 0 at the
home pose) with sparse nonlinear least squares. Terms: hinge on step-rate acceleration above a target, hinge on step rate above
the baseline peak, a floor on the joint-limit margin (baseline minimum minus 0.5 deg), a floor on sigma2 (90 % of the baseline
minimum), a small penalty on all accelerations and on joint travel. Time stamps are the baseline time stamps (the 30 deg/s
joint-speed cap in the time law is never active; checked). One setting for all three tasks: acceleration target 200 Hz/s, 300
function evaluations, no per-task tuning.

Run: `python -m phase_cd.run_exec_aware_pilot` (about 2 minutes).

## Result (baseline = closed form on the planner's phi3)

| Task | Plan | Peak step accel (Hz/s) | of which shape part | Whole-path headroom | Shape-only headroom | Reversals | Smallest margin (deg) | Largest phi3 change (deg) |
|---|---|---|---|---|---|---|---|---|
| Circle | baseline | 491.0 | 288.7 | 1.5x | 2.0x | 11 | 14.15 | - |
| Circle | execution-aware | 257.8 | 200.4 | 2.0x | 2.5x | 10 | 14.18 | 0.49 |
| Square | baseline | 533.8 | 400.5 | 1.5x | 1.75x | 16 | 14.08 | - |
| Square | execution-aware | 257.8 | 227.6 | 2.0x | 2.5x | 14 | 13.72 | 0.44 |
| ROBOT | baseline | 376.6 | - | 1.75x | - | 65 | 7.17 | - |
| ROBOT | execution-aware | 275.8 | - | 2.0x | - | 52 | 7.18 | 0.44 |

Unchanged by the method: pen error (rounding level, below 1e-12 mm), inside the planning limits (all waypoints), branch q2 < 0,
sigma2 minimum (71.8 mm/rad), step-model RMS pen error (0.16 / 0.16 / 0.14 mm), total steps (-0.6 % to -0.8 %).
Headroom is the largest tested multiple (grid 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5) at which both assumed step gates pass.

## What the pilot does NOT show

* **No accuracy gain at equal speed.** In MuJoCo the shape RMS at 1x is 0.15 / 0.15 mm (circle) and 0.32 / 0.35 mm (square),
  baseline / execution-aware; at 2x it is 0.43 / 0.41 and 0.69 / 0.61 mm. The difference is small and of mixed sign; the gain is
  that the 2x run passes the assumed acceleration gate (baseline fails it on all three tasks).
* **No backlash benefit.** Step-model pen error with 0.5 deg / 1.0 deg backlash: circle 0.709 / 1.446 -> 0.717 / 1.464 mm,
  square 0.669 / 1.352 -> 0.675 / 1.367 mm, ROBOT 0.771 / 1.572 -> 0.772 / 1.568 mm. Reversals fall a little, the error does not.
* **The whole-path gain comes from the start-up.** The baseline peak sits in the first five waypoints of the approach, where the
  arm leaves the home pose at rest. The execution-aware plan lowers it to a floor of about 258 Hz/s that does not move when the
  margin, sigma2 and rate limits are removed (checked on the circle). That floor is set by the pinned home start and the pen time
  law, not by phi3. Reaching 2.5x on the whole path would need 240 Hz/s or less.
* **Plain smoothing is not an equivalent alternative** on the circle and the square: extra Gaussian smoothing of the planner's
  phi3 (4, 8, 16, 32 mm) leaves the whole-path peak at 491 / 534 Hz/s. It raises the circle's shape-part peak (288.7 -> 322-432 Hz/s) and does not
  lower the square's consistently (400.5 -> 382-451 Hz/s). On ROBOT it is an equivalent alternative on the headroom grid: 4 mm and 8 mm extra smoothing already
  reach 2.0x (peak 340 and 372 Hz/s, against 276 for the execution-aware plan).
* The step model has no missed steps. Whether exceeding the assumed gate really loses steps on the arm is untested.
* A gentler time law removes the same peak without touching phi3: see the retiming ablation below. It undoes the whole-path gain.

## Retiming ablation (the obvious alternative; `phase_cd/ablation_retiming.py`)

Keep the planner's phi3 and slow down only where the assumed step acceleration (1500 Hz/s) would be exceeded: a smooth local
time stretch, raised around violating waypoints until the whole path passes (a heuristic, applied identically to both plans, so
the extra times are upper bounds on the minimum). Extra drawing time needed to pass the acceleration gate, relative to plain
uniform speed-up:

| Task | Speed | Planner phi3 | Execution-aware phi3 |
|---|---|---|---|
| Circle | 2.0x | +0.18 % | 0 |
| Circle | 2.5x | +0.95 % | +0.03 % |
| Square | 2.0x | +0.38 % | 0 |
| Square | 2.5x | +2.60 % | +0.07 % |
| ROBOT | 2.0x | +0.004 % | 0 |
| ROBOT | 2.5x | +1.16 % | +0.08 % |

* With this retiming the planner's phi3 passes both assumed gates at 2.5x on all three tasks (MuJoCo, circle and square: all
  gates pass, shape RMS 0.65 / 1.01 mm against 0.56 / 1.16 mm for the execution-aware plan, mixed sign).
* At 3x both plans fail the step-rate gate, for the same reason: the minimum interval between consecutive steps of one motor
  is 2.66 ms against 2.93 ms allowed (17-71 intervals, planner phi3; 21-69, execution-aware). That is the step scheduling at the
  waypoint rate, not the redundancy choice.
* So the whole-path headroom gain (1.5x -> 2.0x) is a statement about uniform speed-up without retiming. With a retiming of
  1-3 % extra time at 2.5x the planner's phi3 reaches the same ceiling, and the execution-aware phi3 saves 0.9-2.5 % of the
  drawing time at 2.5x. That is the size of the benefit.

## Files

* `pilot_summary.csv` - all metrics per task and plan (step model, gates, headroom, reversals, backlash sensitivity).
* `pilot_mujoco.csv` - MuJoCo record-model runs at 1, 1.5, 2, 2.5 times speed, both plans.
* `ablation_extra_smoothing.csv` - extra smoothing of the planner's phi3.
* `ablation_retiming.csv`, `ablation_retiming_mujoco.csv` - local retiming of both plans at 1.5, 2, 2.5, 3 times speed (MuJoCo: circle and square at 2 and 2.5 times).
* `plans/<task>_exec_aware_joints.csv` - optimised joint paths (deg, 10 decimals), same time stamps as the baseline.
* `pilot_settings.json` - settings, optimiser log, assumed values.
* Code: `phase_cd/exec_aware.py`, `phase_cd/run_exec_aware_pilot.py`, `phase_cd/ablation_retiming.py`.
