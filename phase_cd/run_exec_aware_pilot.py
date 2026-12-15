"""run_exec_aware_pilot.py -- PILOT of execution-aware redundancy resolution on ROBOT, circle and square.  COMPUTATIONAL / SIMULATED.

Run:  python -m phase_cd.run_exec_aware_pilot
Out:  results/phase_cd/exec_aware_pilot/
        pilot_summary.csv            baseline (closed form on the planner's phi3) vs execution-aware phi3, step-model level
        pilot_mujoco.csv             the same two plans in the MuJoCo record model 'lalit' at 1, 1.5, 2, 2.5 times speed
        ablation_extra_smoothing.csv extra Gaussian smoothing of the planner's phi3 (the obvious alternative), same metrics
        plans/<task>_exec_aware_joints.csv   optimised joint paths (deg), same time stamps as the baseline
        pilot_settings.json, README_pilot.md

Same settings for all three tasks (no per-task tuning). All limits (step rate 341.33 Hz, step acceleration 1500 Hz/s, backlash
values) are ASSUMED; nothing is measured on the arm.
"""
import dataclasses
import json
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import exec_aware as EA
from . import mujoco_exec as MX
from . import shapes as SH
from . import stepper as ST
from .common import K, RESULTS, jdump, load_ref, write_csv
from .run_phase_d import safety_gates
from .run_shapes import _sim_row

OUT = RESULTS / "exec_aware_pilot"
SETTINGS = EA.EASettings(acc_target_hz_s=200.0, max_nfev=300)           # one setting for every task
SPEEDS = (1.0, 1.5, 2.0, 2.5)


def task(name):
    if name == "ROBOT":
        ref = load_ref()
        return ref, None, K.ik_given_phi3(ref.P, ref.phi3_ref, ref.branch, ref.L)[0]
    ref = SH.load_shape_ref(name)
    return ref, SH.shape_slice(ref), np.load(SH.OUT / name / "solutions_all.npz")["Analytic"]


def summary_row(name, plan, Q, ref, i0):
    cfg = ref.cfg
    e = EA.evaluate_plan(Q, ref, cfg, i0=i0)
    bl = e["backlash_step_model_rms_max_mm"]
    hw, hs, ha = e["headroom_whole"], e.get("headroom_shape", {}), e.get("headroom_approach", {})
    r = {"task": name, "plan": plan, "pen_error_max_mm": e["pen_error_max_mm"], "inside_planning_limits": e["inside_planning_limits"],
         "min_margin_to_operating_limit_deg": e["min_margin_to_operating_limit_deg"], "min_sigma2_mm_per_rad": e["min_sigma2_mm_per_rad"],
         "max_phi3_change_deg": e["max_phi3_dev_deg"], "joint_travel_deg": e["joint_travel_deg"], "steps_total": e["steps_total"],
         "peak_rate_hz": e["peak_rate_hz"], "peak_accel_hz_s": e["peak_accel_hz_s"],
         "peak_accel_shape_hz_s": e.get("peak_accel_shape_hz_s", ""), "peak_accel_approach_hz_s": e.get("peak_accel_approach_hz_s", ""),
         "headroom_whole": hw["both"], "headroom_whole_rate_gate": hw["rate"], "headroom_whole_accel_gate": hw["accel"],
         "headroom_shape": hs.get("both", ""), "headroom_approach": ha.get("both", ""),
         "continuous_headroom_from_peak_accel": float(np.sqrt(1500.0 / e["peak_accel_hz_s"])),
         "reversals_m1": e["reversals"][0], "reversals_m2": e["reversals"][1], "reversals_m3": e["reversals"][2], "reversals_total": e["reversals_total"],
         "step_model_rms_mm": e["step_model_rms_mm"], "step_model_max_mm": e["step_model_max_mm"],
         "time_stamp_change_vs_time_law_s": EA.check_time_law(Q, ref, cfg)}
    for b in (0.25, 0.5, 1.0):
        r[f"backlash_{b}_step_model_rms_mm"] = bl[b][0]
    return r


def mujoco_rows(name, plan, Q, ref, i0):
    cfg = ref.cfg
    rows = []
    for s in SPEEDS:
        if i0 is None:
            refs = dataclasses.replace(ref, t=ref.t / s) if s != 1.0 else ref
            p = ST.make_plan(Q, refs, cfg); feas = ST.feasibility(p, refs, cfg); ev, _, _ = ST.event_checks(p, refs)
            log = MX.run(p, refs, cfg, variant="lalit"); sm = MX.analyse(log, refs)["summary"]
            g = safety_gates(feas, ev, sm, flagged_ik=0)
            r = {"waypoint_rms_mm": sm["waypoint_error_rms_mm"], "waypoint_max_mm": sm["waypoint_error_max_mm"], "shape_rms_dev_mm": "", "shape_max_dev_mm": "",
                 "passes_all_gates": len(g) == 0, "failed_gates": "; ".join(g)}
        else:
            r0, _ = _sim_row("Analytic", name, ref, i0, Q, cfg, speed=s)
            r = {"waypoint_rms_mm": r0["mujoco_waypoint_rms_mm"], "waypoint_max_mm": r0["mujoco_waypoint_max_mm"],
                 "shape_rms_dev_mm": r0["mj_shape_rms_dev_mm"], "shape_max_dev_mm": r0["mj_shape_max_dev_mm"],
                 "passes_all_gates": r0["passes_all_simulation_safety_gates"], "failed_gates": r0["failed_gates"]}
        rows.append({"task": name, "plan": plan, "speed_factor": s, **r})
    return rows


def extra_smooth(ref, mm):
    ph0 = np.unwrap(ref.phi3_ref)
    if mm == 0:
        return ph0
    ds = np.linalg.norm(np.diff(ref.P, axis=0), axis=1)
    sig = mm / np.median(ds[1:])
    e = ph0 - ph0[0]; e[0] = 0.0
    pad = min(int(4 * sig) + 1, len(e) - 1)
    ext = np.r_[-e[1:pad + 1][::-1], e]
    return ph0[0] + gaussian_filter1d(ext, sig, mode="nearest")[pad:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plans").mkdir(exist_ok=True)
    summ, mj, abl, infos = [], [], [], {}
    for name in ("circle", "square", "ROBOT"):
        ref, i0, Qb = task(name)
        t0 = time.time()
        Qo, phi, info = EA.optimise(ref, SETTINGS)
        infos[name] = {**info, "seconds": round(time.time() - t0, 1)}
        summ += [summary_row(name, "baseline (closed form, planner phi3)", Qb, ref, i0),
                 summary_row(name, "execution-aware phi3", Qo, ref, i0)]
        mj += mujoco_rows(name, "baseline", Qb, ref, i0) + mujoco_rows(name, "execution-aware", Qo, ref, i0)
        for mm in (4, 8, 16, 32):
            Qs, ok = K.ik_given_phi3(ref.P, extra_smooth(ref, mm), ref.branch, ref.L)
            r = summary_row(name, f"baseline + {mm} mm extra smoothing", Qs, ref, i0)
            r["feasible"] = bool(ok.all() and K.within(Qs, ref.qmin_plan, ref.qmax_plan).all())
            abl.append(r)
        q = np.rad2deg(Qo)
        write_csv(OUT / "plans" / f"{name}_exec_aware_joints.csv", ["i", "t_s", "q1_deg", "q2_deg", "q3_deg", "phi3_deg"],
                  [[i, f"{ref.t[i]:.4f}", *[f"{v:.10f}" for v in q[i]], f"{np.rad2deg(phi[i]):.10f}"] for i in range(len(Qo))])
        print(f"{name}: optimised in {infos[name]['seconds']} s", flush=True)
    for rows, fn in ((summ, "pilot_summary.csv"), (mj, "pilot_mujoco.csv"), (abl, "ablation_extra_smoothing.csv")):
        cols = list(dict.fromkeys(k for r in rows for k in r))
        write_csv(OUT / fn, cols, [[r.get(c, "") for c in cols] for r in rows])
    jdump(OUT / "pilot_settings.json", {"settings": dataclasses.asdict(SETTINGS), "speed_factors_mujoco": SPEEDS, "optimiser_info": infos,
                                        "assumed": {"max_step_rate_hz": 341.33, "max_step_accel_hz_s": 1500.0, "backlash_sensitivity_deg": [0.25, 0.5, 1.0]},
                                        "evidence_class": "computational / simulated; limits are ASSUMED, nothing measured"})
    return summ, mj, abl


if __name__ == "__main__":
    main()
