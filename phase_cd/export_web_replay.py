"""export_web_replay.py -- data + model files for the in-browser MuJoCo (WebAssembly) replay page.

SIMULATION ONLY. The browser page re-runs the Phase D MuJoCo simulation: it loads the same CAD-derived MJCF (arm3r.xml, OBJ meshes,
surrogate servo gains written into the XML) and feeds the same step-event timeline (time, motor, +/-1 half-step) to the three position
actuators that mujoco_exec.run() uses. Nothing here is a physical recording or a hardware prediction.

Run:  python -m phase_cd.export_web_replay [out_dir] [--variant original|ik3r]      (default: dist/web_replay, original model)
      --variant ik3r exports the user's IK3R repository model (arm3r_ik3r.xml, STL meshes, its own servo values) and the results in phase_d_ik3r
Out:  <out>/arm3r.xml, <out>/meshes/*.obj, <out>/data/ref_path.bin, <out>/data/runs.json, <out>/data/<run>.bin
  <run>.bin   : uint32 E, uint32 0, float64[E] event times [s], int8[E] motor 0..2, int8[E] step direction (+1/-1)
  ref_path.bin: uint32 N, uint32 0, float64[N] t [s], float32[N] X [mm], float32[N] Y [mm]   (quadrant frame, Phase B reference path)
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import mujoco_exec as MX
from . import stepper as ST
from .common import PROJECT, RESULTS, load_ref

RUNS = [  # id, label, run key in solutions_all.npz / results folder, display colour (same as the results dashboard)
    ("analytic", "Analytic", "Analytic", "#257de0"),
    ("dls", "DLS (adaptive)", "DLS_adaptive", "#f47230"),
    ("pinv", "Pseudo-inverse", "Pseudoinverse", "#00b894"),
    ("nullspace", "Null-space", "NullSpace", "#f2a600"),
    ("ann", "ANN (seed 4)", "ANN_seed4", "#ee7fac"),
    ("annfabrik", "ANN+FABRIK (seed 4)", "ANN_FABRIK_seed4", "#008a17"),
]
MESHES = ["Link1", "Link2", "Link3_PenHolder", "Base_Ring", "Base_Lid", "motor_flange", "motor_gearbox", "motor_stator",
          "motor_connector_block", "motor_shaft_shoulder", "motor_output_shaft"]


def main(out, variant="original"):
    out = Path(out); (out / "data").mkdir(parents=True, exist_ok=True); (out / "meshes").mkdir(exist_ok=True)
    ref = load_ref(); cfg = ref.cfg
    sol = np.load(RESULTS / "phase_c" / "solutions_all.npz")
    rdir = RESULTS / ("phase_d" if variant == "original" else f"phase_d_{variant}")
    summ = pd.read_csv(rdir / "phase_d_summary.csv").set_index("run")
    hw = json.loads((rdir / "hardware_candidate_runs.json").read_text())
    exported = set(hw["runs"].values())
    delta = 2 * np.pi / cfg["stepper_sim"]["half_steps_per_rev"]
    ds = np.asarray(cfg["stepper"]["direction_sign"], float)
    sign = [float(s) for s in cfg["robot"]["mujoco_sign"]]

    # ---- servo gains exactly as mujoco_exec.load_model sets them (surrogate servo from the home-pose effective inertia)
    model, data, info = MX.load_model(cfg, variant=variant)
    kp, kv = info["kp_N_m_per_rad"], info["kv_N_m_s_per_rad"]

    # ---- model: arm3r.xml with the three position actuators carrying kp / kv and the integrator named in the config
    if variant == "original":
        xml = (PROJECT / "arm3r.xml").read_text()
        xml = xml.replace('<option timestep="0.001" gravity="0 0 -9.81"/>',
                          f'<option timestep="0.001" gravity="0 0 -9.81" integrator="{info["integrator"]}"/>')
        assert info["integrator"] in xml
        for i in range(3):
            pat = re.compile(rf'<position name="act_q{i + 1}" joint="q{i + 1}" kp="[^"]+"')
            assert pat.search(xml)
            xml = pat.sub(f'<position name="act_q{i + 1}" joint="q{i + 1}" kp="{kp[i]!r}" kv="{kv[i]!r}"', xml)
        (out / "arm3r.xml").write_text(xml)
        for m in MESHES:
            shutil.copy(PROJECT / "meshes" / f"{m}.obj", out / "meshes" / f"{m}.obj")
    else:                                              # the user's model: XML, STL meshes and servo values are used exactly as generated
        xml = (PROJECT / MX.MODEL_FILES[variant]).read_text()
        assert 'meshdir="meshes_ik3r"' in xml
        xml = xml.replace('meshdir="meshes_ik3r"', 'meshdir="meshes"')      # the page writes the meshes to /work/meshes; this is the only change to the XML
        (out / "arm3r.xml").write_text(xml)
        for f in sorted((PROJECT / "meshes_ik3r").glob("*.stl")):
            shutil.copy(f, out / "meshes" / f.name)

    # ---- reference path
    N = len(ref.t)
    with open(out / "data" / "ref_path.bin", "wb") as f:
        f.write(np.array([N, 0], np.uint32).tobytes()); f.write(ref.t.astype("<f8").tobytes())
        f.write(ref.P[:, 0].astype("<f4").tobytes()); f.write(ref.P[:, 1].astype("<f4").tobytes())

    # ---- per-run step-event timelines
    runs = []
    for rid, label, key, colour in RUNS:
        plan = ST.make_plan(sol[key], ref, cfg)
        # the browser reconstructs the joint targets from the event stream: q = q_home + direction_sign * count * delta
        n = np.zeros(3, np.int64); worst = 0.0
        for e in range(len(plan.ev_t)):
            n[plan.ev_m[e]] += plan.ev_d[e]
            q_js = ref.q_home + ds * n * delta
            worst = max(worst, float(np.abs(q_js - plan.ev_q[e]).max()))
        assert worst < 1e-12, f"{key}: event decode differs from the plan by {worst}"
        E = len(plan.ev_t)
        with open(out / "data" / f"{rid}.bin", "wb") as f:
            f.write(np.array([E, 0], np.uint32).tobytes()); f.write(plan.ev_t.astype("<f8").tobytes())
            f.write(plan.ev_m.astype(np.int8).tobytes()); f.write(plan.ev_d.astype(np.int8).tobytes())
        r = summ.loc[key]
        runs.append({"id": rid, "label": label, "key": key, "colour": colour, "events": int(E), "file": f"data/{rid}.bin",
                     "total_half_steps": int(r["total_steps"]), "mujoco_waypoint_rms_mm": float(r["mujoco_waypoint_rms_error_mm"]),
                     "mujoco_waypoint_max_mm": float(r["mujoco_waypoint_max_error_mm"]),
                     "mujoco_joint_limit_violations": int(r["mujoco_joint_limit_violations"]),
                     "passes_all_simulation_safety_gates": bool(r["passes_all_simulation_safety_gates"]),
                     "failed_gates": "" if pd.isna(r["failed_gates"]) else str(r["failed_gates"]),
                     "exported_to_arduino": bool(key in exported and r["passes_all_simulation_safety_gates"])})
        print(f"  {rid:10s} {key:18s} events {E}  decode check {worst:.1e}")
    note = {"original": "Model: first Phase D MuJoCo model (CAD OBJ package) with an assumed stiff surrogate servo (natural frequency 300 rad/s, critical damping).",
            "ik3r": "Model: your IK3R repository MuJoCo model (STL meshes, CAD masses and inertias, stack heights 41/+9/+9 mm, joint damping 2.0, armature 0.01, position servo kp 300 N m/rad). "
                    "Joint ranges are this project's operating limits and the pen is at the calibrated 57.5 mm (your CAD pen bore is at 60 mm). The servo values are the repository's modelling choice, not measurements of the 28BYJ-48."}[variant]
    meta = {"basis": "SIMULATION ONLY: step-command model + MuJoCo with assumed servo values; not measured, not hardware validation",
            "model_variant": variant, "model_note": note,
            "mujoco_sign": sign, "home_deg": [float(x) for x in np.rad2deg(ref.q_home)], "delta_rad_per_half_step": float(delta),
            "direction_sign": [float(x) for x in ds], "half_steps_per_rev": int(cfg["stepper_sim"]["half_steps_per_rev"]),
            "limits_deg": [[float(a), float(b)] for a, b in zip(np.rad2deg(ref.qmin), np.rad2deg(ref.qmax))],
            "planning_limits_deg": [[float(a), float(b)] for a, b in zip(np.rad2deg(ref.qmin_plan), np.rad2deg(ref.qmax_plan))],
            "timestep_s": float(model.opt.timestep), "tail_s": 0.4, "t_end_s": float(ref.t[-1]), "n_waypoints": int(N),
            "servo": {"natural_freq_rad_s": info["natural_freq_rad_s"], "damping_ratio": info["damping_ratio"], "kp": kp, "kv": kv,
                      "integrator": info["integrator"]},
            "python_mujoco_version": info["mujoco_version"], "runs": runs}
    (out / "data" / "runs.json").write_text(json.dumps(meta, indent=1))
    print("written to", out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    var = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "original"
    if "--variant" in sys.argv: args = [a for a in args if a != var]
    main(args[0] if args else PROJECT / "dist" / ("web_replay" if var == "original" else f"web_replay_{var}"), var)
