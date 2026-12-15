"""compare_models.py -- original Phase D MuJoCo model vs the user's IK3R repository model (SIMULATED results, nothing measured).

Reads results/phase_cd/phase_d/phase_d_summary.csv (original model, never modified) and results/phase_cd/phase_d_ik3r/phase_d_summary.csv
(IK3R model) and writes results/phase_cd/phase_d_ik3r/comparison_vs_original_model.csv plus model_parameter_differences.csv.
Run:  python -m phase_cd.compare_models
"""
import json
import mujoco
import numpy as np
import pandas as pd

from .common import PROJECT, RESULTS

A = pd.read_csv(RESULTS / "phase_d" / "phase_d_summary.csv").set_index("run")
B = pd.read_csv(RESULTS / "phase_d_ik3r" / "phase_d_summary.csv").set_index("run")
cols = {"mujoco_waypoint_rms_error_mm": "wp_rms_mm", "mujoco_waypoint_max_error_mm": "wp_max_mm", "mujoco_log_rms_error_mm": "log_rms_mm",
        "mujoco_log_max_error_mm": "log_max_mm", "max_servo_following_error_deg": "servo_follow_deg"}
rows = []
for run in A.index:
    r = {"run": run, "method": A.loc[run, "method"]}
    for c, n in cols.items():
        r[f"{n}_original_model"] = A.loc[run, c]; r[f"{n}_ik3r_model"] = B.loc[run, c]; r[f"{n}_change"] = B.loc[run, c] - A.loc[run, c]
    r["gates_original_model"] = "PASS" if A.loc[run, "passes_all_simulation_safety_gates"] else "FAIL"
    r["gates_ik3r_model"] = "PASS" if B.loc[run, "passes_all_simulation_safety_gates"] else "FAIL"
    r["failed_gates_original"] = A.loc[run, "failed_gates"] if isinstance(A.loc[run, "failed_gates"], str) else ""
    r["failed_gates_ik3r"] = B.loc[run, "failed_gates"] if isinstance(B.loc[run, "failed_gates"], str) else ""
    r["basis"] = "SIMULATED (MuJoCo, assumed servo values); not measured"
    rows.append(r)
pd.DataFrame(rows).round(5).to_csv(RESULTS / "phase_d_ik3r" / "comparison_vs_original_model.csv", index=False)

# parameter-level differences read from the two compiled models
def info(path):
    m = mujoco.MjModel.from_xml_path(str(PROJECT / path)); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    b = [m.body(n).id for n in ("link1", "link2", "link3")] if "ik3r" not in path else [m.body(n).id for n in ("link1", "link2", "link3")]
    base = 1
    return {"mass_base_kg": float(m.body_mass[base]) if m.body_mass[base] > 0 else 0.0,
            "mass_link_kg": [float(m.body_mass[i]) for i in b],
            "link_z_offset_mm": [float(m.body_pos[i][2] * 1000) for i in b],
            "joint_range_deg": np.rad2deg(m.jnt_range).round(2).tolist(),
            "joint_damping": m.dof_damping.tolist(), "joint_armature": m.dof_armature.tolist(), "n_mesh": int(m.nmesh),
            "n_mesh_triangles": int(m.mesh_facenum.sum()), "timestep_s": float(m.opt.timestep)}
o, k = info("arm3r.xml"), info("arm3r_ik3r.xml")
json.dump({"original_model": o, "ik3r_model": k}, open(RESULTS / "phase_d_ik3r" / "model_parameter_differences.json", "w"), indent=1)
print(json.dumps({"original_model": o, "ik3r_model": k}, indent=1))
d = pd.DataFrame(rows)
print(d[["run", "wp_rms_mm_original_model", "wp_rms_mm_ik3r_model", "wp_max_mm_original_model", "wp_max_mm_ik3r_model", "gates_original_model", "gates_ik3r_model"]].round(3).to_string())


# ---- three-model table: original (22 Nov CAD package) | IK3R repository model | lalitkumar790/3R-manipulator scene.xml
C = pd.read_csv(RESULTS / "phase_d_lalit" / "phase_d_summary.csv").set_index("run")
rows3 = []
for run in A.index:
    r = {"run": run, "method": A.loc[run, "method"]}
    for tag, T in (("original", A), ("ik3r", B), ("lalit", C)):
        for c, n in cols.items():
            r[f"{n}_{tag}"] = T.loc[run, c]
        r[f"gates_{tag}"] = "PASS" if T.loc[run, "passes_all_simulation_safety_gates"] else "FAIL"
    r["torque_saturated_fraction_lalit"] = C.loc[run, "torque_saturated_fraction_max_joint"]
    r["peak_torque_mNm_j1_j2_j3_lalit"] = "/".join(f"{C.loc[run, f'peak_actuator_torque_mNm_j{j}']:.2f}" for j in (1, 2, 3))
    r["gate_outcome_identical_across_models"] = bool(r["gates_original"] == r["gates_ik3r"] == r["gates_lalit"])
    r["basis"] = "SIMULATED (MuJoCo, assumed servo values, free-air motion: no pen-paper contact force); not measured"
    rows3.append(r)
pd.DataFrame(rows3).round(5).to_csv(RESULTS / "phase_d_lalit" / "comparison_three_models.csv", index=False)

def info3(path, variant):
    m = mujoco.MjModel.from_xml_path(str(PROJECT / path)); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    j = [0, 1, 2]                                       # the three revolute joints come first in every model (the original names them q1..q3)
    ids = [m.body(n).id for n in ("link1", "link2", "link3")]
    sub = lambda i: float(m.body_subtreemass[i])
    out = {"file": path, "timestep_s": float(m.opt.timestep), "moving_mass_kg_from_link1": sub(ids[0]),
           "subtree_mass_kg_link1_link2_link3": [sub(i) for i in ids],
           "joint_range_deg": np.rad2deg(m.jnt_range[j]).round(2).tolist(), "joint_damping_N_m_s_rad": m.dof_damping[:3].tolist(),
           "joint_armature_kg_m2": m.dof_armature[:3].tolist(), "actuator_kp_N_m_rad": m.actuator_gainprm[:3, 0].tolist(),
           "actuator_force_limit_N_m": (m.actuator_forcerange[:3, 1].tolist() if bool(m.actuator_forcelimited[:3].all()) else None),
           "n_mesh_triangles": int(m.mesh_facenum.sum()), "dofs": int(m.nv)}
    return out
three = {"original_model": info3("arm3r.xml", "original"), "ik3r_model": info3("arm3r_ik3r.xml", "ik3r"), "lalit_model": info3("arm3r_lalit.xml", "lalit")}
json.dump(three, open(RESULTS / "phase_d_lalit" / "model_parameter_differences_three_models.json", "w"), indent=1)
d3 = pd.DataFrame(rows3)
print(d3[["run", "wp_rms_mm_original", "wp_rms_mm_ik3r", "wp_rms_mm_lalit", "wp_max_mm_lalit", "servo_follow_deg_lalit", "gates_original", "gates_ik3r", "gates_lalit", "torque_saturated_fraction_lalit", "peak_torque_mNm_j1_j2_j3_lalit"]].round(3).to_string())
print("gate outcome identical across the three models for", int(d3.gate_outcome_identical_across_models.sum()), "of", len(d3), "runs")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("moving_mass_kg_from_link1", "actuator_kp_N_m_rad", "actuator_force_limit_N_m", "joint_damping_N_m_s_rad", "joint_armature_kg_m2", "timestep_s")} for k, v in three.items()}, indent=1))
