"""test_step1_consistency.py -- checks that MuJoCo (arm3r.xml) and arm_model.py agree.

Checks:
  1. joint ranges in the XML equal the limits in robot_config.yaml
  2. pen-tip position: MuJoCo site vs Python FK, for 10 000 random configurations inside the limits
  3. tool angle: MuJoCo link-3 orientation vs q1 + q2 + q3

Run:  python make_mujoco_model.py
      python test_step1_consistency.py
"""
from pathlib import Path

import mujoco
import numpy as np

from arm_model import Arm3R

XML = Path(__file__).with_name("arm3r.xml")


def main(n=10_000, seed=0):
    arm = Arm3R()
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pen_tip")
    site_tool = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool0_cad")
    body3 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link3")

    # 1. joint ranges (symmetric, so the sign mapping does not change them)
    rng_xml = model.jnt_range.copy()                          # rad
    rng_cfg = np.stack([arm.q_min, arm.q_max], axis=1)
    print("max joint-range mismatch (deg):", np.abs(np.rad2deg(rng_xml - rng_cfg)).max())

    # 2 + 3. random configurations inside the limits
    rng = np.random.default_rng(seed)
    q = rng.uniform(arm.q_min, arm.q_max, size=(n, 3))
    p_py, th_py = arm.fk(q)
    p_mj = np.empty((n, 2))
    t_mj = np.empty((n, 2))
    th_mj = np.empty(n)
    for k in range(n):
        data.qpos[:] = arm.mujoco_sign * q[k]                 # q_mujoco = -q (MuJoCo y left, z up)
        mujoco.mj_kinematics(model, data)
        flip = np.array([1.0, -1.0])                         # y_python = -y_mujoco
        p_mj[k] = flip * data.site_xpos[site][:2] * 1000.0   # m -> mm
        t_mj[k] = flip * data.site_xpos[site_tool][:2] * 1000.0
        R = data.xmat[body3].reshape(3, 3)
        th_mj[k] = -np.arctan2(R[1, 0], R[0, 0])
    dp = np.linalg.norm(p_mj - p_py, axis=1)
    dth = np.abs(np.angle(np.exp(1j * (th_mj - th_py))))
    dt = np.linalg.norm(t_mj - arm.fk_tool(q)[0], axis=1)
    print(f"CAD tool-frame mismatch (mm):             max {dt.max():.3e}")
    print(f"pen-tip mismatch over {n} configs (mm):  max {dp.max():.3e}   mean {dp.mean():.3e}")
    print(f"tool-angle mismatch (deg):                max {np.rad2deg(dth.max()):.3e}")

    # reference and home configurations
    for name, qq in (("reference (0,0,0)", np.zeros(3)), ("home", arm.q_home)):
        data.qpos[:] = arm.mujoco_sign * qq
        mujoco.mj_kinematics(model, data)
        print(f"{name:18s} MuJoCo qpos {np.round(np.rad2deg(data.qpos), 1)} deg; pen tip MuJoCo world "
              f"{np.round(data.site_xpos[site][:2] * 1000, 3)} mm (y left) = Python {np.round(arm.fk(qq)[0][0], 3)} mm (y right)")

    ok = dp.max() < 1e-6 and dt.max() < 1e-6 and np.rad2deg(dth.max()) < 1e-6 and np.abs(rng_xml - rng_cfg).max() < 1e-9
    print("STEP 1 CONSISTENCY:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    main()
