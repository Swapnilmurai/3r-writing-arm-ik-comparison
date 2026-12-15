"""make_mujoco_model.py -- writes arm3r.xml from robot_config.yaml, so the MuJoCo model
always uses the same link lengths, joint limits and conventions as the Python kinematics.

Version 1b: if the CAD meshes folder exists (robot_config.yaml -> mujoco.meshes_dir), the printed parts,
base and motor envelopes are shown with the supplied meshes and the CAD assembly heights; otherwise
plain boxes are used. Kinematics (joint positions, pen-tip site) come only from the config in both cases.

Run:  python make_mujoco_model.py      (creates arm3r.xml next to this file)
"""
from pathlib import Path

import numpy as np

from arm_model import Arm3R

HERE = Path(__file__).parent
OUT_PATH = HERE / "arm3r.xml"
MOTOR_PARTS = ["motor_flange", "motor_gearbox", "motor_stator", "motor_connector_block",
               "motor_shaft_shoulder", "motor_output_shaft"]
MOTOR_RGBA = ["0.58 0.60 0.63 1", "0.13 0.30 0.52 1", "0.63 0.66 0.69 1",
              "0.13 0.28 0.47 1", "0.55 0.57 0.60 1", "0.78 0.79 0.81 1"]
LINK_MESH = ["Link1", "Link2", "Link3_PenHolder"]
LINK_RGBA = ["0.18 0.47 0.68 1", "0.16 0.56 0.61 1", "0.84 0.60 0.25 1"]


def f(v):
    return f"{v:.6f}"


def box_inertia(mass, length, width, height):
    return [mass * (width**2 + height**2) / 12, mass * (length**2 + height**2) / 12,
            mass * (length**2 + width**2) / 12]


def build_xml(arm: Arm3R) -> str:
    m, a = arm.cfg["mujoco"], arm.cfg["assembly"]
    L = arm.L_tool / 1000.0                              # CAD chain, MuJoCo works in metres
    pen = arm.L[2] / 1000.0                              # pen-tip offset on link 3 (provisional 57.5 mm)
    lo, hi = np.rad2deg(arm.q_min), np.rad2deg(arm.q_max)
    mesh_dir = HERE / m.get("meshes_dir", "meshes")
    use_mesh = all((mesh_dir / f"{n}.obj").exists() for n in LINK_MESH + ["Base_Ring", "Base_Lid"] + MOTOR_PARTS)
    z1, dz, drop = a["joint1_z_mm"] / 1000, a["link_step_z_mm"] / 1000, a["pen_drop_mm"] / 1000
    pen_r = a["pen_diameter_mm"] / 2000
    mass = a["link_mass_kg"]

    def motor_visuals(prefix, x, y, z):
        """Motor envelope hanging below its carrier plate; (x, y, z) = flange face centre in the body frame."""
        if not use_mesh:
            return (f'\n{prefix}<geom type="cylinder" pos="{f(x)} {f(y)} {f(z - 0.0175)}" size="0.014 0.0175" '
                    f'rgba="0.13 0.30 0.52 1" mass="0"/>')
        return "".join(f'\n{prefix}<geom type="mesh" mesh="{n}" pos="{f(x)} {f(y)} {f(z)}" rgba="{c}" mass="0"/>'
                       for n, c in zip(MOTOR_PARTS, MOTOR_RGBA))

    def link_geom(i, length):
        if use_mesh:
            return f'<geom name="link{i}_geom" type="mesh" mesh="{LINK_MESH[i-1]}" rgba="{LINK_RGBA[i-1]}" mass="0"/>'
        w, t = m["link_width_mm"] / 2000, m["link_thickness_mm"] / 2000
        return (f'<geom name="link{i}_geom" type="box" pos="{f(length/2)} 0 0" size="{f(length/2)} {f(w)} {f(t)}" '
                f'rgba="{LINK_RGBA[i-1]}" mass="0"/>')

    def inertial(i, length):
        I = box_inertia(mass[i-1], length, 0.048, 0.008)
        return (f'<inertial pos="{f(length/2)} 0 0.004" mass="{mass[i-1]}" '
                f'diaginertia="{I[0]:.3e} {I[1]:.3e} {I[2]:.3e}"/>')

    def joint(i):
        return f'<joint name="q{i}" type="hinge" axis="0 0 1" range="{lo[i-1]:.6f} {hi[i-1]:.6f}"/>'

    ind = "      "
    body = f"""
    <body name="link1" pos="0 0 {f(z1)}">
      {joint(1)}
      {inertial(1, L[0])}
      {link_geom(1, L[0])}{motor_visuals(ind, L[0], 0, 0)}
      <body name="link2" pos="{f(L[0])} 0 {f(dz)}">
        {joint(2)}
        {inertial(2, L[1])}
        {link_geom(2, L[1])}{motor_visuals(ind + '  ', L[1], 0, 0)}
        <body name="link3" pos="{f(L[1])} 0 {f(dz)}">
          {joint(3)}
          {inertial(3, L[2])}
          {link_geom(3, L[2])}
          <geom name="pen" type="cylinder" fromto="{f(pen)} 0 0.022 {f(pen)} 0 {f(-drop)}" size="{f(pen_r)}"
                rgba="0.08 0.08 0.09 1" mass="0"/>
          <site name="pen_tip" pos="{f(pen)} 0 {f(-drop)}" size="0.003" rgba="0.9 0.1 0.1 1"/>
          <site name="tool0_cad" pos="{f(L[2])} 0 0" size="0.002" rgba="0.1 0.4 0.9 1"/>
        </body>
      </body>
    </body>"""

    assets = ""
    base = ('<geom type="cylinder" pos="0 0 0.0215" size="0.07 0.0215" rgba="0.34 0.39 0.45 1" mass="0"/>')
    if use_mesh:
        names = LINK_MESH + ["Base_Ring", "Base_Lid"] + MOTOR_PARTS
        assets = "\n  <asset>\n" + "\n".join(
            f'    <mesh name="{n}" file="{n}.obj" scale="0.001 0.001 0.001"/>' for n in names) + "\n  </asset>"
        base = ('<geom type="mesh" mesh="Base_Ring" rgba="0.34 0.39 0.45 1" mass="0"/>\n'
                '    <geom type="mesh" mesh="Base_Lid" pos="0 0 0.036" rgba="0.49 0.55 0.61 1" mass="0"/>')
    base += motor_visuals("    ", 0, 0, 0.036)

    actuators = "\n".join(
        f'    <position name="act_q{i}" joint="q{i}" kp="{m["actuator_kp"]}" '
        f'ctrlrange="{np.deg2rad(lo[i-1]):.6f} {np.deg2rad(hi[i-1]):.6f}"/>'
        for i in (1, 2, 3))

    meshdir = f' meshdir="{m.get("meshes_dir", "meshes")}"' if use_mesh else ""
    return f"""<mujoco model="{arm.cfg['robot']['name']}">
  <!-- GENERATED by make_mujoco_model.py from robot_config.yaml. Do not edit by hand. -->
  <compiler angle="degree" autolimits="true"{meshdir}/>
  <option timestep="{m['timestep_s']}" gravity="0 0 -9.81"/>
  <default>
    <joint damping="{m['joint_damping']}" armature="{m['joint_armature']}"/>
    <geom contype="0" conaffinity="0"/>
  </default>
  <visual><global offwidth="1280" offheight="960"/></visual>{assets}
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1"/>
    <geom name="paper" type="box" pos="0.05 0.105 -0.001" size="0.15 0.185 0.001" rgba="0.97 0.97 0.95 1"/>
    {base}{body}
  </worldbody>
  <actuator>
{actuators}
  </actuator>
</mujoco>
"""


if __name__ == "__main__":
    arm = Arm3R()
    OUT_PATH.write_text(build_xml(arm), encoding="utf-8")
    print(f"wrote {OUT_PATH.name}  (CAD links {arm.L_tool} mm, pen tip {arm.L[2]} mm, limits {arm.q_min_deg} .. {arm.q_max_deg} deg)")
