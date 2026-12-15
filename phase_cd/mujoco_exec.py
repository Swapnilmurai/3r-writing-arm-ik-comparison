"""mujoco_exec.py -- Phase D, layer 2: execute a step plan through the CAD-derived MuJoCo model (arm3r.xml).

WHAT THIS IS: the stepped joint targets (piecewise constant, one half-step at a time, backlash applied if configured) are
fed to the model's three POSITION ACTUATORS; MuJoCo integrates the multibody dynamics (CAD masses/inertias, joint damping,
armature) and the pen-tip site gives the simulated pen position.
WHAT THIS IS NOT: a model of the 28BYJ-48. The XML has position actuators, not stepper physics. Their stiffness is an
ASSUMED surrogate (config stepper_sim.mujoco.surrogate_servo): stiff on purpose (natural frequency 300 rad/s, critical
damping, set from the effective joint inertia at the home pose) so that the servo adds no artificial lag to the open-loop
steps. No torque limit, no friction/detent, no missed steps, no load: results are NOT a prediction of the hardware.
Frames: MuJoCo world x = Y, y = -X, hinge q_mujoco = -q (config robot.mujoco_sign); logs are converted back to the quadrant frame.
"""
import time
from pathlib import Path

import mujoco
import numpy as np

from .common import PROJECT, K, Ref
from .stepper import StepPlan, joint_timeline


MODEL_FILES = {"original": "arm3r.xml",            # first Phase D model (CAD OBJ package of 22 Nov, surrogate servo set from the effective inertia)
               "ik3r": "arm3r_ik3r.xml",          # the user's IK3R repository model (STL, CAD masses/inertias, kp 300, damping 2, armature 0.01)
               "lalit": "arm3r_lalit.xml"}        # the user's lalitkumar790/3R-manipulator scene.xml (capsules, CAD masses + motor/pen masses, kp 0.7/0.5/0.3, torque limit +-34.3 mN m)
USER_SERVO_VARIANTS = ("ik3r", "lalit")           # models whose servo values are the user's own, taken from their XML unchanged


def load_model(cfg, servo_freq=None, damping_ratio=None, raw_config_servo=False, variant="original"):
    model = mujoco.MjModel.from_xml_path(str(PROJECT / MODEL_FILES[variant]))
    sv = cfg["stepper_sim"]["mujoco"]["surrogate_servo"]
    model.opt.integrator = {"implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST, "euler": mujoco.mjtIntegrator.mjINT_EULER}[sv["integrator"]]
    data = mujoco.MjData(model)
    sign = np.asarray(cfg["robot"]["mujoco_sign"], float)
    q_home = np.deg2rad(cfg["robot"]["home_pose_deg"])
    data.qpos[:3] = sign * q_home
    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv))
    try:
        mujoco.mj_fullM(model, data, M)                    # MuJoCo >= 4
    except TypeError:
        mujoco.mj_fullM(model, M, data.qM)                 # MuJoCo 3.x
    inertia = np.diag(M)[:3].copy()
    if variant in USER_SERVO_VARIANTS:                                  # the user's own servo values, taken from their XML unchanged
        kp = np.asarray(model.actuator_gainprm[:3, 0], float).copy(); kv = np.zeros(3)
        damp = np.asarray(model.dof_damping, float)[:3].copy()
        w = np.sqrt(kp / inertia); z = damp / (2 * np.sqrt(kp * inertia))
        frng = np.asarray(model.actuator_forcerange[:3], float)
        limited = bool(np.asarray(model.actuator_forcelimited[:3]).all())
        info = {"model": MODEL_FILES[variant], "servo_model": {"ik3r": "IK3R repository servo", "lalit": "lalitkumar790/3R-manipulator scene.xml servo"}[variant] + " (position actuator kp, joint damping, armature) -- the user's values, a modelling choice, not a 28BYJ-48 measurement",
                "actuator_force_limit_N_m": (frng[:, 1].tolist() if limited else None),
                "effective_inertia_home_kg_m2": inertia.tolist(), "kp_N_m_per_rad": kp.tolist(), "kv_N_m_s_per_rad": kv.tolist(),
                "natural_freq_rad_s": w.tolist(), "damping_ratio": z.tolist(), "integrator": "implicitfast (in the XML)",
                "timestep_s": float(model.opt.timestep), "joint_passive_damping": damp.tolist(), "armature": np.asarray(model.dof_armature, float)[:3].tolist(),
                "mujoco_version": mujoco.__version__}
        return model, data, info
    if raw_config_servo:                                   # the unmodified config model: kp = mujoco.actuator_kp, no extra damping
        kp = np.full(3, cfg["mujoco"]["actuator_kp"], float); kv = np.zeros(3); w = np.sqrt(kp / inertia); z = 0.0
    else:
        w = float(sv["natural_freq_rad_s"] if servo_freq is None else servo_freq)
        z = float(sv["damping_ratio"] if damping_ratio is None else damping_ratio)
        kp, kv = inertia * w ** 2, 2 * z * inertia * w
    for i in range(3):
        model.actuator_gainprm[i, 0] = kp[i]
        model.actuator_biasprm[i, 1] = -kp[i]
        model.actuator_biasprm[i, 2] = -kv[i]
    info = {"model": MODEL_FILES[variant], "effective_inertia_home_kg_m2": inertia.tolist(), "kp_N_m_per_rad": np.asarray(kp).tolist(), "kv_N_m_s_per_rad": np.asarray(kv).tolist(),
            "natural_freq_rad_s": np.asarray(w).tolist(), "damping_ratio": z, "integrator": sv["integrator"],
            "timestep_s": float(model.opt.timestep), "joint_passive_damping": float(cfg["mujoco"]["joint_damping"]),
            "armature": float(cfg["mujoco"]["joint_armature"]), "mujoco_version": mujoco.__version__}
    return model, data, info


def configure_environment(model, data, env):
    """Optional ASSUMED environment for the friction / speed sensitivity study (record model 'lalit' only). None of these values is measured.
    env keys (all optional):
      joint_frictionloss_mNm : float or 3 floats, Coulomb (dry) friction torque of each joint [mN m] -> dof_frictionloss
      pen_mu                 : Coulomb friction coefficient between the pen tip and the paper (None = no pen-paper contact, the baseline)
      pen_normal_N           : assumed NET normal force of the pen on the paper [N]; the pen_lift servo is set so that
                               servo force + pen weight = pen_normal_N at rest
      timestep_s             : MuJoCo timestep override [s]
    Returns a dict with the derived settings."""
    out = {}
    if env.get("timestep_s"):
        model.opt.timestep = float(env["timestep_s"])
    if env.get("joint_damping_scale"):                                                  # diagnostic only: scale the three joint viscous dampings
        model.dof_damping[:3] *= float(env["joint_damping_scale"]); out["joint_damping_scale"] = float(env["joint_damping_scale"])
    if env.get("servo_kp_scale"):                                                       # diagnostic only: scale the three servo stiffnesses
        for i in range(3):
            model.actuator_gainprm[i, 0] *= float(env["servo_kp_scale"]); model.actuator_biasprm[i, 1] *= float(env["servo_kp_scale"])
        out["servo_kp_scale"] = float(env["servo_kp_scale"])
    fl = env.get("joint_frictionloss_mNm")
    if fl is not None:
        fl = np.broadcast_to(np.asarray(fl, float), (3,)).copy()
        model.dof_frictionloss[:3] = fl * 1e-3
        out["joint_frictionloss_mNm"] = fl.tolist()
    mu = env.get("pen_mu")
    if mu is not None:
        g_pen = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pen_contact")
        g_desk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "desk")           # plane at z = 0 = the paper surface (the paper box itself has contype 0)
        j_lift = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pen_lift")
        a_lift = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "pen_servo")
        if env.get("contact_margin_m"):                                                 # detection margin = gap: forces still act only on penetration; avoids 1-step contact dropouts
            model.geom_margin[g_pen] = float(env["contact_margin_m"]); model.geom_gap[g_pen] = float(env["contact_margin_m"])
        for g in (g_pen, g_desk):
            model.geom_friction[g, 0] = float(mu)                                       # sliding; torsional / rolling keep their defaults
        # the slide is allowed 4 mm below its baseline lower limit so that the tip can actually reach the paper surface
        qa = model.jnt_qposadr[j_lift]
        model.jnt_range[j_lift, 0] = -0.004
        model.actuator_ctrlrange[a_lift, 0] = -0.004
        data.qpos[qa] = 0.0; mujoco.mj_forward(model, data)
        zc = -(data.geom_xpos[g_pen, 2] - model.geom_size[g_pen, 0])                    # slide value at which the sphere just touches z = 0
        m_pen = float(model.body_mass[model.jnt_bodyid[j_lift]])
        w = m_pen * 9.81
        kp = float(model.actuator_gainprm[a_lift, 0])
        FN = float(env.get("pen_normal_N", 0.1))
        data.ctrl[a_lift] = zc + (w - FN) / kp                                           # F_servo = w - F_N (upward) at z = zc
        data.qpos[qa] = zc
        out.update({"pen_mu": float(mu), "pen_normal_N_target": FN, "pen_weight_N": w, "pen_servo_ctrl_m": float(data.ctrl[a_lift]), "slide_contact_pos_m": float(zc)})
        out["_g_pen"] = g_pen; out["_qa_lift"] = int(qa)
    return out


def run(plan: StepPlan, ref: Ref, cfg: dict, servo_freq=None, with_backlash=True, tail_s=0.4, raw_config_servo=False, log_stride=1, variant="original", env=None, settle_s=0.5):
    model, data, info = load_model(cfg, servo_freq, raw_config_servo=raw_config_servo, variant=variant)
    sign = np.asarray(cfg["robot"]["mujoco_sign"], float)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pen_tip")
    tt, qq = joint_timeline(plan, ref, with_backlash)
    extra = model.nq - 3                                   # lalit model: a 4th DOF, the virtual pen-lift slide, held at 0 (its lower limit)
    data.qpos[:] = 0.0; data.qpos[:3] = sign * ref.q_home; data.qvel[:] = 0; data.ctrl[:] = 0.0; data.ctrl[:3] = sign * ref.q_home
    mujoco.mj_forward(model, data)
    env_info = configure_environment(model, data, env) if env else {}
    dt = float(model.opt.timestep)
    n_steps = int(np.ceil((ref.t[-1] + tail_s) / dt)) + 1
    g_pen = env_info.pop("_g_pen", None); qa_lift = env_info.pop("_qa_lift", None)
    cstat = {"n": 0, "fn_sum": 0.0, "ft_sum": 0.0, "fn_min": np.inf, "lost": 0, "ft_max": 0.0}
    if g_pen is not None and settle_s > 0:                 # let the pen settle onto the paper with the arm held at home; time restarts at 0
        for _ in range(int(round(settle_s / dt))):
            mujoco.mj_step(model, data)
        data.time = 0.0
    mujoco.mj_forward(model, data)
    flim = np.asarray(model.actuator_forcerange[:3, 1], float) if bool(np.asarray(model.actuator_forcelimited[:3]).all()) else None
    tau_max = np.zeros(3); n_sat = np.zeros(3, int); n_logged = 0
    nlog = (n_steps + log_stride - 1) // log_stride
    t_log = np.zeros(nlog); q_log = np.zeros((nlog, 3)); p_log = np.zeros((nlog, 2)); tgt_log = np.zeros((nlog, 3))
    fn_log = np.zeros(nlog); ft_log = np.zeros(nlog)
    j = 0; li = 0
    t0 = time.perf_counter()
    for i in range(n_steps):
        ti = i * dt
        while j + 1 < len(tt) and tt[j + 1] <= ti:
            j += 1
        data.ctrl[:3] = sign * qq[j]
        mujoco.mj_step(model, data)
        if flim is not None:
            f = np.abs(data.actuator_force[:3]); tau_max = np.maximum(tau_max, f); n_sat += (f >= 0.999 * flim); n_logged += 1
        if i % log_stride == 0:
            mujoco.mj_kinematics(model, data)                  # site_xpos must belong to the NEW qpos (mj_step leaves it one step behind)
            t_log[li] = data.time
            q_log[li] = sign * data.qpos[:3]
            w = data.site_xpos[site]
            p_log[li] = (-w[1] * 1000.0, w[0] * 1000.0)       # world (x, y) m -> quadrant (X = -y, Y = x) mm
            tgt_log[li] = qq[j]
            li += 1
            if g_pen is not None and ti <= ref.t[-1]:         # pen-paper contact statistics over the planned motion (logged samples only)
                fn = ft = 0.0
                for c in range(data.ncon):
                    cc = data.contact[c]
                    if cc.geom1 == g_pen or cc.geom2 == g_pen:
                        fr6 = np.zeros(6); mujoco.mj_contactForce(model, data, c, fr6)
                        fn += fr6[0]; ft += float(np.hypot(fr6[1], fr6[2]))
                fn_log[li - 1] = fn; ft_log[li - 1] = ft
                cstat["n"] += 1; cstat["fn_sum"] += fn; cstat["ft_sum"] += ft; cstat["fn_min"] = min(cstat["fn_min"], fn)
                cstat["ft_max"] = max(cstat["ft_max"], ft); cstat["lost"] += int(fn < 0.2 * env_info["pen_normal_N_target"])
    info["wall_seconds"] = time.perf_counter() - t0
    if env_info:
        info["environment_assumed"] = env_info
        if cstat["n"]:
            info["pen_contact"] = {"mean_normal_N": cstat["fn_sum"] / cstat["n"], "min_normal_N": float(cstat["fn_min"]),
                                   "mean_tangential_N": cstat["ft_sum"] / cstat["n"], "max_tangential_N": cstat["ft_max"],
                                   "fraction_samples_contact_lost": cstat["lost"] / cstat["n"], "samples": cstat["n"]}
    info["mujoco_steps"] = n_steps
    if flim is not None:                                   # how often the assumed torque limit is the binding constraint (a model output, not a measurement)
        info["torque_limit_N_m"] = flim.tolist(); info["peak_actuator_torque_N_m"] = tau_max.tolist()
        info["torque_saturated_fraction_per_joint"] = (n_sat / max(n_logged, 1)).tolist()
    out = {"t": t_log[:li], "q": q_log[:li], "pen": p_log[:li], "q_target": tgt_log[:li], "info": info}
    if g_pen is not None:
        out["contact_fn"] = fn_log[:li]; out["contact_ft"] = ft_log[:li]
    return out


def analyse(log, ref: Ref):
    """Checks on the MuJoCo log: every logged sample (1 kHz) and every waypoint time."""
    t, q, pen = log["t"], log["q"], log["pen"]
    Pd = np.stack([np.interp(t, ref.t, ref.P[:, 0]), np.interp(t, ref.t, ref.P[:, 1])], axis=1)
    active = t <= ref.t[-1]
    err = np.linalg.norm(pen - Pd, axis=1)
    pk = np.stack([np.interp(ref.t, t, pen[:, 0]), np.interp(ref.t, t, pen[:, 1])], axis=1)
    ek = np.linalg.norm(pk - ref.P, axis=1)
    s1, s2 = K.singular_values(K.jacobian(q, ref.L))
    marg = ref.region.margin(pen)
    # consistency of the MuJoCo pen with FK of the logged joint angles (frames/signs)
    fk_pen = K.fk(q, ref.L)
    return {"pen_at_waypoints": pk, "err_at_waypoints": ek, "err_log": err, "active": active,
            "summary": {
                "waypoint_error_rms_mm": float(np.sqrt((ek ** 2).mean())), "waypoint_error_max_mm": float(ek.max()),
                "waypoint_error_mean_mm": float(ek.mean()),
                "log_error_rms_mm": float(np.sqrt((err[active] ** 2).mean())), "log_error_max_mm": float(err[active].max()),
                "log_samples": int(len(t)),
                "y_below_my_violations": int((pen[:, 1] < ref.m_y).sum()), "workspace_violations": int((marg < 0).sum()),
                "joint_limit_violations_physical": int((~K.within(q, ref.qmin, ref.qmax)).sum()),
                "planning_margin_violations": int((~K.within(q, ref.qmin_plan, ref.qmax_plan)).sum()),
                "min_Y_mm": float(pen[:, 1].min()), "min_boundary_margin_mm": float(marg.min()),
                "min_sigma2_mm_per_rad": float(s2.min()), "near_singular_samples": int((s2 < ref.thr_near).sum()),
                "mujoco_pen_vs_fk_of_logged_q_max_mm": float(np.linalg.norm(pen - fk_pen, axis=1).max()),
                "max_servo_following_error_deg": float(np.rad2deg(np.abs(q - log["q_target"]).max())),
            }}
