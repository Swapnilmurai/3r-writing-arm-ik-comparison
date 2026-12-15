"""
MuJoCo simulation of the 3R writing arm drawing a circle, a star and ROBOT.

For every shape:
  plan.py gives the half-step targets (neural IK -> clamp -> half-steps), exactly as the real controller;
  here the targets are fed to the MuJoCo arm at the real stepping rate (2 ms per half-step while drawing,
  1.6 ms while travelling), the physics is stepped at 1 ms, and the pen-tip site is recorded.
Outputs in --out (default results/):
  <shape>.mp4         video with the ink trail (camera "iso" or "top")
  <shape>_trace.png   target path vs. the pen path simulated by MuJoCo
  metrics.json        path deviation (mean / 95th pct / max) and timing per shape

usage:
  pip install mujoco mediapy matplotlib
  python simulate_shapes.py                      # all three shapes, videos + plots
  python simulate_shapes.py --shapes star --camera top
  python simulate_shapes.py --no-video           # physics + plots only (no OpenGL needed)
  python simulate_shapes.py --viewer --shapes robot   # watch live in the MuJoCo viewer (laptop)
On Google Colab or a headless Linux server run with:  MUJOCO_GL=egl python simulate_shapes.py
"""
import argparse, json, os, time
import numpy as np
import mujoco
import plan as P

HERE = os.path.dirname(os.path.abspath(__file__))


def simulate(model, data, name, ik, render=None, fps=30, viewer=None):
    job = P.plan(name, ik)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    tip = model.site("tip").id
    dt = model.opt.timestep
    trace, pen_flags, frames = [], [], []
    next_frame, t_wall = 0.0, time.time()

    def record(pen):
        trace.append(data.site_xpos[tip][:2] * 1000.0)          # m -> mm
        pen_flags.append(pen)

    def maybe_frame():
        nonlocal next_frame
        if render is not None and data.time >= next_frame:
            frames.append(render(trace, pen_flags))
            next_frame += 1.0 / fps
        if viewer is not None:
            viewer.sync()
            lag = data.time - (time.time() - t_wall)
            if lag > 0:
                time.sleep(lag)

    for m in job["moves"]:
        n = max(1, int(round(m["dur"] / dt)))
        a, b = m["from"], m["to"]
        for k in range(1, n + 1):
            # the motors step together: each joint's half-step count ramps linearly and is rounded,
            # which is what the firmware's Bresenham interleaving produces
            steps = np.round(a + (b - a) * k / n)
            data.ctrl[:] = steps / P.SPR
            mujoco.mj_step(model, data)
            record(m["pen"])
            maybe_frame()
    for _ in range(int(0.3 / dt)):                                  # let the arm settle at home
        mujoco.mj_step(model, data); record(False); maybe_frame()

    trace, pen = np.array(trace), np.array(pen_flags)
    dev = P.path_deviation(trace[pen], job["strokes"])
    stats = {"theta_e_deg": float(np.degrees(job["theta_e"])), "sim_time_s": float(data.time),
             "pen_down_samples": int(pen.sum()), "path_dev_mean_mm": float(dev.mean()),
             "path_dev_p95_mm": float(np.percentile(dev, 95)), "path_dev_max_mm": float(dev.max())}
    return stats, trace, pen, job, frames


def make_renderer(model, data, camera, width, height):
    """Returns a function that renders the scene plus the ink drawn so far (small spheres on the paper)."""
    r = mujoco.Renderer(model, height=height, width=width, max_geom=20000)
    ink_rgba = np.array([0.11, 0.18, 0.53, 1.0], dtype=np.float32)
    travel_rgba = np.array([0.60, 0.65, 0.71, 1.0], dtype=np.float32)
    eye = np.eye(3).flatten()

    def render(trace, pen):
        r.update_scene(data, camera=camera)
        scn = r.scene
        last = None
        for p, down in zip(trace, pen):                              # one dot per ~0.8 mm of travel
            if last is not None and np.hypot(*(p - last)) < 0.8:
                continue
            if scn.ngeom >= scn.maxgeom:
                break
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                size=np.array([0.0006, 0, 0]), pos=np.array([p[0] / 1000, p[1] / 1000, 0.0012]),
                                mat=eye, rgba=ink_rgba if down else travel_rgba)
            scn.ngeom += 1
            last = p
        return r.render()
    return render


def save_video(path, frames, fps):
    try:
        import mediapy
        mediapy.write_video(path, frames, fps=fps); return path
    except Exception:
        pass
    try:
        import imageio
        imageio.mimsave(path, frames, fps=fps); return path
    except Exception:
        from PIL import Image                                       # last resort: animated GIF
        gif = path.replace(".mp4", ".gif")
        ims = [Image.fromarray(f) for f in frames[::2]]
        ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(2000 / fps), loop=0)
        return gif


def plot(path, name, trace, pen, job, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    for s in job["strokes"]:
        ax.plot(s[:, 0], s[:, 1], color="0.8", lw=4)
    t = trace.copy(); t[~pen] = np.nan                               # break the line where the pen travels
    ax.plot(t[:, 0], t[:, 1], color="#0F7C80", lw=0.9, label="MuJoCo pen path")
    ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.set_title(f"{name}: path deviation mean {stats['path_dev_mean_mm']:.2f} mm, max {stats['path_dev_max_mm']:.2f} mm", fontsize=8)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["circle", "star", "robot"], choices=["circle", "star", "robot"])
    ap.add_argument("--ik", default="neural", choices=["neural", "closed_form"])
    ap.add_argument("--camera", default="iso", choices=["iso", "top"])
    ap.add_argument("--size", default="960x720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer (needs a display)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(os.path.join(HERE, "arm3r.xml"))
    data = mujoco.MjData(model)
    w, h = (int(v) for v in a.size.split("x"))
    render = None if (a.no_video or a.viewer) else make_renderer(model, data, a.camera, w, h)

    results = {}
    for name in a.shapes:
        t0 = time.time()
        if a.viewer:
            from mujoco import viewer as mj_viewer          # imported here so a headless run never needs a display
            with mj_viewer.launch_passive(model, data) as v:
                stats, trace, pen, job, frames = simulate(model, data, name, a.ik, viewer=v)
        else:
            stats, trace, pen, job, frames = simulate(model, data, name, a.ik, render=render, fps=a.fps)
        stats["wall_time_s"] = round(time.time() - t0, 1)
        results[name] = stats
        plot(os.path.join(a.out, f"{name}_trace.png"), name, trace, pen, job, stats)
        if frames:
            stats["video"] = os.path.basename(save_video(os.path.join(a.out, f"{name}.mp4"), frames, a.fps))
        print(f"{name:6s} theta_e {stats['theta_e_deg']:5.0f} deg | path deviation mean {stats['path_dev_mean_mm']:.2f} mm, "
              f"p95 {stats['path_dev_p95_mm']:.2f} mm, max {stats['path_dev_max_mm']:.2f} mm | simulated {stats['sim_time_s']:.1f} s")
    json.dump(results, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print("results in", a.out)


if __name__ == "__main__":
    main()
