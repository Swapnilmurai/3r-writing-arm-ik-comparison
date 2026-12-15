"""make_video.py -- ROBOT animations (SIMULATION ONLY, nothing is a physical recording).

  ROBOT_MuJoCo_Analytic.mp4        MuJoCo render (CAD meshes) of the Analytic hardware-candidate run replayed from the 1 kHz MuJoCo log,
                                   desired path in grey, executed pen trail in blue, error strip below. 25 fps, 960x720, 4x speed-up.
  ROBOT_pen_trails_comparison.mp4  2x2 pen-tip trails from the 100 Hz MuJoCo logs: Analytic, Null-space, ANN (seed 4), DLS (clamped at the joint limits).
Run: MUJOCO_GL=egl python -m phase_cd.make_video
"""
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd

from .common import PROJECT, RESULTS, load_ref

PD = RESULTS / "phase_d"; OUT = RESULTS / "video"; OUT.mkdir(parents=True, exist_ok=True)
FPS, W, H, SPEED = 25, 960, 720, 4.0
FFMPEG = "ffmpeg"


class Writer:
    def __init__(self, path):
        self.p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "veryfast", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def write(self, frame):
        assert frame.shape == (H, W, 3) and frame.dtype == np.uint8
        self.p.stdin.write(frame.tobytes())

    def close(self):
        self.p.stdin.close(); self.p.wait(); assert self.p.returncode == 0


def fig_to_rgb(fig):
    fig.canvas.draw(); return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


class Cam:
    """Pinhole projection of a MuJoCo free camera, to draw the pen trail in image space with a per-pixel occlusion test
    (3-D capsule geoms are far too slow with the software GL used here)."""
    def __init__(self, m, scn, W, H):
        gc = scn.camera[0]; self.pos = np.array(gc.pos, float); self.fw = np.array(gc.forward, float); self.up = np.array(gc.up, float)
        self.rt = np.cross(self.fw, self.up); self.W, self.H = W, H; self.f = (H / 2) / np.tan(np.deg2rad(m.vis.global_.fovy) / 2)
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        dirw = (((u - W / 2) / self.f)[..., None] * self.rt + (-(v - H / 2) / self.f)[..., None] * self.up + self.fw)
        self.plane_depth = -self.pos[2] / dirw[..., 2]                   # depth (along the optical axis) of the paper plane z = 0 at every pixel

    def proj(self, P):
        v = P - self.pos; zc = v @ self.fw
        return np.stack([self.W / 2 + (v @ self.rt) / zc * self.f, self.H / 2 - (v @ self.up) / zc * self.f], 1)


def to_world(P_mm):
    """quadrant frame (X right, Y forward) [mm] -> MuJoCo world [m]: x = Y, y = -X, on the paper plane"""
    P = np.atleast_2d(P_mm) / 1000.0
    return np.stack([P[:, 1], -P[:, 0], np.zeros(len(P))], axis=1)


def video_mujoco(ref):
    from PIL import Image, ImageDraw
    m = mujoco.MjModel.from_xml_path(str(PROJECT / "arm3r.xml")); d = mujoco.MjData(m)
    z = np.load(PD / "Analytic" / "mujoco_log_1kHz.npz"); t = z["t"].astype(float); q = np.deg2rad(z["q_deg"].astype(float)); pen = z["pen_mm"].astype(float)
    err = np.linalg.norm(pen - np.stack([np.interp(t, ref.t, ref.P[:, 0]), np.interp(t, ref.t, ref.P[:, 1])], axis=1), axis=1)
    mh = 480
    r = mujoco.Renderer(m, mh, W)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.azimuth = 0; cam.elevation = -65; cam.distance = 0.34; cam.lookat[:] = [0.05, 0.10, 0.0]
    d.qpos[:] = -q[0]; mujoco.mj_forward(m, d); r.update_scene(d, cam); C = Cam(m, r.scene, W, mh)
    des_px = C.proj(to_world(ref.P)); trail_idx = np.arange(0, len(t), 40); trail_px = C.proj(to_world(pen[trail_idx]))
    sh = H - mh
    fig, ax = plt.subplots(figsize=(W / 100, sh / 100), dpi=100); fig.subplots_adjust(left=0.07, right=0.985, top=0.78, bottom=0.27)
    ax.plot(t, err, color="#257de0", lw=0.8); ax.set_xlim(0, t[-1]); ax.set_ylim(0, max(0.5, err.max() * 1.1)); cur = ax.axvline(0, color="#c0392b", lw=1.0)
    ax.set_xlabel("simulated time [s]", fontsize=8); ax.set_ylabel("pen error [mm]", fontsize=8); ax.tick_params(labelsize=7); ax.grid(color="#e3e3e3", lw=0.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    title = fig.text(0.07, 0.93, "", fontsize=9, va="top")
    fig.text(0.07, 0.015, "SIMULATION ONLY - MuJoCo with an assumed surrogate servo, step-quantised Analytic commands. Not a physical recording or measurement.", fontsize=7, color="#666666")
    wr = Writer(OUT / "ROBOT_MuJoCo_Analytic.mp4")
    nf = int(np.ceil(t[-1] / (SPEED / FPS)))
    for k in range(nf + FPS):                       # + 1 s hold at the end
        ts = min(k * SPEED / FPS, t[-1]); i = min(int(np.searchsorted(t, ts)), len(t) - 1)
        d.qpos[:] = -q[i]; mujoco.mj_forward(m, d); r.update_scene(d, cam)
        r.enable_depth_rendering(); depth = r.render().copy(); r.disable_depth_rendering()
        rgb = r.render().copy()
        layer = Image.new("RGBA", (W, mh), (0, 0, 0, 0)); dr = ImageDraw.Draw(layer)
        dr.line([tuple(p) for p in des_px], fill=(140, 140, 140, 255), width=3, joint="curve")
        n = int(np.searchsorted(trail_idx, i, side="right"))
        if n > 1: dr.line([tuple(p) for p in trail_px[:n]], fill=(38, 125, 224, 255), width=2, joint="curve")
        lay = np.asarray(layer); vis = (lay[..., 3] > 0) & (depth >= C.plane_depth - 0.004)         # hide where the arm is in front of the paper
        rgb[vis] = lay[..., :3][vis]
        cur.set_xdata([ts, ts]); title.set_text(f"Analytic IK  |  t = {ts:5.1f} s ({SPEED:g}x speed)  |  pen error now {err[i]:.2f} mm  |  grey = desired path, blue = MuJoCo pen trail")
        wr.write(np.vstack([rgb, fig_to_rgb(fig)]))
    wr.close(); plt.close(fig); print("  wrote ROBOT_MuJoCo_Analytic.mp4", nf + FPS, "frames")


def video_trails(ref):
    cases = [("Analytic", "Analytic", "#257de0"), ("NullSpace", "Null-space", "#f2a600"), ("ANN_seed4", "ANN (seed 4), raw", "#ee7fac"), ("DLS_adaptive", "DLS (adaptive): leaves the joint limits", "#f47230")]
    logs = {k: pd.read_csv(PD / k / "mujoco_log_100Hz.csv") for k, _, _ in cases}
    wr = Writer(OUT / "ROBOT_pen_trails_comparison.mp4")
    fig, axs = plt.subplots(2, 2, figsize=(W / 100, H / 100), dpi=100); fig.subplots_adjust(left=0.06, right=0.985, top=0.93, bottom=0.07, hspace=0.32, wspace=0.14)
    arts = []
    for ax, (k, lab, c) in zip(axs.ravel(), cases):
        ax.plot(ref.P[:, 0], ref.P[:, 1], color="#c8c8c8", lw=3.0, solid_capstyle="round"); (tr,) = ax.plot([], [], color=c, lw=0.9); (dot,) = ax.plot([], [], "o", color="#2b2b2b", ms=3)
        ax.set_aspect("equal"); ax.set_xlim(-235, 45); ax.set_ylim(35, 140); ax.tick_params(labelsize=6); ax.grid(color="#eeeeee", lw=0.5)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ttl = ax.set_title(lab, fontsize=8, loc="left"); arts.append((tr, dot, logs[k], ttl, lab))
    fig.text(0.06, 0.012, "SIMULATION ONLY - MuJoCo pen tip (100 Hz log) vs desired path (grey). 4x speed. Not a physical recording or measurement.", fontsize=7, color="#666666")
    tend = float(logs["Analytic"].time_s.iloc[-1]); nf = int(np.ceil(tend / (SPEED / FPS)))
    for k in range(nf + FPS):
        ts = min(k * SPEED / FPS, tend); tx = fig.texts[-1]
        for tr, dot, lg, ttl, lab in arts:
            i = min(int(np.searchsorted(lg.time_s.values, ts)), len(lg) - 1)
            tr.set_data(lg.pen_x_mm.values[:i + 1], lg.pen_y_mm.values[:i + 1]); dot.set_data([lg.pen_x_mm.values[i]], [lg.pen_y_mm.values[i]])
        fig.suptitle(f"Pen-tip trails, t = {ts:5.1f} s", fontsize=9, x=0.06, ha="left", y=0.995)
        wr.write(fig_to_rgb(fig))
    wr.close(); plt.close(fig); print("  wrote ROBOT_pen_trails_comparison.mp4", nf + FPS, "frames")


if __name__ == "__main__":
    ref = load_ref()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "mujoco"): video_mujoco(ref)
    if which in ("all", "trails"): video_trails(ref)
