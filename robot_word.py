"""robot_word.py -- single-stroke Cartesian path for the word ROBOT (Step 3a, task units).

The arm has no pen lift, so the whole word is ONE continuous pen-down path. Letters are designed so that
every letter starts and ends on the baseline (y = 0) except the final T, and the pieces between letters
run along the baseline. Where a letter must double back (middle bar of B, top bar of T) the path retraces
its own ink, so no extra line appears.

Task units: cap height H = 1. Placement into the robot workspace (a uniform similarity, so the shape is
preserved) is done later from the certified rectangle (Step 2 / 3b).

Outputs (folder results/trajectory/):
  robot_word_task_units.csv   columns: i, x, y, s (arc length), part (R, O1, B, O2, T or link_<a>_<b>)
  robot_word_task_units.json  width, height, length, point count, ink fractions, settings
  robot_word_task_units.png   plot of the path, letters and baseline links in different colours

Dependencies: numpy, matplotlib       Run: python robot_word.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT_DIR = HERE / "results" / "trajectory"

DS = 0.004          # sample spacing along the path (task units); ~0.2 mm at a 50 mm cap height
GAP = 0.22          # horizontal gap between letter boxes


# ---------- primitives (lists of exact vertices, resampled later) ----------
def line(p, q):
    return [("line", np.asarray(p, float), np.asarray(q, float))]


def arc(c, r_x, r_y, a0_deg, a1_deg):
    """Elliptical arc from angle a0 to a1 (deg, CCW positive; a1 < a0 means clockwise)."""
    return [("arc", np.asarray(c, float), (r_x, r_y), np.deg2rad(a0_deg), np.deg2rad(a1_deg))]


def sample(prim, ds):
    if prim[0] == "line":
        _, p, q = prim
        n = max(int(np.ceil(np.linalg.norm(q - p) / ds)), 1)
        t = np.linspace(0.0, 1.0, n + 1)
        return p + t[:, None] * (q - p)
    _, c, (rx, ry), a0, a1 = prim
    # approximate arc length for the sample count, then sample uniformly in angle and re-space below
    tt = np.linspace(a0, a1, 2000)
    seg = np.hypot(np.diff(rx * np.cos(tt)), np.diff(ry * np.sin(tt))).sum()
    n = max(int(np.ceil(seg / ds)), 2)
    t = np.linspace(a0, a1, 20 * n + 1)
    pts = np.stack([c[0] + rx * np.cos(t), c[1] + ry * np.sin(t)], axis=1)
    return resample(pts, n)


def resample(pts, n):
    """Re-space a polyline to n equal arc-length intervals (keeps both end points)."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    u = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])], axis=1)


# ---------- letters (x0 = left edge of the letter box); each returns (primitives, width) ----------
def letter_R(x0):
    p = (line((x0, 0), (x0, 1)) + line((x0, 1), (x0 + 0.30, 1)) +
         arc((x0 + 0.30, 0.75), 0.25, 0.25, 90, -90) +            # bowl, clockwise
         line((x0 + 0.30, 0.5), (x0, 0.5)) +                       # back to the stem
         line((x0, 0.5), (x0 + 0.55, 0)))                          # leg, ends on the baseline
    return p, 0.55


def letter_O(x0):
    return arc((x0 + 0.30, 0.5), 0.30, 0.50, -90, 270), 0.60     # starts and ends at the bottom centre


def letter_B(x0):
    p = (line((x0, 0), (x0, 1)) + line((x0, 1), (x0 + 0.28, 1)) +
         arc((x0 + 0.28, 0.75), 0.25, 0.25, 90, -90) +             # upper bowl
         line((x0 + 0.28, 0.5), (x0, 0.5)) +                       # middle bar to the stem
         line((x0, 0.5), (x0 + 0.31, 0.5)) +                       # retrace (same ink)
         arc((x0 + 0.31, 0.25), 0.25, 0.25, 90, -90) +             # lower bowl
         line((x0 + 0.31, 0), (x0, 0)))                            # ends at its own start
    return p, 0.56


def letter_T(x0):
    p = (line((x0 + 0.30, 0), (x0 + 0.30, 1)) + line((x0 + 0.30, 1), (x0, 1)) +
         line((x0, 1), (x0 + 0.60, 1)))                            # left half of the bar is retraced
    return p, 0.60


def start_point(name, x0):
    return {"R": (x0, 0.0), "O": (x0 + 0.30, 0.0), "B": (x0, 0.0), "T": (x0 + 0.30, 0.0)}[name]


def build_word(word="ROBOT", ds=DS, gap=GAP):
    makers = {"R": letter_R, "O": letter_O, "B": letter_B, "T": letter_T}
    pts, parts = [], []
    x0, prev_end, counts = 0.0, None, {}
    for ch in word:
        counts[ch] = counts.get(ch, 0) + 1
        label = ch if word.count(ch) == 1 else f"{ch}{counts[ch]}"
        prims, width = makers[ch](x0)
        if prev_end is not None:                                   # baseline link from the previous letter
            link = sample(line(prev_end, start_point(ch, x0))[0], ds)[1:]
            pts.append(link); parts += [f"link_{prev_label}_{label}"] * len(link)
        for prim in prims:
            seg = sample(prim, ds)
            if pts:
                seg = seg[1:]                                      # drop duplicated joint point
            pts.append(seg); parts += [label] * len(seg)
        prev_end = tuple(pts[-1][-1])
        prev_label = label
        x0 += width + gap
    P = np.vstack(pts)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return P, s, np.array(parts)


def summary(P, s, parts):
    seg_len = np.r_[np.linalg.norm(np.diff(P, axis=0), axis=1), 0.0]
    link_len = seg_len[np.char.startswith(parts.astype(str), "link")].sum()
    W, H = np.ptp(P[:, 0]), np.ptp(P[:, 1])
    jumps = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return {
        "word": "ROBOT", "units": "task units (cap height = 1)",
        "width": round(float(W), 6), "height": round(float(H), 6), "aspect_W_over_H": round(float(W / H), 4),
        "path_length": round(float(s[-1]), 4), "n_points": int(len(P)),
        "max_step": round(float(jumps.max()), 6), "min_step": round(float(jumps.min()), 6),
        "baseline_link_length": round(float(link_len), 4),
        "baseline_link_fraction": round(float(link_len / s[-1]), 4),
        "start": [round(float(v), 6) for v in P[0]], "end": [round(float(v), 6) for v in P[-1]],
        "sample_spacing_ds": DS, "letter_gap": GAP, "pen_lift": False,
    }


def save(P, s, parts, info):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "robot_word_task_units.csv", "w", encoding="utf-8") as f:
        f.write("i,x,y,s,part\n")
        for i, (p, si, lab) in enumerate(zip(P, s, parts)):
            f.write(f"{i},{p[0]:.6f},{p[1]:.6f},{si:.6f},{lab}\n")
    (OUT_DIR / "robot_word_task_units.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 3.9))
    colours = {"R": "#1f77b4", "O1": "#ff7f0e", "B": "#2ca02c", "O2": "#d62728", "T": "#9467bd"}
    link_labelled = False
    for lab in dict.fromkeys(parts):
        idx = np.flatnonzero(parts == lab)
        seg = P[max(idx[0] - 1, 0): idx[-1] + 1]          # include the joining point for continuity
        if lab.startswith("link"):
            ax.plot(seg[:, 0], seg[:, 1], color="0.55", lw=2.0, ls="--",
                    label=None if link_labelled else "baseline link (drawn; no pen lift)")
            link_labelled = True
        else:
            ax.plot(seg[:, 0], seg[:, 1], color=colours.get(lab, "k"), lw=2.4, label=lab)
    ax.plot(*P[0], "o", color="k", ms=7, label="start")
    ax.plot(*P[-1], "s", color="k", ms=7, label="end")
    ax.set_aspect("equal"); ax.set_xlabel("x (task units)"); ax.set_ylabel("y (task units)")
    ax.set_title(f"ROBOT single-stroke path: {info['n_points']} points, length {info['path_length']:.2f}, "
                 f"W x H = {info['width']:.2f} x {info['height']:.2f} (task units)", fontsize=11)
    ax.legend(ncol=8, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    ax.set_ylim(-0.12, 1.12); ax.grid(alpha=0.25)
    fig.savefig(OUT_DIR / "robot_word_task_units.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    P, s, parts = build_word()
    info = summary(P, s, parts)
    save(P, s, parts, info)
    for k in ("width", "height", "aspect_W_over_H", "path_length", "n_points", "max_step", "min_step",
              "baseline_link_fraction", "start", "end"):
        print(f"{k}: {info[k]}")
    print("saved to", OUT_DIR)
