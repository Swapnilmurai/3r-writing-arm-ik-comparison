"""
Path planning shared by the MuJoCo simulation: shapes -> 1 mm points -> one wrist angle per drawing
-> neural IK (the trained 2x100 MLP from ik_mlp.json) -> joint-limit clamp -> 28BYJ-48 half-steps.
Same numbers as the paper, the Raspberry Pi code and the Arduino Mega firmware. Needs only numpy.
"""
import json, os
import numpy as np

L1, L2, L3 = 120.0, 100.0, 60.0                               # mm
LIM = np.array([[0.0, np.pi], [-np.pi, 0.0], [-np.pi / 2, np.pi / 2]])
SAFE, KEEP_OUT, SING_MARGIN = (28.0, 205.3), 90.0, 0.05
SPR = 4075.7728 / (2 * np.pi)                                 # half-steps per radian
STEP_S, TRAVEL_S = 0.002, 0.0016                              # seconds per half-step: drawing / travel
HOME = np.array([np.pi / 2, -np.pi / 2, 0.0])                 # (90, -90, 0) deg -> pen at (160, 120) mm

# ---------------- shapes (same as paths.py / firmware) ----------------
_O = [(1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0)]
_P = [(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)]
FONT = {"R": [_P, [(2, 3), (4, 0)]], "O": [_O], "B": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)],
        [(3, 3), (4, 2), (4, 1), (3, 0), (0, 0)]], "T": [[(0, 6), (4, 6)], [(2, 6), (2, 0)]]}


def text(word, H=30.0, ox=40.0, oy=120.0):
    W, gap, x, out = H * 4 / 6, H / 6, ox, []
    for ch in word:
        for st in FONT[ch]:
            out.append([(x + gx * W / 4, oy + gy * H / 6) for gx, gy in st])
        x += W + gap
    return out


def shape(name):
    if name == "circle":
        a = np.linspace(0, 2 * np.pi, 121)
        return [list(zip(150 + 35 * np.cos(a), 130 + 35 * np.sin(a)))]
    if name == "star":
        a = np.radians(90 + 144 * np.arange(6))
        return [list(zip(150 + 40 * np.cos(a), 130 + 40 * np.sin(a)))]
    if name == "robot":
        return text("ROBOT")
    raise ValueError(name)


# ---------------- kinematics ----------------
def fk(q):
    q = np.atleast_2d(q)
    a, b = q[:, 0] + q[:, 1], q[:, 0] + q[:, 1] + q[:, 2]
    return np.column_stack([L1 * np.cos(q[:, 0]) + L2 * np.cos(a) + L3 * np.cos(b),
                            L1 * np.sin(q[:, 0]) + L2 * np.sin(a) + L3 * np.sin(b)])


def ik_closed_form(x, y, te):
    wx, wy = x - L3 * np.cos(te), y - L3 * np.sin(te)
    c2 = (wx ** 2 + wy ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    ok = np.abs(c2) <= 1
    t2 = -np.arccos(np.clip(c2, -1, 1))
    t1 = np.arctan2(wy, wx) - np.arctan2(L2 * np.sin(t2), L1 + L2 * np.cos(t2))
    t1 = np.mod(t1 + np.pi, 2 * np.pi) - np.pi
    return np.column_stack([t1, t2, te - t1 - t2]), ok


class NeuralIK:
    """The trained MLP: {x, y, theta_e, sin theta_e, w_x} -> 100 ReLU -> 100 ReLU -> (theta1, theta2, theta3)."""
    def __init__(self, path=os.path.join(os.path.dirname(__file__), "ik_mlp.json")):
        j = json.load(open(path))
        self.W = [np.array(w) for w in j["W"]]; self.b = [np.array(b) for b in j["b"]]
        self.xm, self.xs = np.array(j["x_mean"]), np.array(j["x_std"])
        self.ym, self.ys = np.array(j["y_mean"]), np.array(j["y_std"])

    def predict(self, x, y, te):
        h = (np.column_stack([x, y, te, np.sin(te), x - L3 * np.cos(te)]) - self.xm) / self.xs
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.maximum(h @ W + b, 0)
        return (h @ self.W[-1] + self.b[-1]) * self.ys + self.ym


def densify(stroke, step=1.0):
    out = [stroke[0]]
    for (x0, y0), (x1, y1) in zip(stroke[:-1], stroke[1:]):
        n = max(1, int(np.ceil(np.hypot(x1 - x0, y1 - y0) / step)))
        out += [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t) for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(out)


def choose_theta_e(pts):
    """One wrist angle for the whole drawing: largest joint-limit margin, away from singularity."""
    best, bm = None, -np.inf
    for d in range(-180, 180):
        te = np.full(len(pts), np.radians(d))
        q, ok = ik_closed_form(pts[:, 0], pts[:, 1], te)
        if not ok.all() or np.abs(np.sin(q[:, 1])).min() < SING_MARGIN:
            continue
        m = np.minimum(q - LIM[:, 0], LIM[:, 1] - q).min()
        if m > bm:
            best, bm = np.radians(d), m
    return best, bm


def plan(name, ik="neural"):
    """Moves for the simulator: list of dicts (from_steps, to_steps, pen_down, duration_s, target_xy)."""
    dense = [densify(s) for s in shape(name)]
    allp = np.vstack(dense)
    assert all(SAFE[0] <= x <= SAFE[1] and SAFE[0] <= y <= SAFE[1] and np.hypot(x, y) >= KEEP_OUT for x, y in allp)
    te, margin = choose_theta_e(allp[::2])
    net = NeuralIK() if ik == "neural" else None
    moves, cur = [], np.round(HOME * SPR).astype(int)
    for pts in dense:
        tev = np.full(len(pts), te)
        q = net.predict(pts[:, 0], pts[:, 1], tev) if net else ik_closed_form(pts[:, 0], pts[:, 1], tev)[0]
        q = np.clip(q, LIM[:, 0], LIM[:, 1])                    # never command past a joint limit
        steps = np.round(q * SPR).astype(int)                   # motors only reach whole half-steps
        for i, (st, p) in enumerate(zip(steps, pts)):
            n = int(np.abs(st - cur).max())
            moves.append({"from": cur, "to": st, "pen": i > 0, "dur": n * (STEP_S if i > 0 else TRAVEL_S), "target": p})
            cur = st
    home = np.round(HOME * SPR).astype(int)
    moves.append({"from": cur, "to": home, "pen": False, "dur": int(np.abs(home - cur).max()) * TRAVEL_S, "target": None})
    return {"moves": moves, "theta_e": te, "margin": margin, "strokes": dense}


def path_deviation(trace, strokes):
    """Distance (mm) from each simulated pen-down point to the nearest segment of the target strokes."""
    segs = np.vstack([np.hstack([s[:-1], s[1:]]) for s in strokes])
    a, b = segs[:, :2], segs[:, 2:]
    ab = b - a; L = (ab ** 2).sum(1) + 1e-12
    d = []
    for p in trace:
        t = np.clip(((p - a) * ab).sum(1) / L, 0, 1)
        d.append(np.sqrt(((a + ab * t[:, None] - p) ** 2).sum(1)).min())
    return np.array(d)


if __name__ == "__main__":
    for s in ("circle", "star", "robot"):
        P = plan(s)
        tgt = np.array([m["target"] for m in P["moves"] if m["target"] is not None])
        reach = fk(np.array([m["to"] for m in P["moves"] if m["target"] is not None]) / SPR)
        e = np.hypot(*(reach - tgt).T)
        print(f"{s:6s} points {len(tgt):4d}  theta_e {np.degrees(P['theta_e']):5.0f} deg  "
              f"commanded tip error mean {e.mean():.2f} mm max {e.max():.2f} mm  motor time {sum(m['dur'] for m in P['moves']):.1f} s")
