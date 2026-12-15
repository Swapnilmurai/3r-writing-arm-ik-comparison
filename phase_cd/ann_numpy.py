"""ann_numpy.py -- the published IK network (JFR 2025, Table 2) retrained for the current arm, in plain NumPy.

Architecture and training protocol preserved from the published ANN:
    inputs  (X, Y, phi3)  -> 100 ReLU -> 100 ReLU -> 3 linear outputs (q1, q2, q3)
    Adam (lr 1e-3, beta 0.9 / 0.999, eps 1e-7 = Keras defaults), MSE loss, 150 epochs, shuffle every epoch,
    MinMax scaling of inputs and outputs, test_size 0.20, validation_split 0.20 of the training part,
    batch 1024 and Glorot-uniform initial weights (corrected benchmarking notebook; the paper does not state them).
Only the framework differs: TensorFlow/Keras is not installed in this workspace, so the identical network and optimiser
are implemented here (float32 forward/backward, same update rule). No early stopping, no learning-rate schedule.

Leakage control (see make_dataset):
  * the held-out TEST split is drawn once with a fixed split seed, so every network seed is scored on the same test set;
  * scalers are fitted on the TRAINING split only;
  * validation is used only for monitoring (no model selection, no early stopping);
  * samples whose pen point is within path_exclusion_mm of any ROBOT waypoint are removed from train AND validation,
    so the ROBOT path is genuinely unseen at deployment.
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .common import K, Ref


# ------------------------------------------------------------------ data
def make_dataset(ref: Ref, ac: dict, data_seed: int):
    """Forward-kinematics training data for branch -1 inside the planning joint box, restricted to the permitted
    workspace (Y >= m_y). Returns dict of arrays: X (n,3) [X_mm, Y_mm, phi3_deg], Y (n,3) [q deg], plus masks."""
    rng = np.random.default_rng(data_seed)
    n = int(ac["n_samples"])
    m = np.deg2rad(ac["q1_q3_margin_deg"])
    lo = np.array([ref.qmin[0] + m, np.deg2rad(ac["q2_range_deg"][0]), ref.qmin[2] + m])
    hi = np.array([ref.qmax[0] - m, np.deg2rad(ac["q2_range_deg"][1]), ref.qmax[2] - m])
    Q = rng.uniform(lo, hi, size=(n, 3))
    P = K.fk(Q, ref.L)
    keep = P[:, 1] >= ref.m_y
    Q, P = Q[keep], P[keep]
    phi3 = np.cumsum(Q, axis=1)[:, 2]
    X = np.c_[P, np.rad2deg(phi3)]
    Yq = np.rad2deg(Q)
    return X, Yq, dict(n_drawn=n, n_kept_Y_ge_my=int(keep.sum()))


def split_dataset(X, Y, ref: Ref, ac: dict):
    """test / (train + val) split with the fixed split seed, then path exclusion on train/val."""
    rng = np.random.default_rng(ac["split_seed"])
    idx = rng.permutation(len(X))
    n_test = int(round(ac["test_fraction"] * len(X)))
    test, rest = idx[:n_test], idx[n_test:]
    tree = cKDTree(ref.P)
    d, _ = tree.query(X[rest, :2])
    excl = d < ac["path_exclusion_mm"]
    rest_ok = rest[~excl]
    n_val = int(round(ac["val_fraction"] * len(rest_ok)))
    val, train = rest_ok[:n_val], rest_ok[n_val:]
    info = dict(n_total=len(X), n_test=len(test), n_train=len(train), n_val=len(val),
                n_removed_near_path=int(excl.sum()),
                min_train_distance_to_path_mm=float(tree.query(X[train, :2])[0].min()),
                min_val_distance_to_path_mm=float(tree.query(X[val, :2])[0].min()))
    return train, val, test, info


# ------------------------------------------------------------------ network
def glorot(rng, fan_in, fan_out):
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, size=(fan_in, fan_out)).astype(np.float32)


def init_params(seed, sizes=(3, 100, 100, 3)):
    rng = np.random.default_rng(seed)
    p = {}
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]), start=1):
        p[f"W{i}"] = glorot(rng, a, b)
        p[f"b{i}"] = np.zeros(b, np.float32)
    return p


def forward(p, X, keep=False):
    z1 = X @ p["W1"] + p["b1"]; h1 = np.maximum(z1, 0)
    z2 = h1 @ p["W2"] + p["b2"]; h2 = np.maximum(z2, 0)
    out = h2 @ p["W3"] + p["b3"]
    return (out, (X, z1, h1, z2, h2)) if keep else out


def backward(p, cache, out, Yb):
    X, z1, h1, z2, h2 = cache
    B = X.shape[0]
    d3 = (2.0 / (B * out.shape[1])) * (out - Yb)          # Keras mse = mean over batch and outputs
    g = {"W3": h2.T @ d3, "b3": d3.sum(0)}
    d2 = (d3 @ p["W3"].T) * (z2 > 0)
    g.update({"W2": h1.T @ d2, "b2": d2.sum(0)})
    d1 = (d2 @ p["W2"].T) * (z1 > 0)
    g.update({"W1": X.T @ d1, "b1": d1.sum(0)})
    return g


class MinMax:
    def __init__(self, lo, hi):
        self.lo, self.hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)

    @classmethod
    def fit(cls, A):
        return cls(A.min(0), A.max(0))

    def fwd(self, A):
        return ((A - self.lo) / (self.hi - self.lo)).astype(np.float32)

    def inv(self, A):
        return A.astype(np.float64) * (self.hi - self.lo) + self.lo


def train_one(seed, X, Y, train, val, ac, log=print):
    """Train one network. Scalers are fitted on the training split only."""
    sx, sy = MinMax.fit(X[train]), MinMax.fit(Y[train])
    Xt, Yt = sx.fwd(X[train]), sy.fwd(Y[train])
    Xv, Yv = sx.fwd(X[val]), sy.fwd(Y[val])
    p = init_params(seed)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    lr, b1, b2, eps = ac["learning_rate"], 0.9, 0.999, 1e-7
    rng = np.random.default_rng(1000 + seed)
    n, bs = len(Xt), ac["batch_size"]
    hist = {"loss": [], "val_loss": []}
    step = 0
    t0 = time.time()
    for ep in range(ac["epochs"]):
        perm = rng.permutation(n)
        tot = 0.0
        for a in range(0, n, bs):
            ib = perm[a:a + bs]
            xb, yb = Xt[ib], Yt[ib]
            out, cache = forward(p, xb, keep=True)
            tot += float(((out - yb) ** 2).mean()) * len(ib)
            g = backward(p, cache, out, yb)
            step += 1
            c1, c2 = 1 - b1 ** step, 1 - b2 ** step
            for k in p:
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v2[k] = b2 * v2[k] + (1 - b2) * g[k] ** 2
                p[k] -= (lr * (m[k] / c1) / (np.sqrt(v2[k] / c2) + eps)).astype(np.float32)
        hist["loss"].append(tot / n)
        hist["val_loss"].append(float(((forward(p, Xv) - Yv) ** 2).mean()))
        if ep % 10 == 0 or ep == ac["epochs"] - 1:
            log(f"    seed {seed} epoch {ep + 1:3d}/{ac['epochs']}  loss {hist['loss'][-1]:.3e}  val {hist['val_loss'][-1]:.3e}  ({time.time() - t0:.0f} s)")
    return p, sx, sy, hist, time.time() - t0


def save_model(path, p, sx, sy, hist, meta):
    np.savez(path, **p, sx_lo=sx.lo, sx_hi=sx.hi, sy_lo=sy.lo, sy_hi=sy.hi, meta=json.dumps(meta),
             loss=np.array(hist["loss"]), val_loss=np.array(hist["val_loss"]))


class ANNModel:
    """Inference wrapper: pose (X, Y, phi3) -> joint angles [rad]."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.p = {k: z[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        self.sx, self.sy = MinMax(z["sx_lo"], z["sx_hi"]), MinMax(z["sy_lo"], z["sy_hi"])
        self.meta = json.loads(str(z["meta"]))
        self.n_params = int(sum(v.size for v in self.p.values()))
        self.size_bytes = int(sum(v.nbytes for v in self.p.values()) + 4 * (len(self.sx.lo) * 2 + len(self.sy.lo) * 2))
        self.path = Path(path)

    def predict_q(self, P, phi3):
        """P (n,2) mm, phi3 (n,) rad -> q (n,3) rad."""
        X = np.c_[np.atleast_2d(P), np.rad2deg(np.atleast_1d(phi3))]
        out = forward(self.p, self.sx.fwd(X))
        return np.deg2rad(self.sy.inv(out))
