"""train_ann.py -- retrain the published ANN for the current geometry, one process per seed set.
Run:  python -m phase_cd.train_ann                  (all five seeds, sequential)
      python -m phase_cd.train_ann --seeds 0 1      (subset, e.g. to use both CPU cores)
Out:  results/phase_cd/phase_c/ann_models/ann_seed{s}.npz, ann_seed{s}_history.json, dataset_info.json, training_log_seed{s}.txt
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from .ann_numpy import make_dataset, save_model, split_dataset, train_one, forward
from .common import RESULTS, K, load_ref, jdump


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="*"); ap.add_argument("--epochs", type=int)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ref = load_ref(); cfg = ref.cfg
    ac = dict(cfg["ik_comparison"]["ann"])
    if a.epochs:
        ac["epochs"] = a.epochs
    seeds = a.seeds if a.seeds else ac["seeds"]
    out = RESULTS / "phase_c" / ("ann_models" + a.tag); out.mkdir(parents=True, exist_ok=True)
    X, Y, dinfo = make_dataset(ref, ac, cfg["phase_cd"]["master_seed"])
    train, val, test, sinfo = split_dataset(X, Y, ref, ac)
    info = {**dinfo, **sinfo, "data_seed": cfg["phase_cd"]["master_seed"], "split_seed": ac["split_seed"],
            "hyperparameters": ac, "framework": "NumPy float32 re-implementation (TensorFlow/Keras not installed)"}
    jdump(out / "dataset_info.json", info)
    print(json.dumps(info, indent=1, default=float)[:900])
    for s in seeds:
        logf = open(out / f"training_log_seed{s}.txt", "w")
        def log(msg):
            print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
        p, sx, sy, hist, secs = train_one(s, X, Y, train, val, ac, log=log)
        # held-out TEST evaluation (never seen by training, validation or scaling)
        qhat = np.deg2rad(sy.inv(forward(p, sx.fwd(X[test]))))
        qtrue = np.deg2rad(Y[test])
        pe = np.linalg.norm(K.fk(qhat, ref.L) - X[test, :2], axis=1)
        phi_hat = np.rad2deg(np.cumsum(qhat, axis=1)[:, 2])
        te = {"test_n": int(len(test)), "test_pos_err_mean_mm": float(pe.mean()), "test_pos_err_rmse_mm": float(np.sqrt((pe**2).mean())),
              "test_pos_err_max_mm": float(pe.max()), "test_joint_rmse_deg": np.rad2deg(np.sqrt(((qhat - qtrue)**2).mean(0))).tolist(),
              "test_phi3_err_rmse_deg": float(np.sqrt(((phi_hat - X[test, 2])**2).mean())), "train_seconds": secs,
              "final_train_mse_scaled": hist["loss"][-1], "final_val_mse_scaled": hist["val_loss"][-1]}
        log(json.dumps(te))
        save_model(out / f"ann_seed{s}.npz", p, sx, sy, hist, {"seed": s, **te, "dataset": info})
        jdump(out / f"ann_seed{s}_history.json", {**hist, **te})
        logf.close()


if __name__ == "__main__":
    main()
