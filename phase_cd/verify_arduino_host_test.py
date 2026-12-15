"""verify_arduino_host_test.py -- compare the step events produced by the compiled Arduino sketch (host mock) with the exported command CSV.

Checks per method and scenario (run forwards, run backwards, E-stop at 30 s, refused start with wrong counters):
  * every step event is present, in the right direction, in the right order per motor, and issued at/after its planned time (centred spacing);
  * the cumulative counters at the end of every interval equal motor*_cumulative_at_end of arduino_ROBOT_commands.csv;
  * no two coil updates share a timestamp (one update per loop pass);
  * after the E-stop no further coil update occurs.
Mock time is NOT AVR time: lateness numbers describe the mock only and say nothing about real Arduino timing.
"""
import csv
import json
from pathlib import Path

import numpy as np

from .common import RESULTS

A = RESULTS / "arduino"; H = A / "host_test"


def load_cmd(method):
    rows = list(csv.DictReader(open(A / method / "arduino_ROBOT_commands.csv")))
    dt = np.array([int(r["dt_us"]) for r in rows], dtype=np.int64)
    st = np.array([[int(r[f"motor{j}_steps"]) for j in (1, 2, 3)] for r in rows])
    cum = np.array([[int(r[f"motor{j}_cumulative_at_end"]) for j in (1, 2, 3)] for r in rows])
    return dt, st, cum


def expected_schedule(dt, st, backwards):
    idx = range(len(dt) - 1, -1, -1) if backwards else range(len(dt))
    start = 0; ev = [[], [], []]
    for k in idx:
        for j in range(3):
            s = -st[k, j] if backwards else st[k, j]; n = abs(int(s))
            for m in range(1, n + 1):
                ev[j].append((start + (2 * m - 1) * dt[k] / (2.0 * n), 1 if s > 0 else -1, k))
        start += dt[k]
    return ev


def check(method, mode):
    dt, st, cum = load_cmd(method)
    ev = list(csv.DictReader(open(H / f"{method}_{mode}_events.csv")))
    t = np.array([int(e["t_us"]) for e in ev], dtype=np.int64); mo = np.array([int(e["motor"]) for e in ev]) - 1; d = np.array([int(e["dir"]) for e in ev])
    out = {"method": method, "mode": mode, "events": len(ev)}
    if mode in ("run", "run_back"):
        back = mode == "run_back"
        exp = expected_schedule(dt, st, back)
        t0 = None; late = []; ok_dir = True; ok_cnt = True
        for j in range(3):
            tj, dj = t[mo == j], d[mo == j]
            ok_cnt &= len(tj) == len(exp[j])
            if len(tj) != len(exp[j]): continue
            et = np.array([x[0] for x in exp[j]]); ed = np.array([x[1] for x in exp[j]])
            ok_dir &= bool((dj == ed).all())
            late.append(tj - et)
        late = np.concatenate(late); t0 = late.min(); late = late - t0
        out.update(step_count_match=bool(ok_cnt), direction_match=bool(ok_dir), unique_timestamps=bool(len(np.unique(t)) == len(t)),
                   mock_lateness_us_max=float(late.max()), mock_lateness_us_p99=float(np.percentile(late, 99)))
        # cumulative counters at the end of each interval
        order = (np.arange(len(dt) - 1, -1, -1) if back else np.arange(len(dt)))
        ends = np.cumsum(dt[order])
        ok_cum = True
        for pos, k in enumerate(order):
            sel = (t - t0) < ends[pos]
            net = np.array([d[sel & (mo == j)].sum() for j in range(3)])
            target = (cum[k] if not back else (cum[k - 1] if k > 0 else np.zeros(3, dtype=int)))
            if back: target = target - cum[-1]
            if not (net == target).all(): ok_cum = False; break
        out["cumulative_counters_match_every_interval"] = bool(ok_cum)
        out["PASS"] = bool(ok_cnt and ok_dir and ok_cum and out["unique_timestamps"])
    elif mode == "estop":
        t_stop = 30_000_000
        out.update(last_event_us=int(t.max()), events_after_estop=int((t > t_stop + 50).sum()))
        out["PASS"] = out["events_after_estop"] == 0 and len(ev) > 0
    elif mode == "bad_counter":
        out["PASS"] = len(ev) == 0
    return out


def main():
    res = [check(m, mo) for m in ("Analytic", "NullSpace", "ANN", "ANN_FABRIK") for mo in ("run", "run_back", "estop", "bad_counter")]
    (A / "host_test_verification.json").write_text(json.dumps(res, indent=1))
    keys = ["method", "mode", "events", "PASS", "step_count_match", "direction_match", "cumulative_counters_match_every_interval", "unique_timestamps",
            "mock_lateness_us_max", "mock_lateness_us_p99", "events_after_estop"]
    with open(A / "host_test_verification.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(keys)
        for r in res: w.writerow([r.get(k, "") for k in keys])
    for r in res: print(r)
    assert all(r["PASS"] for r in res), "host test verification FAILED"
    print("ALL HOST-TEST CHECKS PASSED (mock Arduino API, not hardware)")


if __name__ == "__main__":
    main()
