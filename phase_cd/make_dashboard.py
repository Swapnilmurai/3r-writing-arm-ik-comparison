"""make_dashboard.py -- compact static results dashboard (one self-contained index.html, no external requests).

Everything shown is COMPUTATIONAL or SIMULATED.  Time series are decimated for display (every 40th waypoint; error = max over each 40-waypoint
window; paths every 16th waypoint); full-resolution data are in the results package.
Run:  python -m phase_cd.make_dashboard      -> results/phase_cd/dashboard/index.html (+ vercel.json)
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .common import K, load_ref

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "phase_cd"
OUT = RES / "dashboard"
STEP, PSTEP = 40, 14


def f3(x):
    x = float(x)
    if x == 0:
        return "0"
    if abs(x) < 1e-2 or abs(x) >= 1e4:
        return f"{x:.2e}".replace("e-0", "e-").replace("e+0", "e+")
    return f"{x:.3g}"


def pm(m, s):
    return f"{f3(m)} ± {f3(s)}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = load_ref()
    sol = np.load(RES / "phase_c" / "solutions_all.npz")
    t = sol["t"]
    n = len(t)
    idx = list(range(0, n, STEP))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    keys = {"A": "Analytic", "D": "DLS_adaptive", "N": "NullSpace", "R": "ANN_seed4", "F": "ANN_FABRIK_seed4"}
    data = {"t": [round(float(t[i]) * 10) for i in idx], "q": {}, "e": {}, "s": {}}
    for k, name in keys.items():
        Q = sol[name]
        deg = np.degrees(Q)
        data["q"][k] = [[round(float(deg[i, j]) * 10) for i in idx] for j in range(3)]
        err = np.linalg.norm(K.fk(Q, ref.L) - ref.P, axis=1)
        win = [float(err[i:i + STEP].max()) for i in idx]
        data["e"][k] = [round(float(np.log10(max(w, 1e-15))) * 10) for w in win]
        _, s2 = K.singular_values(K.jacobian(Q, ref.L))
        data["s"][k] = [round(float(s2[i]) * 10) for i in idx]
    pi = list(range(0, n, PSTEP))
    data["pd"] = [[round(float(ref.P[i, 0]) * 10) for i in pi], [round(float(ref.P[i, 1]) * 10) for i in pi]]
    dls = pd.read_csv(RES / "phase_d" / "DLS_adaptive" / "pen_path_ROBOT.csv")
    data["pm"] = [[round(float(dls.simulated_x_mm[i]) * 10) for i in pi], [round(float(dls.simulated_y_mm[i]) * 10) for i in pi]]
    # ---- tables
    d = pd.read_csv(RES / "phase_c" / "IK_comparison_results.csv")

    def one(m, v=None):
        return d[(d.method == m) & (d.variant.isna() if v is None else (d.variant == v))].iloc[0]

    def row(label, cls, r, sd=None):
        def cell(c, fmt=f3, nd=None):
            if nd is not None:
                return f"{r[c]:.{nd}f} ± {sd[c]:.{nd}f}" if sd is not None else f"{r[c]:.{nd}f}"
            return pm(r[c], sd[c]) if sd is not None else fmt(r[c])
        lim = f"{int(r.joint_limit_violations)} / {int(r.n_waypoints)}" if sd is None else f"{r.joint_limit_violations:.0f} / {int(r.n_waypoints)}"
        return [label, cls, cell("cartesian_rmse_mm"), cell("cartesian_max_error_mm"), lim, cell("min_sigma2_mm_per_rad", nd=1), cell("max_condition_number", nd=2),
                (f"{r.trajectory_completion_pct:.1f} %"), cell("compute_time_us_per_waypoint")]
    data["c"] = [row("Analytic", "A", one("Analytic")), row("DLS (adaptive)", "B", one("DLS_adaptive")), row("Pseudoinverse", "B", one("Pseudoinverse")),
                 row("Null-space", "B", one("NullSpace")), row("ANN (5 seeds, mean ± SD)", "A", one("ANN", "mean_over_5_seeds"), one("ANN", "sd_over_5_seeds")),
                 row("ANN + FABRIK (5 seeds, mean ± SD)", "A", one("ANN_FABRIK", "mean_over_5_seeds"), one("ANN_FABRIK", "sd_over_5_seeds"))]
    ph = pd.read_csv(RES / "phase_d" / "phase_d_summary.csv")
    cand = set(json.loads((RES / "phase_d" / "hardware_candidate_runs.json").read_text())["runs"].values())
    short = {"step-acceleration limit exceeded": "step-acceleration limit (assumed)"}
    rows = []
    for _, r in ph.iterrows():
        ok = bool(r.passes_all_simulation_safety_gates)
        why = "" if ok else short.get(str(r.failed_gates), "joint limits / planning margin")
        rows.append([r.run, int(r.total_steps), f3(r.step_model_rms_error_mm), f3(r.mujoco_waypoint_rms_error_mm), f3(r.mujoco_waypoint_max_error_mm), ok, why, r.run in cand])
    data["d"] = rows
    data["built"] = str(date.today())
    flat = list(data["t"])
    for key in ("q", "e", "s"):
        for k in "ADNRF":
            v = data[key][k]
            flat += [x for r in v for x in r] if key == "q" else list(v)
    for key in ("pd", "pm"):
        flat += data[key][0] + data[key][1]
    h = 0
    for v in flat:
        h = (h * 31 + int(v)) & 0xFFFFFFFF
    data["ck"] = h
    page = HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"index.html {len(page.encode()) / 1024:.1f} KB")


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>3R ROBOT drawing arm - IK comparison, Phase C/D results</title>
<meta name="robots" content="noindex">
<style>
:root{--bg:#fff;--ink:#1f2328;--mut:#5b636d;--line:#e3e6ea;--card:#f6f7f9;--warn:#fff4d6;--warnb:#f2a600;--grid:#e6e8eb;--ax:#9aa1a9;--bad:#b42318}
@media(prefers-color-scheme:dark){:root{--bg:#14161a;--ink:#e8eaed;--mut:#a3aab3;--line:#2b3037;--card:#1c2025;--warn:#2b2412;--warnb:#f2a600;--grid:#2a2f35;--ax:#6f7882;--bad:#ff8a7d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:20px 16px 56px}h1{font-size:24px;margin:8px 0 4px}h2{font-size:18px;margin:36px 0 8px}h3{font-size:15px;margin:18px 0 6px}
p{margin:6px 0}.mut{color:var(--mut)}.small{font-size:13px}
.banner{background:var(--warn);border-left:4px solid var(--warnb);padding:10px 14px;border-radius:4px;margin:14px 0}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px 24px;margin:14px 0;padding:0;list-style:none}.facts b{font-size:20px;display:block}
.tw{overflow-x:auto;border:1px solid var(--line);border-radius:6px}table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:var(--card);font-weight:600;white-space:normal;vertical-align:bottom}tr:last-child td{border-bottom:0}
td.t,th.t{text-align:left;white-space:normal}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:baseline}
.ok{color:#1a7f37}.no{color:var(--bad);font-weight:600}@media(prefers-color-scheme:dark){.ok{color:#56d364}}
.cc{position:relative;margin:8px 0}svg{display:block;width:100%;height:auto;touch-action:pan-y}.tip{position:absolute;pointer-events:none;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.18);display:none;z-index:2;white-space:nowrap}
.lg{display:flex;flex-wrap:wrap;gap:4px 14px;margin:6px 0 2px}.lg button,.tabs button{font:inherit;font-size:13px;color:var(--ink);background:none;border:1px solid transparent;border-radius:14px;padding:2px 9px;cursor:pointer}
.lg button[aria-pressed=false]{opacity:.4;text-decoration:line-through}.lg button:hover,.tabs button:hover{border-color:var(--line)}.tabs{display:flex;gap:6px;margin:6px 0}.tabs button[aria-pressed=true]{background:var(--card);border-color:var(--ax)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:760px){.grid2{grid-template-columns:1fr}}.card{background:var(--card);border-radius:6px;padding:10px 14px}.card h3{margin:0 0 4px}
ul{padding-left:20px;margin:6px 0}li{margin:3px 0}code{font:12.5px ui-monospace,Menlo,monospace;background:var(--card);padding:1px 4px;border-radius:3px}
text{fill:var(--mut);font:11px system-ui,sans-serif}.cap{font-size:13px;color:var(--mut);margin:2px 0 8px}
</style></head><body><main>
<h1>3R drawing arm writes ROBOT - inverse-kinematics comparison</h1>
<p class="mut">Phase C (six IK methods) and Phase D (stepper layer + MuJoCo). Planar 3R, L1 = 120 mm, L2 = 100 mm, pen-tip offset 57.5 mm (provisional), 4961 waypoints, 81.7 s.</p>
<div class="banner"><b>Computational and simulated results only.</b> No physical experiment has been performed and nothing on this page is hardware validation. "Computational" = mathematical evaluation of the joint trajectories; "simulated" = step-command model and MuJoCo with an <i>assumed</i> surrogate servo. No method is declared the winner.</div>
<ul class="facts"><li><b>6</b>IK methods</li><li><b>14</b>simulated runs (ANN and ANN+FABRIK x 5 seeds)</li><li><b>4</b>run types exported as Arduino tables (only runs that pass every simulation gate)</li><li><b>316 / 316</b>file-consistency checks</li></ul>

<h2>1. Phase C - six IK methods on the same path <span class="mut small">(computational)</span></h2>
<p class="small mut">Same path, home start, geometry, pen offset, limits (q1 ±90°, q2 ±125°, q3 ±90°; planning margin 5°), Y ≥ 20 mm, elbow branch, sampling and metrics. <b>Class A</b>: pose-based, take the pen-link angle φ3 from the Phase B offline plan. <b>Class B</b>: position-only 2×3 Jacobian methods that resolve the redundancy online from the home pose.</p>
<div class="tw"><table id="tc"></table></div>
<p class="cap">Completion = share of the path before the first waypoint that is not "solved" (error &lt; 1e-3 mm, inside the planning limits, Y ≥ 20, right branch). The ANN is a regressor and never reaches 1e-3 mm, so its completion is 0 % by this strict definition; 6.6 % of its waypoints are within the assumed 0.5 mm practical tolerance. DLS equals the pseudoinverse here because the damping never engages (σ2 stays above its threshold). Times are Python/NumPy on the simulation PC, not Arduino.</p>

<h3>Joint angles along the path</h3>
<div class="tabs" id="jt" role="group" aria-label="joint"></div>
<div class="cc" id="cj"></div>
<p class="cap">Dashed lines: operating limit (grey) and 5° planning limit (red). DLS and the pseudoinverse give the same trajectory and leave the operating limits on 3143 of 4961 waypoints (q3 drifts out). Display decimated: every 40th waypoint.</p>

<div class="grid2"><div><h3>Cartesian error of the IK solution</h3><div class="cc" id="ce"></div><p class="cap">Log scale, maximum within each 40-waypoint window. Analytic ≈ 1e-13 mm; ANN (seed 4) ≈ 0.4-3 mm.</p></div>
<div><h3>Smallest singular value σ2 of the 2×3 Jacobian</h3><div class="cc" id="cs"></div><p class="cap">Higher is farther from a singularity; all methods stay far above both thresholds.</p></div></div>

<h2>2. Phase D - step commands and MuJoCo <span class="mut small">(simulated)</span></h2>
<p class="small mut">4096 half-steps per output revolution (config value; measured on one motor only), cumulative counts from home, nearest-half-step quantisation, ideal lossless stepping, backlash 0. MuJoCo runs the full trajectory through position actuators driven by the step events (assumed surrogate servo: natural frequency 300 rad/s, damping ratio 1).</p>
<div class="tw"><table id="td"></table></div>
<p class="cap">Pen error in mm at the waypoints, against the desired Phase B path. The gates include joint limits in step space, Y ≥ 20, workspace, step-rate and step-acceleration limits (the last two are assumed values). The ANN seeds' errors are their own regression error.</p>

<h3>Desired path and the pen path simulated in MuJoCo for DLS / pseudoinverse</h3>
<div class="cc" id="cp"></div>
<p class="cap">Y forward, X right. The DLS / pseudoinverse trajectory leaves the joint limits and the simulated pen deviates by up to 32.5 mm. Analytic, null-space and ANN+FABRIK stay within 0.24 mm of the desired path at the waypoints, which is not distinguishable at this scale.</p>

<h3>MuJoCo replay <span class="mut small">(simulated)</span></h3>
<div class="grid2">
<div><video controls preload="metadata" playsinline width="960" height="720" style="width:100%;height:auto;border-radius:6px;background:#000" src="ROBOT_MuJoCo_Analytic.mp4"></video><p class="cap">MuJoCo render with the CAD meshes: the Analytic run replayed from the 1 kHz log at 4x speed. Grey = desired path, blue = simulated pen trail.</p></div>
<div><video controls preload="metadata" playsinline width="960" height="720" style="width:100%;height:auto;border-radius:6px;background:#000" src="ROBOT_pen_trails_comparison.mp4"></video><p class="cap">Pen trails from the 100 Hz MuJoCo logs: Analytic, Null-space, ANN (seed 4) and DLS (clamped at the joint limits).</p></div></div>
<p class="cap">Both videos are simulation only: MuJoCo with an assumed surrogate servo and step-quantised commands. They are not physical recordings.</p>

<h2>3. Candidates for the physical test <span class="mut small">(not a ranking, not hardware validation)</span></h2>
<div class="grid2">
<div class="card"><h3>Analytic</h3><p class="small">Machine-precision error, 0 limit violations, gates pass, MuJoCo waypoint RMS 0.08 mm. Depends on the offline φ3 plan; backlash and unmeasured parameters can dominate the physical error.</p></div>
<div class="card"><h3>Null-space</h3><p class="small">0 limit violations, gates pass, MuJoCo RMS 0.08 mm; chooses its own redundancy online. Only about 1 deg inside the 5° planning margin at its closest; gain fixed a priori.</p></div>
<div class="card"><h3>ANN (seed 4, median)</h3><p class="small">Gates pass for seeds 0, 2, 4; MuJoCo RMS 1.65 mm is the ANN's own error. Seeds 1 and 3 fail the acceleration gate; the first interval contains a start-pose catch-up burst.</p></div>
<div class="card"><h3>ANN + FABRIK (seed 4)</h3><p class="small">ANN initial guess refined to 1e-3 mm; the step plan equals the Analytic one, so it inherits its limitations and adds nothing on this path.</p></div></div>
<p class="small mut">Three of the four candidates give almost the same joint path, so a hardware comparison between them mainly tests the open-loop mechanics, not the IK.</p>

<h2>4. Open issues and what has to be measured</h2>
<ul class="small"><li>DLS and the pseudoinverse fail the joint-limit gates for this position-only formulation; they are not exported. This is not a statement about those methods in general.</li>
<li>The Arduino sketch has never been compiled for the Mega 2560 (no AVR toolchain here) or run on the robot; it was exercised against a mock Arduino API on a PC (16 of 16 scenarios).</li>
<li>Assumed or provisional: step-rate and acceleration limits, backlash (0 in the baseline), servo stiffness, pen-tip offset, zero offsets. 4096 half-steps/rev was measured on one motor only.</li>
<li>Two derivative definitions are used: metrics follow the Phase B segment definition; the CSV <code>dq/ddq</code> columns are central differences.</li></ul>
<p class="small"><b>To measure before comparing with hardware:</b> half-steps per revolution of all three motors (links attached), joint directions, backlash, zero offsets, home repeatability, maximum step rate and start-up acceleration, link lengths and pen-tip offset, pen seating play and friction, paper registration, supply voltage under load, Arduino step lateness.</p>
<p class="cap">Built <span id="bd"></span>. Series on this page are decimated for display; full-resolution CSVs, the 15-page report, Arduino command files, MuJoCo logs, templates and source are in the results package (3R_ROBOT_PhaseC_PhaseD_Results.zip).</p>
</main>
<script>
const D=__DATA__;
(()=>{let h=0;const add=a=>a.forEach(v=>{h=(Math.imul(h,31)+v)>>>0});add(D.t);for(const k of ["q","e","s"])for(const m of "ADNRF"){const v=D[k][m];k==="q"?v.forEach(add):add(v)}add(D.pd[0]);add(D.pd[1]);add(D.pm[0]);add(D.pm[1]);D.ok=(h===D.ck);D.h=h;
const dq=a=>a.map(v=>v/10);D.t=dq(D.t);for(const m of "ADNRF"){D.q[m]=D.q[m].map(dq);D.e[m]=dq(D.e[m]);D.s[m]=dq(D.s[m])}D.pd=D.pd.map(dq);D.pm=D.pm.map(dq)})();
const COL={A:"#257de0",D:"#f47230",P:"#00b894",N:"#f2a600",R:"#ee7fac",F:"#008a17"};
const LAB={A:"Analytic",D:"DLS (adaptive)",P:"Pseudoinverse",N:"Null-space",R:"ANN (seed 4)",F:"ANN+FABRIK (seed 4)"};
const DASH={P:"6 4",F:"2 3"};
const $=s=>document.querySelector(s);
document.getElementById("bd").textContent=D.built+" · data checksum "+D.h+(D.ok?" (verified in your browser)":" (MISMATCH - data was altered)");
function nice(lo,hi,n){const r=(hi-lo)||1,s=Math.pow(10,Math.floor(Math.log10(r/n))),e=r/n/s,k=e>5?10:e>2?5:e>1?2:1,st=k*s,t=[];for(let v=Math.ceil(lo/st)*st;v<=hi+st*1e-6;v+=st)t.push(+v.toFixed(10));return t}
function tbl(el,head,rows,tf){$(el).innerHTML="<thead><tr>"+head.map((h,i)=>`<th class="${i?'':'t'}">${h}</th>`).join("")+"</tr></thead><tbody>"+rows.map(tf).join("")+"</tbody>"}
const CK={"Analytic":"A","DLS (adaptive)":"D","Pseudoinverse":"P","Null-space":"N"};
tbl("#tc",["Method","Cartesian RMSE [mm]","Max error [mm]","Outside operating limits [waypoints]","Min σ2 [mm/rad]","Max cond. σ1/σ2","Completion","Time / waypoint [µs]"],D.c,
 r=>{const k=CK[r[0]]||(r[0].startsWith("ANN +")?"F":"R");return `<tr><td><span class="sw" style="background:${COL[k]}"></span>${r[0]}<br><span class="mut small">${r[1]==="A"?"Class A, pose-based":"Class B, position-only"}</span></td>`+r.slice(2).map(v=>`<td>${v}</td>`).join("")+"</tr>"});
tbl("#td",["Run","Half-steps","Step-model pen RMS [mm]","MuJoCo pen RMS [mm]","MuJoCo pen max [mm]","Simulation gates","Exported to Arduino"],D.d,
 r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td><td>${r[3]}</td><td>${r[4]}</td><td class="t ${r[5]?'ok':'no'}">${r[5]?"✓ pass":"✗ fail - "+r[6]}</td><td>${r[7]?"yes":"no"}</td></tr>`);
function chart(root,o){
  const W=o.w||520,H=o.h||300,m={l:o.ml||48,r:12,t:10,b:34},pw=W-m.l-m.r,ph=H-m.t-m.b;
  const el=$(root);el.innerHTML='<div class="lg"></div><svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+o.aria+'"></svg><div class="tip"></div>';
  const lg=el.querySelector(".lg"),svg=el.querySelector("svg"),tip=el.querySelector(".tip"),on={};
  o.s.forEach(s=>{on[s.id]=true;const b=document.createElement("button");b.setAttribute("aria-pressed","true");b.innerHTML=`<span class="sw" style="background:${s.c}"></span>${s.n}`;b.onclick=()=>{on[s.id]=!on[s.id];b.setAttribute("aria-pressed",on[s.id]);draw()};lg.appendChild(b)});
  function draw(){
    const vis=o.s.filter(s=>on[s.id]);let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
    const xs=o.xy?null:o.x;
    (vis.length?vis:o.s).forEach(s=>{const X=o.xy?s.x:xs;X.forEach(v=>{x0=Math.min(x0,v);x1=Math.max(x1,v)});s.y.forEach(v=>{y0=Math.min(y0,v);y1=Math.max(y1,v)})});
    (o.h2||[]).forEach(h=>{if(!o.fit){y0=Math.min(y0,h.v);y1=Math.max(y1,h.v)}});
    if(o.ylim){y0=o.ylim[0];y1=o.ylim[1]}else{const p=(y1-y0)*0.05||1;y0-=p;y1+=p;if(o.zero)y0=0}
    if(o.xy){const cx=(x0+x1)/2,cy=(y0+y1)/2,sc=Math.max((x1-x0)/pw,(y1-y0)/ph);x0=cx-pw*sc/2;x1=cx+pw*sc/2;y0=cy-ph*sc/2;y1=cy+ph*sc/2}
    const X=v=>m.l+(v-x0)/(x1-x0)*pw,Y=v=>m.t+ph-(v-y0)/(y1-y0)*ph;let g="";
    const yt=o.log?nice(Math.ceil(y0),Math.floor(y1),6).filter(Number.isInteger):nice(y0,y1,5),xt=nice(x0,x1,o.xy?6:8);
    yt.forEach(v=>{g+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${m.l-6}" y="${Y(v)+4}" text-anchor="end">${o.log?"1e"+v:+v.toPrecision(4)}</text>`});
    xt.forEach(v=>{g+=`<line y1="${m.t}" y2="${m.t+ph}" x1="${X(v)}" x2="${X(v)}" stroke="var(--grid)"/><text x="${X(v)}" y="${H-m.b+15}" text-anchor="middle">${v}</text>`});
    g+=`<line x1="${m.l}" x2="${m.l}" y1="${m.t}" y2="${m.t+ph}" stroke="var(--ax)"/><line x1="${m.l}" x2="${W-m.r}" y1="${m.t+ph}" y2="${m.t+ph}" stroke="var(--ax)"/>`;
    g+=`<text x="${m.l+pw/2}" y="${H-4}" text-anchor="middle">${o.xl}</text><text transform="translate(12 ${m.t+ph/2}) rotate(-90)" text-anchor="middle">${o.yl}</text>`;
    (o.h2||[]).forEach(h=>{if(h.v>=y0&&h.v<=y1)g+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(h.v)}" y2="${Y(h.v)}" stroke="${h.c}" stroke-dasharray="5 4" stroke-width="1"/><text x="${W-m.r-2}" y="${Y(h.v)+(h.d===undefined?-3:h.d)}" text-anchor="end" style="fill:${h.c}">${h.l}</text>`});
    vis.forEach(s=>{const Xs=o.xy?s.x:xs;g+=`<polyline fill="none" stroke="${s.c}" stroke-width="${s.w||1.4}" ${DASH[s.id]?`stroke-dasharray="${DASH[s.id]}"`:""} stroke-linejoin="round" points="${Xs.map((v,i)=>X(v).toFixed(1)+","+Y(s.y[i]).toFixed(1)).join(" ")}"/>`});
    g+=`<line id="ch" y1="${m.t}" y2="${m.t+ph}" stroke="var(--ax)" style="display:none"/>`;svg.innerHTML=g;
    if(o.xy)return;
    const ch=svg.querySelector("#ch");
    svg.onpointermove=e=>{const r=svg.getBoundingClientRect(),px=(e.clientX-r.left)/r.width*W;let v=x0+(px-m.l)/pw*(x1-x0),i=0,bd=1e9;xs.forEach((q,j)=>{const d=Math.abs(q-v);if(d<bd){bd=d;i=j}});
      if(px<m.l||px>W-m.r){svg.onpointerleave();return}
      ch.style.display="";ch.setAttribute("x1",X(xs[i]));ch.setAttribute("x2",X(xs[i]));
      tip.innerHTML=`<b>t = ${xs[i]} s</b><br>`+vis.map(s=>`<span class="sw" style="background:${s.c}"></span>${s.n}: ${o.f?o.f(s.y[i]):s.y[i]}`).join("<br>");tip.style.display="block";
      const tx=X(xs[i])/W*r.width,tw=tip.offsetWidth;tip.style.left=Math.max(0,Math.min(r.width-tw,tx+10))+"px";tip.style.top=(m.t+10)+"px"};
    svg.onpointerleave=()=>{ch.style.display="none";tip.style.display="none"};
  }
  draw();
}
const ids=["A","D","P","N","R","F"],src={A:"A",D:"D",P:"D",N:"N",R:"R",F:"F"};
const series=(get)=>ids.map(k=>({id:k,n:LAB[k],c:COL[k],y:get(src[k])}));
const LIM=[[90,85],[125,120],[90,85]];
function joint(j){chart("#cj",{x:D.t,s:series(k=>D.q[k][j]),xl:"time [s]",yl:"q"+(j+1)+" [deg]",aria:"Joint angle q"+(j+1)+" versus time for the six methods",w:900,h:320,
  h2:[1,-1].flatMap(b=>[{v:b*LIM[j][0],c:"var(--ax)",l:b>0?"operating limit":"",d:-3},{v:b*LIM[j][1],c:"#c0392b",l:b>0?"planning limit":"",d:12}]),f:v=>v+"°"})}
$("#jt").innerHTML=["q1","q2","q3"].map((q,j)=>`<button aria-pressed="${j==0}" data-j="${j}">${q}</button>`).join("");
$("#jt").onclick=e=>{const b=e.target.closest("button");if(!b)return;[...$("#jt").children].forEach(x=>x.setAttribute("aria-pressed",x===b));joint(+b.dataset.j)};
joint(0);
chart("#ce",{x:D.t,s:series(k=>D.e[k]),xl:"time [s]",yl:"error [mm]",log:true,ylim:[-15,1.5],aria:"Cartesian error of the IK solution versus time, log scale",f:v=>Math.pow(10,v).toExponential(2)+" mm"});
chart("#cs",{x:D.t,s:series(k=>D.s[k]),xl:"time [s]",yl:"σ2 [mm/rad]",zero:true,aria:"Smallest singular value versus time",f:v=>v+" mm/rad",
  h2:[{v:10,c:"var(--ax)",l:"near-singular 10"},{v:1,c:"#c0392b",l:"singular 1"}],fit:true});
chart("#cp",{xy:true,w:900,h:420,ml:48,xl:"X [mm]",yl:"Y [mm]",aria:"Desired ROBOT path and the pen path simulated in MuJoCo for the DLS and pseudoinverse trajectory",
  s:[{id:"G",n:"Desired path (Phase B)",c:"var(--ax)",x:D.pd[0],y:D.pd[1],w:2.2},{id:"D",n:"MuJoCo pen path, DLS / pseudoinverse",c:COL.D,x:D.pm[0],y:D.pm[1],w:1.2}]});
</script></body></html>
"""

if __name__ == "__main__":
    main()
