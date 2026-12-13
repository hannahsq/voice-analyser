r"""D-253: on real sustained vowels, which leg of the round trip limits E1, the tract or the pulse? See decisions.md D-253.

An error budget by oracles. For each recording, each leg's estimate (D-249's tract head, D-247's KT pulse head, as E1
reads them) is replaced by the best that leg can do within its own parameterisation, fitted by analysis-by-synthesis
to the recording: the tract by Nelder-Mead over the tube's shape terms starting from the head's estimate, the pulse by
Nelder-Mead over the first K principal components of D-244's training cycles added to the head's estimate. Both are
fitted on the first half of E1's measurement span and scored on the second half (so a leg's oracle can't fit noise it
is then scored on); every arm, the estimates included, is scored on that same second half.

Arms per recording and trunk (pulse seed 243):
    PP   both estimates
    TA   the tract fitted, the pulse estimated          (drop PP - TA: what the tract leg costs)
    PA   the pulse fitted, the tract estimated          (drop PP - PA: what the pulse leg costs)
    BA   both fitted (from TA's tract and PA's pulse)   (what the render model can reach with good estimates)
    TF   the tract fitted to the recording's whole-cycle F1-F3 (D-251), the pulse estimated (reported)

    python scripts/analysis/d253_error_budget.py feas     (5 recordings, timings and a sanity print)
    python scripts/analysis/d253_error_budget.py run      (CPU pool; one json per recording)
    python scripts/analysis/d253_error_budget.py report
D-246's settings choose the trunks and inputs (D246_TRUNKS, D246_D238, D246_PULSE, D222_CACHE); the defaults are D-249's
B+I heads. A rerun on v3.1 (if D-252 moves R1 there) sets D253_CACHE and D253_REP to new paths.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("D222_CACHE", str(ROOT / "cache/d249/d222"))
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d246_real_round_trip as E1  # noqa: E402

CACHE = Path(os.environ.get("D253_CACHE", ROOT / "cache/d253"))
REP = Path(os.environ.get("D253_REP", ROOT / "reports/analysis/d253"))
WORKERS = int(os.environ.get("D253_WORKERS", 16))
N_CELL = int(os.environ.get("D253_N_CELL", 20))  # recordings per recorded sex x vowel, normal pitch
K_PC = 8
SEED = 243
IT_T, IT_P, IT_B = 400, 400, 600  # Nelder-Mead evaluations per fit
T_KEYS = ("q1", "q2", "Ln", "lratio", "las")
C_KEYS = ("lc", "rc", "lsc", "acr")  # only when the head predicts a constriction
THRESH, BAR, N_BOOT = 0.3, 3.87, 2000
REF = ROOT / "cache/d251/measure.json"


def _basis():
    Tt = dict(np.load(ROOT / "cache/d244/truth_train.npz"))
    A = E1.D8._shape(Tt["area"][np.all(np.isfinite(Tt["area"]), 1)])
    A = A - A.mean(0)
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    sd = s[:K_PC] / np.sqrt(len(A))
    return vt[:K_PC], sd


def _select():
    files, rows = E1._rows()
    by = {}
    for j in rows:
        a, person, sex, v, p = files[j]
        if p == "n":
            by.setdefault((sex, v), []).append(j)
    sel = sorted(j for js in by.values() for j in js[:N_CELL])
    return files, sel


def _ref():
    out = {}
    for r in json.loads(REF.read_text()):
        out[(r["person"], r["v"], r["p"])] = r["cycle"]
    return out


def _one(args):
    j, f, prm0, cyc0, f0fr, basis, sd, ref, tk = args
    out = CACHE / "score" / f"{tk}_{j:04d}.json"
    if out.exists():
        return
    from scipy.optimize import minimize
    from d202_resynth_source import nominal_glottis
    from voice_analyser_synth.synth import interactive as isrc
    P, D41, E = E1.P, E1.D41, E1.E
    a, person, sex, v, p = f
    res = {"rec": a, "person": person, "sex": sex, "vowel": v, "pitch": p, "trunk": tk}
    t_start = time.time()
    c = E1.S8.cut(a, v, p)
    if c is None or prm0 is None or cyc0 is None or not np.all(np.isfinite(cyc0)):
        res["error"] = "input"
        out.write_text(json.dumps(res))
        return
    n = int(P.FS)
    y = np.asarray(c[0], float)[:n]
    f0s = E1.refine_f0(y, E1._f0_track(f0fr, n))
    mid = float(np.mean(P.MEAS))
    H_fit = D41.harm_track(y, f0s, P.MEAS[0], mid)
    H_sc = D41.harm_track(y, f0s, mid, P.MEAS[1])
    ph = ((np.cumsum(f0s) / P.FS) % 1.0) * len(cyc0)
    keys = list(T_KEYS) + (list(C_KEYS) if prm0.get("con", 0) > 0.5 else [])

    def render(prm, cyc):
        try:
            g = nominal_glottis(float(prm["Ln"]))
            r = isrc.tract_responses(E._shape(prm), P.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
            cyc = np.maximum(cyc, 0)
            area = np.interp(ph, np.arange(len(cyc) + 1), np.r_[cyc, cyc[0]]) / max(cyc.max(), 1e-12) * g.peak_area_cm2
            yh = P.rerender(area, r, g, n)
            return yh if np.all(np.isfinite(yh)) else None
        except Exception:  # noqa: BLE001
            return None

    def mis(yh, half):
        if yh is None:
            return None
        t0, t1, (b, hs) = (P.MEAS[0], mid, H_fit) if half == "fit" else (mid, P.MEAS[1], H_sc)
        a_, _ = D41.harm_track(yh, f0s, t0, t1)
        k = min(len(a_), len(b))
        return E1._dmis(a_[:k], b[:k], hs[:k])

    def poles3(prm):
        try:
            return [float(x) for x in E._poles4(E._shape(prm), E._fmax())[:3]]
        except Exception:  # noqa: BLE001 - recorded as missing
            return [float("nan")] * 3

    def prm_of(x):
        q = dict(prm0)
        q.update({k: float(x_) for k, x_ in zip(keys, x)})
        return q

    def cyc_of(cvec):
        return cyc0 + basis.T @ cvec

    def loss(yh):
        m = mis(yh, "fit")
        return 1e3 if m is None or not np.isfinite(m["lo"]) else m["lo"]

    def nm(fun, x0, steps, it):
        simplex = np.vstack([x0] + [x0 + np.eye(len(x0))[i] * steps[i] for i in range(len(x0))])
        r = minimize(fun, x0, method="Nelder-Mead", options={"maxfev": it, "initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-3})
        return r.x, float(r.fun), int(r.nfev)

    x0 = np.array([prm0[k] for k in keys], float)
    tsteps = np.array([0.1 if k in ("q1", "q2") else 0.5 if k == "Ln" else 0.05 if k in ("lratio", "las") else
                       0.1 * max(abs(prm0[k]), 0.1) for k in keys])
    psteps = 0.5 * sd
    arms = {"PP": (prm0, cyc0)}
    xt, lt, nt = nm(lambda x: loss(render(prm_of(x), cyc0)), x0, tsteps, IT_T)
    arms["TA"] = (prm_of(xt), cyc0)
    cp, lp, np_ = nm(lambda cv: loss(render(prm0, cyc_of(cv))), np.zeros(K_PC), psteps, IT_P)
    arms["PA"] = (prm0, cyc_of(cp))
    xb0 = np.r_[xt, cp]
    nk = len(keys)
    xb, lb, nb = nm(lambda z: loss(render(prm_of(z[:nk]), cyc_of(z[nk:]))), xb0, np.r_[tsteps, psteps], IT_B)
    arms["BA"] = (prm_of(xb[:nk]), cyc_of(xb[nk:]))
    tgt = ref.get((person, v, p)) if ref else None
    if tgt is not None and np.all(np.isfinite(tgt)):
        def ferr(x):
            try:
                fp = E._poles4(E._shape(prm_of(x)), E._fmax())[:3]
                return float(np.sqrt(np.mean((1200 * np.log2(fp / np.array(tgt))) ** 2))) if np.all(np.isfinite(fp)) else 1e4
            except Exception:  # noqa: BLE001
                return 1e4
        xf, lf, _ = nm(ferr, x0, tsteps, IT_T)
        arms["TF"] = (prm_of(xf), cyc0)
        res["TF_cents"] = lf
        res["TF_F"] = poles3(prm_of(xf))
        res["ref_F"] = [float(x) for x in tgt]
    for arm, (prm, cyc) in arms.items():
        yh = render(prm, cyc)
        res[arm] = mis(yh, "score")
        res[f"{arm}_fit"] = mis(yh, "fit")
    m = E1.floor_misfit(y, f0s)
    res["floor"] = m
    res["head_F"] = poles3(prm0)
    res["TA_F"] = poles3(arms["TA"][0])
    res["TA_prm"] = {k: arms["TA"][0][k] for k in keys}
    res["nfev"] = [nt, np_, nb]
    res["seconds"] = time.time() - t_start
    out.write_text(json.dumps(res))


def _jobs(sel=None):
    files, rows = _select()
    if sel is not None:
        rows = rows[:sel]
    tr = E1._tracts()
    pul = E1._pulses(E1.D238 / "feats_flip.npz")
    z = np.load(E1.D238 / "trunk.npz")
    basis, sd = _basis()
    ref = _ref() if REF.exists() else {}
    jobs = []
    for tk in E1.TRUNKS:
        for j in rows:
            jobs.append((j, files[j], tr[tk][j], pul[(tk, SEED)][j], z[f"f0_{tk}"][j], basis, sd, ref, tk))
    return jobs


def feas():
    global CACHE
    CACHE = ROOT / "scratchpad/d253/feas"
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = _jobs(sel=3)[:3]
    for jb in jobs:
        _one(jb)
        r = json.loads((CACHE / "score" / f"{jb[8]}_{jb[0]:04d}.json").read_text())
        print(f"{r.get('vowel')} {r.get('sex')}: {r.get('seconds', 0):.0f} s; nfev {r.get('nfev')}; "
              + ", ".join(f"{k} {r[k]['lo']:.2f} (fit {r[k + '_fit']['lo']:.2f})" for k in ("PP", "TA", "PA", "BA", "TF")
                          if isinstance(r.get(k), dict)), flush=True)


def run():
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = [jb for jb in _jobs() if not (CACHE / "score" / f"{jb[8]}_{jb[0]:04d}.json").exists()]
    print(f"run: {len(jobs)} fits on {WORKERS} workers", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, _ in enumerate(ex.map(_one, jobs, chunksize=1)):
            if (k + 1) % 20 == 0:
                print(f"  {k + 1} / {len(jobs)}", flush=True)
    print("run: done", flush=True)


def _boot(d, person, rng):
    ok = np.isfinite(d)
    d, person = d[ok], person[ok]
    up = np.unique(person)
    idx = {p: np.flatnonzero(person == p) for p in up}
    bs = [np.median(d[np.concatenate([idx[p] for p in rng.choice(up, len(up))])]) for _ in range(N_BOOT)]
    return [float(np.median(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def report():
    rng = np.random.default_rng(253)
    REP.mkdir(parents=True, exist_ok=True)
    J = {"trunks": {}}
    L = [f"D-253: error budget of E1 by oracles (pulse seed {SEED}); fitted on the first half of E1's span, every arm scored on "
         "the second; median harmonic misfit below 2.5 kHz (dB); excess = sqrt(arm^2 - floor^2)."]
    for tk in E1.TRUNKS:
        S = [json.loads(f.read_text()) for f in sorted((CACHE / "score").glob(f"{tk}_*.json"))]
        S = [s for s in S if "error" not in s and isinstance(s.get("PP"), dict)]
        if not S:
            continue
        person = np.array([s["person"] for s in S])
        sex, vow = (np.array([s[k] for s in S]) for k in ("sex", "vowel"))
        col = lambda k: np.array([s[k]["lo"] if isinstance(s.get(k), dict) and s[k].get("lo") is not None else np.nan for s in S], float)  # noqa: E731
        fl = col("floor")
        ex = lambda x: np.sqrt(np.maximum(x ** 2 - fl ** 2, 0.0))  # noqa: E731
        g = {a: col(a) for a in ("PP", "TA", "PA", "BA", "TF")}
        dT, dP = g["PP"] - g["TA"], g["PP"] - g["PA"]
        G = {"n": len(S), "median": {a: float(np.nanmedian(x)) for a, x in g.items()},
             "excess": {a: _boot(ex(x), person, rng) for a, x in g.items()},
             "drop_T": _boot(dT, person, rng), "drop_P": _boot(dP, person, rng), "dT_minus_dP": _boot(dT - dP, person, rng),
             "drop_TF": _boot(g["PP"] - g["TF"], person, rng), "by": {}}
        for s_ in np.unique(sex):
            for v_ in np.unique(vow):
                m = (sex == s_) & (vow == v_)
                G["by"][f"{s_}_{v_}"] = {"n": int(m.sum()), **{a: float(np.nanmedian(ex(x)[m])) for a, x in g.items()},
                                         "drop_T": float(np.nanmedian(dT[m])), "drop_P": float(np.nanmedian(dP[m]))}
        tl = G["dT_minus_dP"][0] >= THRESH and G["dT_minus_dP"][1] > 0
        pl = G["dT_minus_dP"][0] <= -THRESH and G["dT_minus_dP"][2] < 0
        G["reading"] = "tract-limited" if tl else "pulse-limited" if pl else "both legs"
        G["reachable"] = G["excess"]["BA"][0] <= BAR
        J["trunks"][tk] = G
        e = G["excess"]
        L += ["", f"{tk} ({len(S)} recordings, {len(np.unique(person))} speakers): excess beyond the floor, median [95 % over speakers]:",
              "   " + "; ".join(f"{a} {e[a][0]:.2f} [{e[a][1]:.2f}, {e[a][2]:.2f}]" for a in ("PP", "TA", "PA", "BA", "TF")),
              f"   drops (paired): tract PP-TA {G['drop_T'][0]:+.2f} [{G['drop_T'][1]:+.2f}, {G['drop_T'][2]:+.2f}]; pulse PP-PA "
              f"{G['drop_P'][0]:+.2f} [{G['drop_P'][1]:+.2f}, {G['drop_P'][2]:+.2f}]; difference {G['dT_minus_dP'][0]:+.2f} "
              f"[{G['dT_minus_dP'][1]:+.2f}, {G['dT_minus_dP'][2]:+.2f}]; formant-fitted tract PP-TF {G['drop_TF'][0]:+.2f}",
              "   by recorded sex and vowel (excess PP / TA / PA / BA / TF; drops tract / pulse):"]
        for k, b in G["by"].items():
            L.append(f"     {k} (n {b['n']}): " + " / ".join(f"{b[a]:.2f}" for a in ("PP", "TA", "PA", "BA", "TF"))
                     + f"; {b['drop_T']:+.2f} / {b['drop_P']:+.2f}")
        L.append(f"   reading: {G['reading']}; both oracles within the bar ({BAR} dB): {G['reachable']}")
    rd = {G["reading"] for G in J["trunks"].values()}
    J["verdict"] = rd.pop() if len(rd) == 1 else "trunks disagree"
    L += ["", f"Verdict (both trunks): {J['verdict']}; the render model reaches the bar with both legs fitted: "
          f"{all(G['reachable'] for G in J['trunks'].values())}"]
    (REP / "d253.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    (REP / "d253.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"feas": feas, "run": run, "report": report}[sys.argv[1]]()
