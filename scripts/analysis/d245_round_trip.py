r"""D-245: does the voice still re-render when both the tract and the pulse are estimated? (R1's dry run.)

D-223's evaluation clips in four versions (stationary; D-236's vibrato, drift and fast glides). Tract: D-222's L+F
head on the clip-mean unaugmented trunk state (as D-241). Pulse: D-244's W1 (teacher's recipe, 40 epochs) and
amendment 1's W3L (3e-4, 80 epochs), LS1, seeds 243 and 244, same trunk as the tract. Every clip is re-rendered by the
coupled renderer and scored with D-241's phase-tracked misfit.

Arms: TT (true 256-point cycle, true tract, true glottis); PT (exact area, predicted tract; = D-241); per pulse head
TP (predicted pulse, true tract; = D-244), PP (both predicted, true glottis; the measure), PP_nom (both predicted, the
nominal glottis for the predicted length), PN (predicted pulse, neutral tract at the predicted length); per trunk MP
(training-mean pulse, predicted tract); TT_nom (true cycle and tract, nominal glottis for the true length); null
(another clip's true cycle and tract, D-240's permutation).

  python scripts/analysis/d245_round_trip.py score    # cache/d245/score (CPU pool)
  python scripts/analysis/d245_round_trip.py report   # reports/analysis/d245/d245.{txt,json}
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d220_tract_emulator as E  # noqa: E402
import d223_area_pulse_probe as P  # noqa: E402
import d228_unnormalised_head as D8  # noqa: E402
import d236_moving_f0 as D36  # noqa: E402
import d241_moving_tract as D41  # noqa: E402

CACHE = Path(os.environ.get("D245_CACHE", ROOT / "cache/d245"))
REP = Path(os.environ.get("D245_REP", ROOT / "reports/analysis/d245"))
SMOKE_N = int(os.environ["D245_SMOKE_N"]) if os.environ.get("D245_SMOKE_N") else None
WORKERS = int(os.environ.get("D245_WORKERS", 16))
TRUNKS = ("bi1", "bi2")
SEEDS = (243, 244)
RECIPES = {"W1": ROOT / "cache/d244", "W3L": ROOT / "cache/d244/long"}
VERSIONS = ("stationary",) + D36.KINDS
MOVING = D36.KINDS
BAR = 3.87  # sqrt(2) x 2.74: two independent legs each at the 2.74 dB bar
THRESH = 0.3
NULL_SEED = 240


def _ids():
    Te = np.load(ROOT / "cache/d244/truth_eval.npz")
    ok = set(D41._ids())
    ids = [i for i in sorted(ok) if np.isfinite(Te["peak"][i])]
    return ids[:SMOKE_N] if SMOKE_N else ids


def _heads():
    return [f"{tk}_{r}_s{s}" for tk in TRUNKS for r in RECIPES for s in SEEDS]


def _area_on_phase(c, f0s, peak):
    ph = (np.cumsum(f0s) / P.FS) % 1.0
    c = np.maximum(np.asarray(c, float), 0)
    a = np.interp(ph * len(c), np.arange(len(c) + 1), np.r_[c, c[0]])
    return a / max(c.max(), 1e-12) * peak


def _one(args):
    i, j_null, peak, peak_null, tru, tru_null, mean_cyc, pars, pulses = args
    f = CACHE / "score" / f"{i:05d}.json"
    if f.exists():
        return
    from d202_resynth_source import nominal_glottis
    from d236_feas_render import make_clip_moving
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    n = int(d9.DUR * d9.FS)
    sh_null = D41._true_shape(d9._draw(j_null))
    res = {"f0": d["f0"], "family": d["family"], "L": d["L"]}
    for v in VERSIONS:
        if v == "stationary":
            area, y, resp, g, _ = d9.make_clip(d)
            f0s = np.full(n, float(d["f0"]))
        else:
            f0c, _ = D36.contour(v, i, n // CTRL + 1, CTRL / d9.FS, d["f0"])
            area, y, resp, g, f0s = make_clip_moving(d9, d, f0c)
            f0s = np.asarray(f0s, float)[:n]
            f0s = np.r_[f0s, np.full(max(0, n - len(f0s)), f0s[-1])]
        y = np.asarray(y, float)[:n]
        a = np.asarray(area, float)[:n]

        def rp(sh, gg):
            return isrc.tract_responses(sh, P.FS, sub_scale=gg.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)

        def mf(area_, r, gg):
            try:
                return D41.misfit_track(y, P.rerender(area_, r, gg, n), f0s)["all"]
            except Exception:  # noqa: BLE001 - recorded as missing
                return None

        gT = nominal_glottis(float(d["L"]))
        R = {"TT": mf(_area_on_phase(tru, f0s, peak), resp, g),
             "TT_nom": mf(_area_on_phase(tru, f0s, gT.peak_area_cm2), rp(D41._true_shape(d), gT), gT),
             "null": mf(_area_on_phase(tru_null, f0s, peak_null), rp(sh_null, g), g)}
        for tk in TRUNKS:
            p = pars[f"{v}|{tk}"]
            if p is None:
                continue
            sh = E._shape(p)
            r_pred = rp(sh, g)
            gP = nominal_glottis(float(p["Ln"]))
            r_pred_nom = rp(sh, gP)
            r_neu = rp(D41._neutral(p["Ln"]), g)
            R[f"{tk}_PT"] = mf(a, r_pred, g)
            R[f"{tk}_MP"] = mf(_area_on_phase(mean_cyc, f0s, peak), r_pred, g)
            for h in _heads():
                if not h.startswith(tk) or pulses[v].get(h) is None:
                    continue
                c = pulses[v][h]
                R[f"{h}_TP"] = mf(_area_on_phase(c, f0s, peak), resp, g)
                R[f"{h}_PP"] = mf(_area_on_phase(c, f0s, peak), r_pred, g)
                R[f"{h}_PP_nom"] = mf(_area_on_phase(c, f0s, gP.peak_area_cm2), r_pred_nom, gP)
                R[f"{h}_PN"] = mf(_area_on_phase(c, f0s, peak), r_neu, g)
        res[v] = R
    f.write_text(json.dumps(res))


def score():
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    ids = _ids()
    perm = np.random.default_rng(NULL_SEED).permutation(len(ids))
    for _ in range(100):  # D-240's derangement (terminates on the full set; small smoke sets fall back to a shift)
        if not np.any(perm == np.arange(len(ids))):
            break
        perm = np.random.default_rng(int(perm[0]) + NULL_SEED).permutation(len(ids))
    else:
        perm = np.roll(np.arange(len(ids)), 1)
    D41.SMOKE_N = None
    pars = D41._params(D41._states())
    Te = dict(np.load(ROOT / "cache/d244/truth_eval.npz"))
    Tt = dict(np.load(ROOT / "cache/d244/truth_train.npz"))
    tru = D8._shape(np.nan_to_num(Te["area"]))
    ok_t = np.all(np.isfinite(Tt["area"]), 1)
    mean_cyc = D8._shape(Tt["area"][ok_t].mean(0, keepdims=True))[0]
    Z = {}
    for tk in TRUNKS:
        for r, cdir in RECIPES.items():
            for s in SEEDS:
                Z[f"{tk}_{r}_s{s}"] = np.load(cdir / f"head_{tk}_{r}_LS1_s{s}.npz")
    E_ = {(h, v): D8._shape(z[f"est_{v}"]) for h, z in Z.items() for v in VERSIONS}
    jobs = []
    for k, i in enumerate(ids):
        if (CACHE / "score" / f"{i:05d}.json").exists():
            continue
        j = ids[perm[k]]
        pv = {v: {h: (E_[(h, v)][i] if np.all(np.isfinite(E_[(h, v)][i])) else None) for h in Z} for v in VERSIONS}
        jobs.append((i, j, float(Te["peak"][i]), float(Te["peak"][j]), tru[i], tru[j], mean_cyc,
                     {f"{v}|{tk}": pars[(v, tk)].get(i) for v in VERSIONS for tk in TRUNKS}, pv))
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def _med(S, v, key):
    x = np.array([s[v].get(key) if s[v].get(key) is not None else np.nan for s in S], float)
    return float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan, x


def report():
    REP.mkdir(parents=True, exist_ok=True)
    ids = _ids()
    S = [json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids]
    f0 = np.array([s["f0"] for s in S])
    fam = np.array([s["family"] for s in S])
    th = np.quantile(f0, [1 / 3, 2 / 3])
    thirds = (f0 < th[0], (f0 >= th[0]) & (f0 < th[1]), f0 >= th[1])
    J = {"n_clips": len(S), "groups": {}, "readings": {}}
    L = [f"D-245: R1's round trip (dry run) - both the tract and the pulse estimated. {len(S)} evaluation clips; median "
         "re-render misfit (dB), stationary / vibrato / drift / fast.", ""]

    def row(key):
        return [(_med(S, v, key)[0]) for v in VERSIONS]

    for key in ("TT", "TT_nom", "null"):
        L.append(f"{key}: " + " / ".join(f"{x:.2f}" for x in row(key)))
    for tk in TRUNKS:
        for key in ("PT", "MP"):
            L.append(f"{tk} {key}: " + " / ".join(f"{x:.2f}" for x in row(f"{tk}_{key}")))
    L += ["", "Per pulse head (TP / PT / PP / independent-error prediction sqrt(TP^2 + PT^2) / PP_nom / PN), per version:"]
    G = {}
    for tk in TRUNKS:
        for r in RECIPES:
            acc = {k: [] for k in ("TP", "PP", "pred", "PP_nom", "PN", "PP_thirds", "PP_fam")}
            for s in SEEDS:
                h = f"{tk}_{r}_s{s}"
                vals = {k: [] for k in ("TP", "PP", "pred", "PP_nom", "PN")}
                for v in VERSIONS:
                    tp = _med(S, v, f"{h}_TP")[1]
                    pt = _med(S, v, f"{tk}_PT")[1]
                    pp = _med(S, v, f"{h}_PP")[1]
                    vals["TP"].append(float(np.nanmedian(tp)))
                    vals["PP"].append(float(np.nanmedian(pp)))
                    vals["pred"].append(float(np.nanmedian(np.sqrt(tp ** 2 + pt ** 2))))
                    vals["PP_nom"].append(_med(S, v, f"{h}_PP_nom")[0])
                    vals["PN"].append(_med(S, v, f"{h}_PN")[0])
                    if v == "stationary":
                        acc["PP_thirds"].append([float(np.nanmedian(pp[m])) for m in thirds])
                        acc["PP_fam"].append({f_: float(np.nanmedian(pp[fam == f_])) for f_ in np.unique(fam)})
                for k, x in vals.items():
                    acc[k].append(x)
                L.append(f"{h}: " + "; ".join(f"{k} " + " / ".join(f"{x:.2f}" for x in vals[k]) for k in vals))
            g = {k: np.mean(np.array(acc[k], float), 0).tolist() for k in ("TP", "PP", "pred", "PP_nom", "PN", "PP_thirds")}
            g["PP_fam"] = {f_: float(np.mean([d_[f_] for d_ in acc["PP_fam"]])) for f_ in acc["PP_fam"][0]}
            g["PT"] = row(f"{tk}_PT")
            g["MP"] = row(f"{tk}_MP")
            G[f"{r}_{tk}"] = g
    J["groups"] = G
    L += ["", "Seed means (stationary / vibrato / drift / fast):"]
    for k, g in G.items():
        L.append(f"  {k}: PP " + " / ".join(f"{x:.2f}" for x in g["PP"]) + "; pred " + " / ".join(f"{x:.2f}" for x in g["pred"])
                 + "; TP " + " / ".join(f"{x:.2f}" for x in g["TP"]) + "; PT " + " / ".join(f"{x:.2f}" for x in g["PT"])
                 + "; PP_nom " + " / ".join(f"{x:.2f}" for x in g["PP_nom"]) + "; MP " + " / ".join(f"{x:.2f}" for x in g["MP"])
                 + "; PN " + " / ".join(f"{x:.2f}" for x in g["PN"]))
        L.append("     PP stationary by f0 third " + " / ".join(f"{x:.2f}" for x in g["PP_thirds"]) + "; by family "
                 + ", ".join(f"{f_} {x:.2f}" for f_, x in g["PP_fam"].items()))
    L += ["", "Readings (seed means, both trunks, moving contours = vibrato / drift / fast):"]
    mi = [VERSIONS.index(k) for k in MOVING]
    for r in RECIPES:
        gs = [G[f"{r}_{tk}"] for tk in TRUNKS]
        comp = all(g["PP"][j] - g["pred"][j] >= THRESH for g in gs for j in mi)
        bar = all(g["PP"][j] <= BAR for g in gs for j in mi)
        mm = lambda x: float(np.mean([x[j] for j in mi]))  # noqa: E731
        base = all(mm(g["MP"]) - mm(g["PP"]) >= THRESH and mm(g["PN"]) - mm(g["PP"]) >= THRESH for g in gs)
        works = bar and base
        J["readings"][r] = {"compound": comp, "bar": bar, "beats_baselines": base, "works": works}
        L.append(f"  {r}: 1. composition: {'COMPOUND' if comp else 'do not compound'} (PP - pred, bi1 / bi2: "
                 + "; ".join(" / ".join(f"{g['PP'][j] - g['pred'][j]:+.2f}" for g in gs) for j in mi) + ")")
        L.append(f"      2. round trip: PP <= {BAR} on every moving contour: {bar}; beats MP and PN by >= {THRESH} dB: {base}; "
                 + ("WORKS on synthetic clips" if works else "does not work by the rule"))
    (REP / "d245.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d245.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
