r"""D-241: does the tract's re-render cost shrink when f0 moves?

D-240's tract re-render on four versions of D-223's evaluation draws: stationary (D-223's clips) and D-236's vibrato,
drift and fast-glide renders. Every version's tract estimate is D-222's L+F head on the clip-mean trunk state without
channel augmentation (D-224's H for stationary, D-236's pass for the moving clips). Each clip is re-rendered with its
own glottal area track and glottis, only the tract swapped; misfit with harmonics read along the clip's own f0 phase.

  python scripts/analysis/d241_moving_tract.py score    # per-clip misfits (CPU, pooled), cache/d241/score
  python scripts/analysis/d241_moving_tract.py report   # reports/analysis/d241/d241.{txt,json}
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
import d222_cascade_derived as K  # noqa: E402
import d223_area_pulse_probe as P  # noqa: E402
import d236_moving_f0 as D36  # noqa: E402

CACHE = Path(os.environ.get("D241_CACHE", ROOT / "cache/d241"))
REP = Path(os.environ.get("D241_REP", ROOT / "reports/analysis/d241"))
SMOKE_N = int(os.environ["D241_SMOKE_N"]) if os.environ.get("D241_SMOKE_N") else None
WORKERS = int(os.environ.get("D241_WORKERS", 16))
TRUNKS = ("bi1", "bi2")
VERSIONS = ("stationary",) + D36.KINDS
NULL_SEED = 240  # D-240's permutation
N_BOOT = 2000
BAR = 2.74
D240_STAT = {"bi1": 2.88, "bi2": 2.81}  # D-240's PT medians (augmented, per-frame), reported beside


def _ids():
    ids = np.flatnonzero(P._meta("eval")["valid"])
    return [int(i) for i in (ids[:SMOKE_N] if SMOKE_N else ids)]


# ---------------------------------------------------------------- misfit along the f0 phase

def harm_track(y, f0s, t0=P.MEAS[0], t1=P.MEAS[1]):
    """Harmonic amplitudes (dB) read along phi = cumsum(f0) / FS over whole cycles in [t0, t1); harmonics 1 to
    floor(FMAX / max f0 there); and their nominal frequencies (k x the segment's median f0, for the bands)."""
    n0, n1 = int(t0 * P.FS), int(t1 * P.FS)
    ph = np.cumsum(f0s) / P.FS
    ph = ph - ph[n0]
    ncyc = int(np.floor(ph[n1 - 1]))
    n1 = n0 + int(np.searchsorted(ph[n0:n1], ncyc))
    k = np.arange(1, int(P.FMAX / np.max(f0s[n0:n1])) + 1)
    A = np.abs(np.exp(-2j * np.pi * np.outer(k, ph[n0:n1])) @ y[n0:n1])
    return 20 * np.log10(A + 1e-12), k * float(np.median(f0s[n0:n1]))


def misfit_track(y, yh, f0s) -> dict:
    if not np.all(np.isfinite(yh)):
        return {"all": np.inf, **{f"b{i}": np.inf for i in range(len(P.BANDS))}}
    a, hs = harm_track(yh, f0s)
    b, _ = harm_track(y, f0s)
    d = a - b
    d = d - d.mean()
    out = {"all": float(np.sqrt(np.mean(d ** 2)))}
    for i, (lo, hi) in enumerate(P.BANDS):
        m = (hs >= lo) & (hs < hi)
        out[f"b{i}"] = float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else np.nan
    return out


# ---------------------------------------------------------------- estimates and renders

def _states():
    """Clip-mean h per version and trunk (rows in _ids() order), unaugmented."""
    ids = _ids()
    z24 = np.load(ROOT / "cache/d224/feat_eval.npz")
    S = {("stationary", tk): z24[f"H_{tk}"][ids] for tk in TRUNKS}
    for kind in D36.KINDS:
        z = np.load(D36.CACHE / f"trunk_{kind}.npz")
        for tk in TRUNKS:
            S[(kind, tk)] = z[f"h_{tk}"][ids]
    return S


def _params(S):
    ids = _ids()
    out = {}
    for tk in TRUNKS:
        hd = K._load_head(tk, "LF", "cpu")
        for v in VERSIONS:
            H = S[(v, tk)].astype(np.float32)
            ok = np.all(np.isfinite(H), 1)
            rows = [None] * len(ids)
            if ok.any():
                for j, p in zip(np.flatnonzero(ok), E._params(K._apply(*hd, H[ok], "cpu"))):
                    rows[j] = p
            out[(v, tk)] = dict(zip(ids, rows))
    return out


def _true_shape(d):
    from voice_analyser_synth.synth import tube
    return tube.build_shape(d["q1"], d["q2"], d["L"], area_scale=(d["L"] / tube.STORY_LENGTH_CM) ** 2)


def _neutral(L):
    from voice_analyser_synth.synth import tube
    return tube.build_shape(0.0, 0.0, float(L), area_scale=(float(L) / tube.STORY_LENGTH_CM) ** 2)


def _one(args):
    i, j_null, pars = args
    f = CACHE / "score" / f"{i:05d}.json"
    if f.exists():
        return
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL
    from d236_feas_render import make_clip_moving
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    n = int(d9.DUR * d9.FS)
    sh_null = _true_shape(d9._draw(j_null))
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
        y = np.asarray(y, np.float64)[:n]
        a = np.asarray(area, float)[:n]

        def rp(sh):
            return isrc.tract_responses(sh, P.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)

        def mf(r):
            try:
                return misfit_track(y, P.rerender(a, r, g, n), f0s)
            except Exception as e:  # noqa: BLE001 - recorded, not fatal
                return {"error": repr(e)}

        R = {"TT": mf(resp), "null": mf(rp(sh_null)), "neutral_true": mf(rp(_neutral(d["L"])))}
        for tk in TRUNKS:
            p = pars[f"{v}|{tk}"]
            if p is None:
                R[f"{tk}_PT"] = R[f"{tk}_neutral"] = None
                continue
            sh = E._shape(p)
            R[f"{tk}_PT"] = mf(rp(sh))
            R[f"{tk}_neutral"] = mf(rp(_neutral(p["Ln"])))
            if v == "stationary":
                R[f"{tk}_PT_fixed"] = P.misfit(y, P.rerender(a, rp(sh), g, n), d["f0"])
        res[v] = R
    f.write_text(json.dumps(res))


def score():
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    ids = _ids()
    perm = np.random.default_rng(NULL_SEED).permutation(len(ids))
    while np.any(perm == np.arange(len(ids))):  # as D-240
        perm = np.random.default_rng(int(perm[0]) + NULL_SEED).permutation(len(ids))
    pars = _params(_states())
    jobs = [(i, ids[perm[k]], {f"{v}|{tk}": pars[(v, tk)][i] for v in VERSIONS for tk in TRUNKS})
            for k, i in enumerate(ids) if not (CACHE / "score" / f"{i:05d}.json").exists()]
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def _boot(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b = [np.median(rng.choice(x, len(x))) for _ in range(N_BOOT)]
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(x))


def _v(S, v, key, band="all"):
    return np.array([(r[v][key][band] if r[v].get(key) and band in r[v][key] else np.nan) for r in S], float)


def report():
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(NULL_SEED)
    ids = _ids()
    S = [json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids]
    f0 = np.array([r["f0"] for r in S])
    th = np.quantile(f0, [1 / 3, 2 / 3])
    thirds = (f0 < th[0], (f0 >= th[0]) & (f0 < th[1]), f0 >= th[1])
    J = {"n_clips": len(S), "bar": BAR, "arms": {}, "paired": {}, "rule": {}}
    L = [f"D-241: the trunk's tract (D-222's L+F head on clip-mean h, unaugmented) re-rendered with each clip's exact "
         f"glottal area, stationary and with f0 moving. {len(S)} clips; misfit along the f0 phase (dB, median and 95 % "
         f"interval). Bar {BAR} dB."]
    for v in VERSIONS:
        tt = _v(S, v, "TT")
        L.append(f"\n{v}: TT (pipeline check, must be 0) max {np.nanmax(tt):.2e} dB, {int(np.sum(~np.isfinite(tt)))} failed")
        for k in ["null", "neutral_true"] + [f"{tk}_{x}" for tk in TRUNKS for x in ("PT", "neutral")]:
            row = {b: _boot(_v(S, v, k, b), rng) for b in ("all", "b0", "b1", "b2")}
            m = _v(S, v, k)
            row["f0_thirds"] = [float(np.nanmedian(m[t])) for t in thirds]
            J["arms"][f"{v}|{k}"] = row
            a = row["all"]
            L.append(f"  {k}: {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] (n {a[3]}); bands "
                     + " / ".join(f"{row[b][0]:.2f}" for b in ("b0", "b1", "b2"))
                     + "; f0 thirds " + " / ".join(f"{x:.2f}" for x in row["f0_thirds"]))
        if v == "stationary":
            for tk in TRUNKS:
                a = _boot(_v(S, v, f"{tk}_PT_fixed"), rng)
                L.append(f"  {tk}_PT with D-223's fixed-f0 misfit: {a[0]:.2f}; D-240's (augmented, per-frame) {D240_STAT[tk]:.2f}")
    L.append("\nPaired, moving - stationary (median and 95 % interval):")
    for tk in TRUNKS:
        st_pt, st_n = _v(S, "stationary", f"{tk}_PT"), _v(S, "stationary", f"{tk}_neutral")
        infl, within = [], []
        for kind in D36.KINDS:
            pt, nn = _v(S, kind, f"{tk}_PT"), _v(S, kind, f"{tk}_neutral")
            dpt = _boot(pt - st_pt, rng)
            dn = _boot(nn - st_n, rng)
            dd = _boot((pt - st_pt) - (nn - st_n), rng)
            vs_n = _boot(pt - nn, rng)
            a = J["arms"][f"{kind}|{tk}_PT"]["all"]
            J["paired"][f"{tk}|{kind}"] = {"PT": dpt, "neutral": dn, "PT_minus_neutral_change": dd, "PT_vs_neutral": vs_n}
            infl.append(dpt[2] < 0 and dd[2] < 0)
            within.append(a[0] <= BAR and vs_n[2] < 0)
            L.append(f"  {tk} {kind}: PT {dpt[0]:+.2f} [{dpt[1]:+.2f}, {dpt[2]:+.2f}]; neutral {dn[0]:+.2f} "
                     f"[{dn[1]:+.2f}, {dn[2]:+.2f}]; PT's change beyond neutral's {dd[0]:+.2f} [{dd[1]:+.2f}, {dd[2]:+.2f}]; "
                     f"PT - neutral on {kind} {vs_n[0]:+.2f} [{vs_n[1]:+.2f}, {vs_n[2]:+.2f}]; PT {a[0]:.2f} dB")
        J["rule"][tk] = {"inflates": bool(all(infl)), "within_bar": bool(all(within))}
        L.append(f"  {tk}: (1) steadiness inflates the cost: {'yes' if all(infl) else 'no'}; "
                 f"(2) within the bar on every moving contour: {'yes' if all(within) else 'no'}")
    r1 = all(J["rule"][t]["inflates"] for t in TRUNKS)
    r2 = all(J["rule"][t]["within_bar"] for t in TRUNKS)
    verdict = ("both hold: the tract isn't a blocker; moving f0 from now on" if r1 and r2 else
               "(1) without (2): steadiness inflated D-240, the tract still needs work" if r1 else
               "(2) without (1): within the bar, but not because of the steadiness" if r2 else
               "neither: D-240's reading stands")
    J["verdict"] = verdict
    L.append(f"\nReading (both trunks): {verdict}")
    (REP / "d241.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d241.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
