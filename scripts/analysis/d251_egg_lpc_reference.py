r"""D-251: do the trunk's features read real close vowels' F1 high against EGG-aligned LPC, or was Praat low?

On Saarbruecken's healthy dev recordings kept by D-246 (870), at 30 times over the clip's measurement span P.MEAS:
the bench's EGG-aligned covariance LPC (`closed_phase.analyse`: 10 kHz, order 12, 40 ms windows), whole-cycle
(the reference, D-091) and closed-phase (reported); Praat's Burg formants on the 16 kHz clip (D-246's diagnostic);
D-250's direct readers (R, W; seed means) and D-249's tract head (exact closed poles) on D-238's per-recording
trunk features. Medians over the 30 times per recording.

    python scripts/analysis/d251_egg_lpc_reference.py measure|report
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
CACHE = Path(os.environ.get("D251_CACHE", ROOT / "cache/d251"))
REP = Path(os.environ.get("D251_REP", ROOT / "reports/analysis/d251"))
SMOKE = int(os.environ.get("D251_SMOKE_N", 0))
os.environ.setdefault("D222_CACHE", str(ROOT / "cache/d249/d222"))  # D-249's tract heads (D-246's default is D-222's)
FS_CP, ORDER, NT = 10000, 12, 30
TRUNKS = ("bi1", "bi2")


def _one(f):
    import parselmouth
    from scipy.signal import resample_poly
    from voice_analyser_bench.eval import closed_phase as cp
    import d246_real_round_trip as R
    a, person, sex, v, p = f
    c = R.S8.cut(a, v, p)
    if c is None:
        return None
    y, x, egg, fs, s0 = c
    ts = np.linspace(R.P.MEAS[0], R.P.MEAS[1], NT)
    out = {"person": person, "sex": sex, "v": v, "p": p}
    snd = parselmouth.Sound(np.asarray(y, float)[:int(R.P.FS)], sampling_frequency=R.P.FS)
    fm = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5000 if sex == "m" else 5500)
    out["praat"] = [float(np.nanmedian([fm.get_value_at_time(k, t) for t in ts])) for k in (1, 2, 3)]
    g = np.gcd(FS_CP, fs)
    sp, eg = resample_poly(x.astype(float), FS_CP // g, fs // g), resample_poly(egg.astype(float), FS_CP // g, fs // g)
    tr = (s0 / fs) + ts  # recording time of each clip time
    tr = tr[(tr > 0.03) & (tr < len(sp) / FS_CP - 0.03)]
    try:
        r = cp.analyse(sp, eg, FS_CP, tr, order=ORDER)
    except Exception:  # noqa: BLE001
        r = None
    for k in ("cycle", "cp"):
        out[k] = [float(np.nanmedian(r[k][:, i])) if r is not None and np.isfinite(r[k][:, i]).any() else np.nan
                  for i in range(3)]
    out["egg_f0"] = float(np.nanmedian(r["f0"])) if r is not None and np.isfinite(r["f0"]).any() else np.nan
    out["n_frames"] = int(np.sum(r["n_cycles"] > 0)) if r is not None else 0
    return out


def _head_poles(args):
    import d220_tract_emulator as E
    prm = args
    if prm is None:
        return [np.nan] * 3
    try:
        return E._poles4(E._shape(prm), E._fmax())[:3].tolist()
    except Exception:  # noqa: BLE001
        return [np.nan] * 3


def measure():
    import d246_real_round_trip as R
    import d250_diag_real as DR
    files, rows = R._rows()
    if SMOKE:
        rows = rows[:SMOKE]
    z = np.load(ROOT / "cache/d238/trunk.npz")
    H = {tk: z[f"h_{tk}"].astype(np.float32) for tk in TRUNKS}
    Rd = DR._readers(H)
    with ProcessPoolExecutor(int(os.environ.get("D251_WORKERS", 16))) as ex:
        meas = list(ex.map(_one, [files[j] for j in rows], chunksize=4))
        tr = R._tracts()
        heads = {tk: list(ex.map(_head_poles, [tr[tk][j] for j in rows], chunksize=4)) for tk in TRUNKS}
    out = []
    for k, (j, m) in enumerate(zip(rows, meas)):
        if m is None:
            continue
        m["row"] = j
        for name, M in Rd.items():
            m[name] = M[j, :3].tolist()
        for tk in TRUNKS:
            m[f"H {tk}"] = heads[tk][k]
        out.append(m)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "measure.json").write_text(json.dumps(out))
    print(f"measured {len(out)} recordings; whole-cycle F1 finite {np.mean([np.isfinite(o['cycle'][0]) for o in out]):.3f}", flush=True)


def _boot_median(d, person, rng, B=2000):
    ok = np.isfinite(d)
    d, person = d[ok], person[ok]
    u = np.unique(person)
    if len(u) < 3:
        return np.nan, np.nan, np.nan
    idx = {s: np.flatnonzero(person == s) for s in u}
    meds = [np.median(d[np.concatenate([idx[s] for s in rng.choice(u, len(u))])]) for _ in range(B)]
    return float(np.median(d)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def report():
    M = json.loads((CACHE / "measure.json").read_text())
    rng = np.random.default_rng(251)
    est = [f"{a} {tk}" for a in ("W", "R") for tk in TRUNKS] + [f"H {tk}" for tk in TRUNKS]
    refs = ("cycle", "cp", "praat")
    L, out = [], {}
    n_ok = sum(np.isfinite(m["cycle"][0]) for m in M)
    L.append(f"D-251: F1-F3 against EGG-aligned covariance LPC. {len(M)} recordings, whole-cycle F1 found in {n_ok}.")
    L.append("Medians by vowel and recorded sex (Hz): whole-cycle | closed-phase | Praat | W bi1 | W bi2 | H bi1 | H bi2; EGG f0")
    for v in ("a", "i", "u"):
        for s in ("m", "w"):
            g = [m for m in M if m["v"] == v and m["sex"] == s]
            if not g:
                continue
            cols = []
            for k in list(refs) + ["W bi1", "W bi2", "H bi1", "H bi2"]:
                A = np.array([m[k] for m in g], float)
                cols.append("/".join(f"{x:.0f}" for x in np.nanmedian(A, 0)))
            f0 = np.nanmedian([m["egg_f0"] for m in g])
            L.append(f"{v} {s} n {len(g)}: " + " | ".join(cols) + f"; f0 {f0:.0f}")
            out[f"{v} {s}"] = {"cols": cols, "f0": float(f0), "n": len(g)}
    L.append("")
    L.append("F1 in cents against the whole-cycle reference, per recording, median [95 % over speakers]; then the close-vowel contrast "
             "(the vowel's offset minus the same speaker-and-pitch's /a/ offset)")
    by = {}
    for m in M:
        by.setdefault((m["person"], m["p"]), {})[m["v"]] = m
    verdicts = {}
    for e in est + ["praat", "cp"]:
        row = []
        for v in ("a", "i", "u"):
            g = [m for m in M if m["v"] == v]
            d = np.array([1200 * np.log2(m[e][0] / m["cycle"][0]) for m in g], float)
            med, lo, hi = _boot_median(d, np.array([m["person"] for m in g]), rng)
            row.append(f"{v} {med:+.0f} [{lo:+.0f}, {hi:+.0f}]")
            out[f"{e} vs cycle {v}"] = [med, lo, hi]
        for v in ("i", "u"):
            dd, pp = [], []
            for (person, p), vs in by.items():
                if v in vs and "a" in vs:
                    x = 1200 * np.log2(vs[v][e][0] / vs[v]["cycle"][0]) - 1200 * np.log2(vs["a"][e][0] / vs["a"]["cycle"][0])
                    dd.append(x)
                    pp.append(person)
            med, lo, hi = _boot_median(np.array(dd, float), np.array(pp), rng)
            row.append(f"{v}-a {med:+.0f} [{lo:+.0f}, {hi:+.0f}]")
            out[f"{e} contrast {v}"] = [med, lo, hi]
            if e.startswith("W "):
                if med >= 100 and lo > 0:
                    vd = "reads high"
                elif abs(med) <= 50 and lo >= -100 and hi <= 100:
                    vd = "no excess"
                else:
                    vd = "unclear"
                verdicts[f"{e} {v}"] = vd
        L.append(f"{e}: " + "; ".join(row))
    L.append("")
    for v in ("i", "u"):
        vs = {verdicts[f"W {tk} {v}"] for tk in TRUNKS}
        verdict = vs.pop() if len(vs) == 1 else "trunks disagree"
        L.append(f"Verdict /{v}/ (W, both trunks, contrast against /a/ on the whole-cycle reference): {verdict}")
        out[f"verdict {v}"] = verdict
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "d251.json").write_text(json.dumps(out, indent=1))
    (REP / "d251.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"measure": measure, "report": report}[sys.argv[1]]()
