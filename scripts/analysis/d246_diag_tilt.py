"""D-246 diagnostic, exploratory, after the result: where D-246's PP misfit sits. bi1 seed 243 (and bi2 seed 243), every 3rd kept recording. Per recording,
level differences d(h) = rendered - recorded on harmonics below 2.5 kHz; RMS after removing (a) the mean (D-246's lo),
(b) mean + linear tilt in log2 f, (c) mean + quadratic in log2 f. Plus the mean error spectrum by vowel in 250 Hz bins."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d246_real_round_trip as R  # noqa: E402

def _job(args):
    j, f, prm, cyc, fr = args
    from d202_resynth_source import nominal_glottis
    from voice_analyser_synth.synth import interactive as isrc
    import d220_tract_emulator as E
    a, person, sex, v, p = f
    c = R.S8.cut(a, v, p)
    if c is None or prm is None or cyc is None:
        return None
    n = int(R.P.FS)
    y = np.asarray(c[0], float)[:n]
    f0s = R.refine_f0(y, R._f0_track(fr, n))
    g = nominal_glottis(float(prm["Ln"]))
    r = isrc.tract_responses(E._shape(prm), R.P.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
    area = np.interp(((np.cumsum(f0s) / R.P.FS) % 1.0) * len(cyc), np.arange(len(cyc) + 1), np.r_[cyc, cyc[0]])
    area = np.maximum(area, 0) / max(cyc.max(), 1e-12) * g.peak_area_cm2
    yh = R.P.rerender(area, r, g, n)
    if not np.all(np.isfinite(yh)):
        return None
    A, hs = R.D41.harm_track(yh, f0s)
    B, _ = R.D41.harm_track(y, f0s)
    m = hs < R.LO
    d, x = (A - B)[m], np.log2(hs[m])
    if len(d) < 4:
        return None
    out = {"v": v, "sex": sex, "p": p, "f0": float(np.median(f0s)), "hs": hs[m].tolist(), "d": d.tolist()}
    for k, deg in (("g", 0), ("t", 1), ("q", 2)):
        res = d - np.polyval(np.polyfit(x, d, deg), x)
        out[k] = float(np.sqrt(np.mean(res ** 2)))
    out["slope"] = float(np.polyfit(x, d, 1)[0])
    return out

if __name__ == "__main__":
    files, rows = R._rows()
    rows = rows[::3]
    tr = R._tracts()
    pul = R._pulses(ROOT / "cache/d238/feats_flip.npz")
    z = np.load(ROOT / "cache/d238/trunk.npz")
    for tk in ("bi1", "bi2"):
        jobs = [(j, files[j], tr[tk][j], pul[(tk, 243)][j], z[f"f0_{tk}"][j]) for j in rows]
        with ProcessPoolExecutor(12) as ex:
            res = [r for r in ex.map(_job, jobs, chunksize=2) if r is not None]
        Path(ROOT / f"reports/analysis/d246/diag_tilt_{tk}.json").write_text(json.dumps(res))
        g, t, q, sl = (np.array([r[k] for r in res]) for k in ("g", "t", "q", "slope"))
        print(f"{tk} n {len(res)}: median RMS gain-only {np.median(g):.2f}, +tilt {np.median(t):.2f}, +quadratic {np.median(q):.2f}; "
              f"tilt median {np.median(sl):+.1f} dB/oct (q25 {np.quantile(sl,.25):+.1f}, q75 {np.quantile(sl,.75):+.1f})")
        for v in ("a", "i", "u"):
            rr = [r for r in res if r["v"] == v]
            sv = np.array([r["slope"] for r in rr])
            print(f"  {v}: n {len(rr)} gain-only {np.median([r['g'] for r in rr]):.2f} +tilt {np.median([r['t'] for r in rr]):.2f} "
                  f"+quad {np.median([r['q'] for r in rr]):.2f} slope {np.median(sv):+.1f}")
            bins = np.arange(0, 2501, 250)
            H = np.concatenate([r["hs"] for r in rr]); D = np.concatenate([np.array(r["d"]) - np.mean(r["d"]) for r in rr])
            print("    mean error (dB, mean removed) by 250 Hz bin:", " ".join(f"{np.mean(D[(H>=lo)&(H<hi)]):+.1f}" if ((H>=lo)&(H<hi)).any() else "  . " for lo, hi in zip(bins[:-1], bins[1:])))
