"""D-246 feasibility (before registration): floor (lo, b0, b1) on 120 kept recordings for refinement variants (hop, window)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
VARS = (("none", 0, 0), ("h50w50", .05, .05), ("h50w150", .05, .15), ("h100w250", .10, .25), ("halves", None, None))


def refine(y, f0s, hop, win, D41, P, SCALES):
    n = len(f0s)
    if hop is None:
        mid = float(np.mean(P.MEAS))
        segs = [(P.MEAS[0], mid), (mid, P.MEAS[1])]
    else:
        segs = [(max(c - win / 2, 0), min(c + win / 2, n / P.FS)) for c in np.arange(win / 2, n / P.FS - win / 2 + 1e-9, hop)]
    cen, fac = [], []
    for t0, t1 in segs:
        e = [np.sum(10 ** (D41.harm_track(y, f0s * s, t0, t1)[0] / 10)) for s in SCALES]
        cen.append((t0 + t1) / 2)
        fac.append(SCALES[int(np.argmax(e))])
    if hop is None:
        t = np.arange(n) / P.FS
        return f0s * np.where(t < float(np.mean(P.MEAS)), fac[0], fac[1])
    return f0s * np.interp(np.arange(n) / P.FS, cen, fac)


def one(args):
    import d223_area_pulse_probe as P
    import d238_prereg as S8
    import d241_moving_tract as D41
    import d246_real_round_trip as R
    f, fr = args
    c = S8.cut(f[0], f[3], f[4])
    if c is None:
        return None
    n = int(P.FS)
    y = np.asarray(c[0], float)[:n]
    f0 = R._f0_track(fr, n)
    out = {}
    for name, hop, win in VARS:
        g = f0 if name == "none" else refine(y, f0, hop, win, D41, P, R.SCALES)
        out[name] = R.floor_misfit(y, g)
    return out


if __name__ == "__main__":
    import d246_real_round_trip as R
    files, rows = R._rows()
    z = np.load(ROOT / "cache/d238/trunk.npz")
    pick = sorted(np.random.default_rng(0).choice(rows, 120, replace=False))
    with ProcessPoolExecutor(16) as ex:
        res = [r for r in ex.map(one, [(files[j], z["f0_bi1"][j]) for j in pick]) if r]
    for name, _, _ in VARS:
        print(name, " ".join(f"{k} {np.nanmedian([r[name][k] for r in res]):.2f}" for k in ("lo", "all", "b0", "b1", "b2")))
