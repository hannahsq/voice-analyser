"""Post hoc: do the 43 clips whose inversion fails at their own parameters recover by linear interpolation over the gaps?"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "scripts/analysis")


def one(i):
    import d209_area_ambiguity as m
    d = m._draw(int(i))
    area, y, resp, g, _ = m.make_clip(d)
    ug = m.glottal_flow(y, resp)
    sl = slice(int(m.WIN[0] * m.FS), int(m.WIN[1] * m.FS))
    a = m.invert(ug, resp, g, g.pressure, sl)
    t = area[sl]
    bad = ~np.isfinite(a)
    k = np.arange(len(a))
    ai = a.copy()
    ai[bad] = np.interp(k[bad], k[~bad], a[~bad])
    runs = np.diff(np.r_[0, bad.astype(int), 0])
    lens = np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)
    rel_t = t[bad] / t.max()  # the true area at failing samples, re its peak
    err = np.sqrt(np.mean((ai - t) ** 2)) / np.sqrt(np.mean(t ** 2))
    return d["family"], d["f0"], int(bad.sum()), int(lens.max()), float(np.median(rel_t)), float(rel_t.max()), err, \
        float(np.max(np.abs(ai - t)) / t.max())


def main():
    z = np.load("cache/d209/clips.npz")
    ids = z["i"][np.isinf(z["exact"])]
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(one, ids))
    err = np.array([r[6] for r in rows]); mx = np.array([r[7] for r in rows])
    print(f"{len(rows)} clips: relative RMS error after interpolation median {np.median(err):.4f}, 90th pct "
          f"{np.percentile(err, 90):.4f}, max {err.max():.4f}; max |error| / peak median {np.median(mx):.4f}, max {mx.max():.3f}")
    print("worst 6 (family, f0, failing samples, longest run, true area at failures re peak: median / max, rel RMS, max err/peak):")
    for r in sorted(rows, key=lambda r: -r[6])[:6]:
        print(f"  {r[0]:9s} f0 {r[1]:4.0f}  n {r[2]:4d}  run {r[3]:3d}  area {r[4]:.3f} / {r[5]:.3f}  rms {r[6]:.4f}  max {r[7]:.3f}")
    closed = np.array([r[5] for r in rows]) < 0.1
    print(f"clips whose failures all sit below 10 % of the peak (closed phase or its edges): {closed.sum()} of {len(rows)}")


if __name__ == "__main__":
    main()
