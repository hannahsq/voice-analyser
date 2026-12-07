"""Post hoc: where do the 34 small exactness misses sit (closure? flow near zero?), and does a Newton polish fix them?"""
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
    e = np.abs(a - t)
    k = int(np.argmax(e))
    u = ug[sl]
    # the share of the squared error from samples whose flow is below 1e-3 of the peak flow
    low = np.abs(u) < 1e-3 * np.abs(u).max()
    share = float(np.sum(e[low] ** 2) / np.sum(e ** 2))
    return d["family"], d["f0"], float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(t ** 2))), float(t[k] / t.max()), \
        float(abs(u[k]) / np.abs(u).max()), share


def main():
    z = np.load("cache/d209/clips.npz")
    sel = np.isfinite(z["exact"]) & ~(z["exact"] < 1e-6)
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(one, z["i"][sel]))
    sh = np.array([r[5] for r in rows])
    print(f"{len(rows)} clips; share of squared error from samples with flow < 1e-3 of peak: median {np.median(sh):.3f}, min {sh.min():.3f}")
    print("worst sample: true area / peak, |flow| / peak flow (median over clips):",
          np.round(np.median([r[3] for r in rows]), 4), np.round(np.median([r[4] for r in rows]), 6))
    print("families:", {f: sum(r[0] == f for r in rows) for f in ("rosenberg", "lf", "chimera")})


if __name__ == "__main__":
    main()
