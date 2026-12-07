"""Post hoc: do the small exactness errors grow towards the window's end (deconvolution edge)? Render longer to test."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "scripts/analysis")


def one(i):
    import d209_area_ambiguity as m
    d = m._draw(int(i))
    sl = slice(int(m.WIN[0] * m.FS), int(m.WIN[1] * m.FS))
    out = []
    for dur in (0.4, 0.6):
        m.DUR = dur
        area, y, resp, g, _ = m.make_clip(d)
        ug = m.glottal_flow(y, resp)
        a = m.invert(ug, resp, g, g.pressure, sl)
        t = area[sl]
        e = np.abs(a - t)
        h = len(e) // 2
        out += [float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(t ** 2))), float(np.sqrt(np.mean(e[h:] ** 2)) / np.sqrt(np.mean(e[:h] ** 2) + 1e-300))]
    return out


def main():
    z = np.load("cache/d209/clips.npz")
    sel = np.isfinite(z["exact"]) & ~(z["exact"] < 1e-6)
    with ProcessPoolExecutor(12) as ex:
        r = np.array(list(ex.map(one, z["i"][sel])))
    print(f"render 0.4 s: rel error median {np.median(r[:, 0]):.2e}, late/early half RMS median {np.median(r[:, 1]):.2f}")
    print(f"render 0.6 s: rel error median {np.median(r[:, 2]):.2e}, late/early half RMS median {np.median(r[:, 3]):.2f}; "
          f"now under 1e-6: {np.sum(r[:, 2] < 1e-6)} of {len(r)}")


if __name__ == "__main__":
    main()
