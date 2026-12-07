"""D-209 post hoc (after the result): why clips failed the exactness check, and the ratios against a robust label spread."""
import sys

import numpy as np


def main():
    sys.path.insert(0, "scripts/analysis")
    import d209_area_ambiguity as m
    z = dict(np.load("cache/d209/clips.npz"))
    fin = np.isfinite(z["exact"]) & ~(z["exact"] < 1e-6)
    print("finite fails: max", z["exact"][fin].max(), "median", np.median(z["exact"][fin]))
    idx = np.flatnonzero(np.isinf(z["exact"]))[:6]
    for i in idx:
        d = m._draw(int(z["i"][i]))
        area, y, resp, g, shape = m.make_clip(d)
        ug = m.glottal_flow(y, resp)
        sl = slice(int(m.WIN[0] * m.FS), int(m.WIN[1] * m.FS))
        load = np.convolve(ug, resp.z)[: len(ug)]
        pt = g.pressure - load[sl]
        a0 = m.invert(ug, resp, g, g.pressure, sl)
        bad = ~np.isfinite(a0)
        print(d["family"], f"f0 {d['f0']:.0f}: NaN samples {bad.sum()}, pt<=0 at {np.sum(pt <= 0)}, min u {ug[sl].min():.3g}, "
              f"true area at NaN samples {area[sl][bad][:3]}")
    ok = z["exact"] < 1e-6
    amb = {k: m._amb(z, k, z["status"] == 0) for k in ("oq", "gap", "close")}
    rsd = {k: float(np.subtract(*np.percentile(z[f"truth_{k}"][ok], [75, 25])) / 1.349) for k in amb}
    print("ratio to robust SD:", {k: round(float(np.nanmedian(amb[k][ok]) / rsd[k]), 2) for k in amb})


if __name__ == "__main__":
    main()
