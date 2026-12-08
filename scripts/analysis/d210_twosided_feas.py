# The roadmap's A2 note (two-sided convention, unregistered seed) cited this as a scratchpad check; moved here 2026-12-08, unchanged.
"""Feasibility (unregistered seed via D209_SEED): does |corr(area_hf, r_hf)|, r = a L / (2 p_t), vanish near the true level?"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "scripts/analysis")
BAND = (1000.0, 7000.0)


def bp(x, fs=16000.0):
    X = np.fft.rfft(x - x.mean())
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < BAND[0]) | (f > BAND[1])] = 0
    return np.fft.irfft(X, len(x))


def lp(x, fs=16000.0, fc=800.0):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[f > fc] = 0
    return np.fft.irfft(X, len(x))


def one(i):
    import d209_area_ambiguity as m
    d = m._draw(i)
    area, y, resp, g, _ = m.make_clip(d)
    ug = m.glottal_flow(y, resp)
    sl = slice(int(m.WIN[0] * m.FS), int(m.WIN[1] * m.FS))
    load = np.convolve(ug, resp.z)[: len(ug)][sl]
    a0 = m.invert(ug, resp, g, g.pressure, sl)
    if not np.all(np.isfinite(a0)):
        return None
    s = (d["L"] / 17.5) ** 2
    C = np.full((len(m.LEVELS), len(m.PRESSURES)), np.nan)
    G = np.full_like(C, np.nan)
    PK = np.full_like(C, np.nan)
    for li, lv in enumerate(m.LEVELS):
        for pi, p in enumerate(m.PRESSURES):
            a = m.invert(ug * lv, resp, g, p, sl)
            if not np.all(np.isfinite(a)) or not (0.05 * s <= a.max() <= 0.22 * s):
                continue
            pt = p - lv * load
            r = lp(a) * lv * bp(load) / (2 * pt)
            ah, rh = bp(a), bp(r)
            C[li, pi] = (ah @ rh) / np.sqrt((ah @ ah) * (rh @ rh))
            PK[li, pi] = a.max()
            G[li, pi] = m.cycle(a, d["f0"], m.WIN[0]).min() / m.cycle(a, d["f0"], m.WIN[0]).max()
    t = m.cycle(area[sl], d["f0"], m.WIN[0])
    from d202_resynth_source import nominal_glottis
    return d["family"], d["f0"], C, G, t.min() / t.max(), g.pressure, PK, nominal_glottis(d['L']).peak_area_cm2


def main():
    import d209_area_ambiguity as m
    with ProcessPoolExecutor(12) as ex:
        rows = [r for r in ex.map(one, range(36)) if r is not None]
    pi_nom = int(np.flatnonzero(np.isclose(m.PRESSURES, 7750.0))[0])
    sel_lv, sign_ok, e_rip, e_conv, e_fam = [], [], [], [], []
    e_lvl_rip, e_lvl_conv = [], []
    for fam, f0, C, G, gt, ptrue, PK, npk in rows:
        pi = int(np.argmin(np.abs(m.PRESSURES - ptrue)))
        col = C[:, pi]
        ok = np.isfinite(col)
        if ok.sum() < 3:
            continue
        li = int(np.nanargmin(np.abs(col)))
        sel_lv.append(m.LEVELS[li])
        e_lvl_rip.append(abs(G[li, pi] - gt))
        e_lvl_conv.append(abs(G[int(np.nanargmin(np.abs(PK[:, pi] - npk))), pi] - gt))
        lo, hi = col[ok & (m.LEVELS < 0.97)], col[ok & (m.LEVELS > 1.03)]
        if len(lo) and len(hi):
            sign_ok.append(np.sign(np.median(lo)) != np.sign(np.median(hi)))
        cn = C[:, pi_nom]
        if np.isfinite(cn).sum() >= 3:  # ripple picks the level at the nominal pressure
            e_rip.append(abs(G[int(np.nanargmin(np.abs(cn))), pi_nom] - gt))
            e_fam.append(abs(np.nanmedian(G) - gt))
    sel_lv = np.array(sel_lv)
    print(f"{len(rows)} exact clips; at the pressure column nearest the truth: selected level median x{np.median(sel_lv):.2f}, "
          f"IQR x{np.percentile(sel_lv, 25):.2f}-x{np.percentile(sel_lv, 75):.2f}; within x0.9-x1.1: {np.mean(np.abs(np.log(sel_lv)) < np.log(1.1)):.2f}")
    print(f"correlation changes sign across the true level: {np.mean(sign_ok):.2f} of {len(sign_ok)}")
    print(f"true-pressure column, gap/peak |error|: ripple level {np.median(e_lvl_rip):.3f}, nominal-peak level {np.median(e_lvl_conv):.3f}, paired median diff {np.median(np.array(e_lvl_rip) - np.array(e_lvl_conv)):+.3f}")
    print(f"gap/peak |error|, ripple level at nominal pressure: median {np.median(e_rip):.3f}; family median: {np.median(e_fam):.3f} (n {len(e_rip)})")


if __name__ == "__main__":
    main()
