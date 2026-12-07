"""Exploratory, after D-209 and D-210 (run with D209_SEED=9997, unregistered): M4-style harmonic loss for D-209's family members rendered at a fixed nominal
pressure (best peak area), the true pulse among them; plus singing-like clips (true pressure 15-35 cm H2O)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

sys.path.insert(0, "scripts/analysis")
P_NOM = 7750.0
CMH2O = 980.665
SCALES = np.exp(np.linspace(np.log(0.5), np.log(2.0), 11))


def harm_db(y, f0, m):
    n0, n1 = int(m.MEAS[0] * m.FS), int(m.MEAS[1] * m.FS)
    cy = m.cycle(np.r_[np.zeros(int(m.WIN[0] * m.FS)), y[int(m.WIN[0] * m.FS):]][int(m.WIN[0] * m.FS):], f0, m.WIN[0])
    A = np.abs(np.fft.rfft(cy))[1:]
    K = min(len(A), int(4000 // f0))
    return 20 * np.log10(A[:K] + 1e-12)


def loss(h, t):
    d = h - t
    d = d - d.mean()  # one level profiled out
    a = np.abs(d)
    hub = np.where(a <= 6, 0.5 * a * a, 6 * (a - 3))
    return float(hub.mean()), float(np.sqrt(np.mean(d * d)))


def render_shape(cy_norm, f0, peak, g, resp, m, isrc, CTRL):
    n = int(m.DUR * m.FS)
    ph = (f0 * np.arange(n) / m.FS) % 1.0
    a = np.interp(ph * m.BINS, np.arange(m.BINS + 1), np.r_[cy_norm, cy_norm[0]]) * peak
    c = n // CTRL + 1
    return isrc.render(a, [resp], np.zeros(c, np.int64), np.zeros(c), g, CTRL, m.FS, True)["pressure"]


def one(args):
    i, high = args
    import d209_area_ambiguity as m
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL
    d = m._draw(i)
    area, y, resp, g, _ = m.make_clip(d)
    if high:
        p_true = float(np.random.default_rng([9997, i, 7]).uniform(15, 35)) * CMH2O
        g = replace(g, pressure=p_true)
        n = len(area); c = n // CTRL + 1
        y = isrc.render(area, [resp], np.zeros(c, np.int64), np.zeros(c), g, CTRL, m.FS, True)["pressure"][:n]
    f0 = d["f0"]
    target = harm_db(y, f0, m)
    if len(target) < 4:
        return None
    ug = m.glottal_flow(y, resp)
    sl = slice(int(m.WIN[0] * m.FS), int(m.WIN[1] * m.FS))
    gn = replace(g, pressure=P_NOM)

    def best(cy):  # the shape at the nominal pressure, best peak area over SCALES x the given peak
        cyn = cy / cy.max()
        L = []
        for s in SCALES:
            yy = render_shape(cyn, f0, s * cy.max(), gn, resp, m, isrc, CTRL)
            L.append(loss(harm_db(yy, f0, m), target))
        j = int(np.argmin([l[0] for l in L]))
        return L[j], SCALES[j]
    cy_t = m.cycle(area[sl], f0, m.WIN[0])
    rot = int(np.argmin(cy_t))
    (lt, rt), st = best(cy_t)
    # sanity: the true pulse at its own pressure
    own = render_shape(cy_t / cy_t.max(), f0, cy_t.max(), g, resp, m, isrc, CTRL)
    l_own = loss(harm_db(own, f0, m), target)[1]
    mem = []
    s = (d["L"] / 17.5) ** 2
    for li, lv in enumerate(m.LEVELS):
        for pi, p in enumerate(m.PRESSURES):
            a = m.invert(ug * lv, resp, g, p, sl)
            if not np.all(np.isfinite(a)) or not (0.05 * s <= a.max() <= 0.22 * s):
                continue
            cy = m.cycle(a, f0, m.WIN[0])
            (lm, rm), _ = best(cy)
            gap = cy.min() / cy.max()
            mem.append((lv, p, gap, lm, rm))
    return dict(family=d["family"], f0=f0, high=high, p_true=g.pressure, gap_true=cy_t.min() / cy_t.max(),
                truth=(lt, rt, st), own_rms=l_own, members=np.array(mem) if mem else np.zeros((0, 5)))


def main():
    jobs = [(i, False) for i in range(36)] + [(100 + i, True) for i in range(24)]
    with ProcessPoolExecutor(12) as ex:
        R = [r for r in ex.map(one, jobs) if r is not None]
    np.save("runs/d209_recon_family.npy", np.array(R, dtype=object), allow_pickle=True)
    print(f"sanity, true pulse at its own pressure: RMS dB median {np.median([r['own_rms'] for r in R]):.3f}")
    for high in (False, True):
        G = [r for r in R if r["high"] == high]
        tl = np.array([r["truth"][1] for r in G])
        nm = [r for r in G if len(r["members"])]
        nomcol = [r["members"][np.isclose(r["members"][:, 1], P_NOM)] for r in nm]
        conv_min = np.array([c[:, 4].min() if len(c) else np.nan for c in nomcol])
        allrms = np.concatenate([r["members"][:, 4] for r in nm])
        spread = np.array([np.percentile(r["members"][:, 4], 95) for r in nm])
        lab = "singing-like (15-35 cm H2O)" if high else "usual (3.6-12 cm H2O)"
        print(f"\n{lab}: {len(G)} clips, true pressure {np.median([r['p_true'] for r in G]) / CMH2O:.1f} cm H2O median")
        print(f"  true pulse rendered at the nominal pressure (best peak): RMS dB median {np.median(tl):.2f}, 90th pct {np.percentile(tl, 90):.2f}")
        print(f"  members at the nominal-pressure column (best): RMS dB median {np.nanmedian(conv_min):.3f}  (exact members exist: should be ~0)")
        print(f"  all members at the nominal pressure: RMS dB median {np.median(allrms):.2f}; per-clip 95th pct median {np.median(spread):.2f}")
        # loss vs gap/peak distance from the best nominal-column member
        d_gap, d_l = [], []
        for r, c in zip(nm, nomcol):
            if not len(c):
                continue
            ref = c[np.argmin(c[:, 4])]
            d_gap += list(np.abs(r["members"][:, 2] - ref[2])); d_l += list(r["members"][:, 4])
        d_gap, d_l = np.array(d_gap), np.array(d_l)
        for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 1)):
            s = (d_gap >= lo) & (d_gap < hi)
            if s.any():
                print(f"    |gap/peak - convention's| {lo:.2f}-{hi:.2f}: RMS dB median {np.median(d_l[s]):.2f} (n {s.sum()})")


if __name__ == "__main__":
    main()
