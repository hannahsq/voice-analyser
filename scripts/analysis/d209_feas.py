# Cited by D-209's feasibility section (scratch scripts, seeds 9998-9999) as scratchpad/a1_feas.py; moved here 2026-12-08.
"""A1 feasibility (not registered; seed 9999): render time, and whether Nelder-Mead recovers an in-family area pulse
through the coupled tube with the true tract and pressure."""
import sys
import time
import numpy as np

FS = 16000.0
DUR = 0.3
TAIL = 0.1


def setup(L=16.0, q1=0.5, q2=-0.5):
    sys.path.insert(0, "scripts/analysis")
    import d202_resynth_source as d2
    from voice_analyser_synth.synth import interactive as isrc, tube
    shape = tube.build_shape(q1, q2, L, area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
    g = d2.nominal_glottis(L)
    resp = isrc.tract_responses(shape, FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
    return isrc, g, resp, shape


def render(isrc, g, resp, f0, p):
    te, sq, clo, ret, gap, peak = p
    n = int(DUR * FS)
    cyc = f0 * np.arange(n) / FS
    a = peak * (gap + (1 - gap) * isrc.area_pulse(cyc, te, sq, 0.0, clo, ret))
    c = n // 16 + 1
    r = isrc.render(a, [resp], np.zeros(c, np.int64), np.zeros(c), g, 16, FS, True)
    return r["pressure"], a


def err(x, y, per):
    """Relative waveform error over the tail, gain and lag (within a period) free."""
    m = int(TAIL * FS)
    x, y = x[-m - per:], y[-m:]
    best = np.inf
    for k in range(per):
        xs = x[k:k + m]
        gfit = (xs @ y) / (xs @ xs + 1e-30)
        best = min(best, np.sum((y - gfit * xs) ** 2) / np.sum(y * y))
    return best


def main():
    from scipy.optimize import minimize
    isrc, g, resp, shape = setup()
    rng = np.random.default_rng(9999)
    print("glottis", g, "epi", shape.areas[:6].mean())
    f0 = 150.0
    t = time.time()
    for _ in range(5):
        render(isrc, g, resp, f0, (0.6, 2.0, 1.5, 0.01, 0.1, g.peak_area_cm2))
    print(f"render {(time.time() - t) / 5 * 1000:.1f} ms")
    per = int(round(FS / f0))
    lo = np.array([0.35, 0.8, 1.0, 0.0, 0.0, 0.02]); hi = np.array([0.95, 4.0, 4.0, 0.05, 0.5, 0.4])
    for trial in range(3):
        truth = lo + (hi - lo) * rng.uniform(size=6)
        y, a_true = render(isrc, g, resp, f0, truth)
        def obj(z):
            p = lo + (hi - lo) * np.clip(z, 0, 1)
            return err(render(isrc, g, resp, f0, p)[0], y, per)
        t = time.time()
        best = None
        for z0 in (np.full(6, 0.5), rng.uniform(size=6)):
            r = minimize(obj, z0, method="Nelder-Mead", options={"maxfev": 600, "xatol": 1e-3, "fatol": 1e-6})
            if best is None or r.fun < best.fun:
                best = r
        p = lo + (hi - lo) * np.clip(best.x, 0, 1)
        _, a_fit = render(isrc, g, resp, f0, p)
        cyc = slice(-per, None)
        sh = np.sqrt(np.mean((a_fit[cyc] / a_fit[cyc].max() - a_true[cyc] / a_true[cyc].max()) ** 2))
        print(f"trial {trial}: {time.time() - t:.0f} s, err {best.fun:.2e}, nfev {best.nfev}")
        print("   truth", np.round(truth, 3)); print("   fit  ", np.round(p, 3), f"shape RMS {sh:.3f}")


if __name__ == "__main__":
    main()
