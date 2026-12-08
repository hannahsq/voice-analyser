# Cited by D-209's feasibility section (the ripple criterion on 6 truths) as scratchpad/a1_level.py; moved here 2026-12-08, imports renamed.
"""A1 feasibility (not registered, seed 9998): does minimising the inverted area's energy near and above F1 pick the true level?"""
import sys
import numpy as np

sys.path.insert(0, "scripts/analysis")
import d209_feas as f  # noqa: E402
import d209_feas_inv as v  # noqa: E402


def ripple(a, f1, fs=16000.0):
    x = a[2000:4400]
    x = (x - x.mean()) * np.hanning(len(x))
    s = np.abs(np.fft.rfft(x)) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / fs)
    return s[fr > 0.7 * f1].sum() / s.sum()


def main():
    from voice_analyser_synth.synth import tube
    rng = np.random.default_rng(9998)
    gains = np.exp(np.linspace(np.log(0.5), np.log(1.6), 23))
    lo = np.array([0.35, 0.8, 1.0, 0.0, 0.0, 0.03]); hi = np.array([0.9, 4.0, 4.0, 0.04, 0.4, 0.3])
    for t in range(6):
        q1, q2, L = rng.uniform(-3, 3), rng.uniform(-2, 2), rng.uniform(13, 18)
        if tube.vowel_areas(q1, q2).min() < 0.1:
            continue
        isrc, g, resp, shape = f.setup(L, q1, q2)
        f1 = tube.poles(shape)[0][0]
        f0 = rng.uniform(90, 300)
        p = lo + (hi - lo) * rng.uniform(size=6)
        y, a_true = f.render(isrc, g, resp, f0, p)
        r = []
        for gn in gains:
            a, _ = v.invert(y, resp, g, g.pressure, gn)
            r.append(ripple(a, f1) if a[2000:4400].max() < 5 * a_true.max() else np.inf)
        r = np.array(r)
        ip = np.argmin(r)
        print(f"f0 {f0:5.0f} F1 {f1:5.0f} peak {p[5]:.3f} gap {p[4]:.2f}: best level x{gains[ip]:.2f}; "
              f"ripple at 1: {r[np.argmin(abs(gains - 1))]:.2e}, at best {r[ip]:.2e}, at 0.7 {r[np.argmin(abs(gains - 0.7))]:.2e}, 1.3 {r[np.argmin(abs(gains - 1.3))]:.2e}")


if __name__ == "__main__":
    main()
