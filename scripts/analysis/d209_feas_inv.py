# Cited by D-209's feasibility section (the exact inversion) as scratchpad/a1_inv.py; moved here 2026-12-08, imports renamed.
"""A1 feasibility (not registered): invert the coupled loop for the area, given the true tract, pressure and glottis."""
import sys
import numpy as np

sys.path.insert(0, "scripts/analysis")
import d209_feas as f  # noqa: E402

RHO, MU, KT = 1.14e-3, 1.86e-4, 1.0


def invert(pressure, resp, g, p_lung, gain=1.0, fs=16000.0):
    ul = np.cumsum(pressure) * gain
    n = len(ul)
    nf = 1 << int(np.ceil(np.log2(n + len(resp.h))))
    H = np.fft.rfft(resp.h, nf)
    ug = np.fft.irfft(np.fft.rfft(ul, nf) / H, nf)[:n]
    load = np.convolve(ug, resp.z)[:n]  # z * u, z[0] included
    pt = p_lung - load
    du = np.diff(ug, prepend=0.0) * fs
    a = np.zeros(n)
    d, l = g.depth_cm, g.length_cm
    for i in range(n):
        u = ug[i]
        if abs(u) < 1e-6 or pt[i] <= 0:
            continue
        # pt a^3 - rho d du a^2 - (kt rho u|u| / 2) a - 12 mu d l^2 u = 0
        r = np.roots([pt[i], -RHO * d * du[i], -KT * RHO * u * abs(u) / 2, -12 * MU * d * l * l * u])
        r = r[np.isreal(r)].real
        r = r[r > 0]
        if len(r):
            a[i] = r.max()
    return a, ug


def main():
    isrc, g, resp, shape = f.setup()
    f0 = 150.0
    per = int(round(f.FS / f0))
    truth = (0.6, 2.0, 2.0, 0.02, 0.15, 0.12)
    y, a_true = f.render(isrc, g, resp, f0, truth)
    seg = slice(2000, 4000)
    for gain in (1.0, 0.5, 0.8, 1.25, 2.0):
        a, ug = invert(y, resp, g, g.pressure, gain)
        A, T = a[seg], a_true[seg]
        e_abs = np.sqrt(np.mean((A - T) ** 2)) / T.max()
        e_shape = np.sqrt(np.mean((A / A.max() - T / T.max()) ** 2))
        oq = lambda x: np.mean(x > x.min() + 0.1 * (x.max() - x.min()))
        print(f"gain {gain:4.2f}: abs err {e_abs:.4f}  shape err {e_shape:.4f}  peak ratio {A.max() / T.max():.3f}  "
              f"OQ {oq(A):.3f} vs {oq(T):.3f}  gap/peak {A.min() / A.max():.3f} vs {T.min() / T.max():.3f}")


if __name__ == "__main__":
    main()
