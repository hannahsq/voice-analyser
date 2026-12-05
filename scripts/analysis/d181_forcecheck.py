"""Closed-form forces (A14-A19) against the integral of A10's pressure profile (jet pressure Ps - Pkd above detachment)."""
import numpy as np
from voice_analyser_synth.synth import barplate as bp


def integral(p, s, ps, pkd):
    L, T, zn, xi0n, th0 = p[0], p[1], p[2], p[3], p[4]
    tn = np.tan(th0 + s[0])
    a1, a2, an, _, h1, h2 = bp._geom(p, s)
    ad, zd = bp._detach(p, a1, a2, tn, h1)
    z = np.linspace(0, T, 200001)
    a = 2 * L * (xi0n - (z - zn) * tn + s[1])
    P = np.where(z <= zd, ps - pkd * ad**2 / a**2, ps - pkd)
    lo, hi = z <= zn, z > zn
    return L * np.trapezoid(P[lo], z[lo]), L * np.trapezoid(P[hi], z[hi]), zd


def main():
    pl = bp.rules(0.2, 0.3, 0.45)
    p = pl.params()
    for th, xi in ((0.02, 0.02), (-0.02, 0.02), (-0.05, 0.03), (-0.08, 0.05), (0.05, 0.01)):
        s = np.array([th, xi, 0, 0, 0, 0.0])
        fa, ta = bp._forces(p, s, 8000.0, 0.0, 8000.0)
        fl, fu, zd = integral(p, s, 8000.0, 8000.0)
        zn, T = p[2], p[1]
        print(f"theta {th:+.2f} xi {xi:.2f} zd {zd:.3f} (zn {zn:.3f}, T {T:.3f}): closed F {fa:9.1f} T {ta:9.2f} | integral F {fl + fu:9.1f} "
              f"T {fl * zn / 2 - fu * (T - zn) / 2:9.2f}")


if __name__ == "__main__":
    main()
