r"""D-180: a Story-Titze body-cover glottis. This file holds the model itself, written from the papers:

- the three-mass equations of motion, collisions and glottal pressures: Story & Titze (1995), JASA 97(2), 1249-1260,
  doi:10.1121/1.412234 (Eqs. 1-11, 17, 19-23);
- the parameters from muscle activation (a_CT, a_TA, a_LC): Titze & Story (2002), JASA 112(3), 1064-1076,
  doi:10.1121/1.1496080 (Eqs. 43-63, Table I; male constants; damping ratios 0.1 / 0.6 / 0.1).

Units are cgs throughout (cm, g, s, dyn), as KL's.

    python d180_bodycover.py rules OUT_DIR       (the lumped constants on a grid, against the papers' Figs. 7-8)
    python d180_bodycover.py decoupled OUT_DIR   (no tract, as Titze & Story's Figs. 3 and 5: implementation check)
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# Titze & Story (2002), male
L0, T0 = 1.6, 0.30  # cm: resting length, vibrating thickness at resting length
D_MUC, D_LIG, D_MUS = 0.2, 0.2, 0.4  # cm
G, R, H = 0.2, 3.0, 0.2  # elongation rule
RHO_T = 1.04  # g/cm^3, tissue
MU_C, MU_B = 5000.0, 10000.0  # dyn/cm^2 (500 Pa cover, 1000 Pa TA muscle)
KPA = 1.0e4  # dyn/cm^2 per kPa
# Table I: eps1, eps2, sigma0 (kPa), sigma2 (kPa), C. The mucosa's eps2 is printed +0.35; -0.35 reproduces the paper's
# own Fig. 7a (k1 100000 dyn/cm at a_CT 0.22, 200000 at 0.45, 800000 at 0.85), +0.35 gives 5-10x less (`rules` check)
PASSIVE = {"muc": (-0.5, -0.35, 0.5, 30.0, 4.4), "lig": (-0.5, -0.00, 0.4, 1.393, 17.0), "mus": (-0.5, -0.05, 1.0, 1.50, 6.5)}
SIGMA_M, EPS_M, B_ACT = 105.0, 0.4, 1.07  # TA active stress (kPa), optimum strain, curvature
ZETA = (0.1, 0.6, 0.1)  # lower, upper, body (Titze & Story 2002)
ZETA_COL = 0.4  # added to a cover mass's ratio in collision (Story & Titze 1995, Eqs. 9-10)
ETA = 100.0  # cm^-2, spring nonlinearity (Story & Titze 1995)
ETA_COL, H_COL = 500.0, 3.0  # collision spring nonlinearity and stiffness factor (h = 3 k)


def passive(eps: float, layer: str) -> float:
    """Passive stress (dyn/cm^2), Titze & Story (2002) Eq. 54."""
    e1, e2, s0, s2, c = PASSIVE[layer]
    if eps < e1:
        return 0.0
    s = -(s0 / e1) * (eps - e1)
    if eps > e2:
        s += s2 * (np.exp(c * (eps - e2)) - c * (eps - e2) - 1.0)
    return s * KPA


@dataclass
class Folds:
    """The three-mass constants for one muscle setting."""
    a_ct: float
    a_ta: float
    a_lc: float
    eps: float
    L: float  # cm
    T: float
    zn: float
    Db: float
    Dc: float
    xi01: float  # rest half-widths, cm: lower and upper
    xi02: float
    m1: float  # g
    m2: float
    M: float
    k1: float  # dyn/cm
    k2: float
    kc: float
    K: float


def rules(a_ct: float, a_ta: float, a_lc: float) -> Folds:
    """Titze & Story (2002) Eqs. 43-63 for the three-mass model."""
    eps = G * (R * a_ct - a_ta) - H * a_lc  # 55
    L = L0 * (1.0 + eps)  # 56
    T = T0 / (1.0 + 0.8 * eps)  # 59
    zn = (1.0 + a_ta) * T / 3.0  # 58
    Db = (a_ta * D_MUS + 0.5 * D_LIG) / (1.0 + 0.2 * eps)  # 60
    Dc = (D_MUC + 0.5 * D_LIG) / (1.0 + 0.2 * eps)  # 61
    xi02 = 0.25 * L0 * (1.0 - 2.0 * a_lc)  # 62
    xi01 = xi02 + T * (0.05 - 0.15 * a_ta)  # 63: xi_c = xi01 - xi02
    s_lig = passive(eps, "lig")
    s_mus = a_ta * SIGMA_M * KPA * max(0.0, 1.0 - B_ACT * (eps - EPS_M) ** 2) + passive(eps, "mus")  # 53
    s_b = (0.5 * s_lig * D_LIG + s_mus * D_MUS) / Db  # 51
    s_c = (passive(eps, "muc") * D_MUC + 0.5 * s_lig * D_LIG) / Dc  # 52
    r = zn / T
    k1 = 2 * MU_C * (L * T / Dc) * r + np.pi**2 * s_c * (Dc / L) * zn  # 44
    k2 = 2 * MU_C * (L * T / Dc) * (1 - r) + np.pi**2 * s_c * (Dc / L) * T * (1 - r)  # 45
    kc = (0.5 * MU_C * (L * Dc / T) / (1 / 3 - r * (1 - r)) - 2 * MU_C * (L * T / Dc)) * r * (1 - r)  # 46
    K = 2 * MU_B * L * T / Db + np.pi**2 * s_b * (Db / L) * T  # 49
    return Folds(a_ct, a_ta, a_lc, eps, L, T, zn, Db, Dc, xi01, xi02, RHO_T * L * T * Dc * r, RHO_T * L * T * Dc * (1 - r),
                 RHO_T * L * T * Db, k1, k2, kc, K)


# ----------------------------------------------------------------------------- dynamics


def forces_glottis(f: Folds, x1: float, x2: float, ps: float, pi: float) -> tuple[float, float, float, float]:
    """Story & Titze (1995) Eqs. 11, 17, 19-23: glottal areas (lower, upper) and the aerodynamic forces on the lower and
    upper masses, from the subglottal (ps) and supraglottal (pi) pressures at the glottis."""
    a1 = 2.0 * f.L * max(f.xi01 + x1, 0.0)
    a2 = 2.0 * f.L * max(f.xi02 + x2, 0.0)
    if a1 <= 0.0 and a2 <= 0.0:  # both in collision
        p1, p2 = 0.0, 0.0
    elif a1 <= 0.0:  # lower in collision: within it 0, above it pi
        p1, p2 = 0.0, pi
    elif a2 <= 0.0:  # upper in collision: below it ps
        p1, p2 = ps, 0.0
    elif a2 < a1:  # minimum at the upper mass: Bernoulli in the lower region, jet above
        p1, p2 = ps - (ps - pi) * (a2 / a1) ** 2, pi
    else:  # minimum at the lower mass: jet through both
        p1, p2 = pi, pi
    return a1, a2, p1 * f.L * f.zn, p2 * f.L * (f.T - f.zn)


class Integrator:
    """The three masses, stepped by semi-implicit Euler at fs. State: displacements x1, x2, xb from rest and their
    velocities."""

    def __init__(self, f: Folds, fs: float):
        self.f, self.dt = f, 1.0 / fs
        self.x = np.zeros(3)
        self.v = np.zeros(3)
        self.d = np.array([2 * ZETA[0] * np.sqrt(f.m1 * f.k1), 2 * ZETA[1] * np.sqrt(f.m2 * f.k2), 2 * ZETA[2] * np.sqrt(f.M * f.K)])
        self.dc = np.array([2 * ZETA_COL * np.sqrt(f.m1 * f.k1), 2 * ZETA_COL * np.sqrt(f.m2 * f.k2)])

    def step(self, ps: float, pi: float) -> tuple[float, float]:
        f = self.f
        x1, x2, xb = self.x
        v1, v2, vb = self.v
        a1, a2, fe1, fe2 = forces_glottis(f, x1, x2, ps, pi)
        y1, y2 = x1 - xb, x2 - xb
        fk1 = -f.k1 * (y1 + ETA * y1**3)
        fk2 = -f.k2 * (y2 + ETA * y2**3)
        fkb = -f.K * (xb + ETA * xb**3)
        fkc = -f.kc * (x1 - x2)  # on the lower mass; the upper gets -fkc
        d1 = self.d[0] + (self.dc[0] if f.xi01 + x1 < 0 else 0.0)
        d2 = self.d[1] + (self.dc[1] if f.xi02 + x2 < 0 else 0.0)
        fd1, fd2, fdb = -d1 * (v1 - vb), -d2 * (v2 - vb), -self.d[2] * vb
        c1 = f.xi01 + x1
        c2 = f.xi02 + x2
        fc1 = -H_COL * f.k1 * (c1 + ETA_COL * c1**3) if c1 < 0 else 0.0
        fc2 = -H_COL * f.k2 * (c2 + ETA_COL * c2**3) if c2 < 0 else 0.0
        acc = np.array([(fk1 + fd1 + fkc + fe1 + fc1) / f.m1, (fk2 + fd2 - fkc + fe2 + fc2) / f.m2,
                        (fkb + fdb - (fk1 + fd1 + fk2 + fd2)) / f.M])
        self.v = self.v + acc * self.dt
        self.x = self.x + self.v * self.dt
        return a1, a2


def decoupled(f: Folds, ps: float, dur: float = 0.2, fs: float = 128000.0) -> np.ndarray:
    """Glottal area (min of lower and upper) per sample with no tract (pi = 0), as Titze & Story (2002) ran them."""
    it = Integrator(f, fs)
    n = int(dur * fs)
    area = np.empty(n)
    for i in range(n):
        a1, a2 = it.step(ps, 0.0)
        area[i] = min(a1, a2)
    return area


def f0_and_peak(area: np.ndarray, fs: float, last: float = 0.1) -> tuple[float, float, float]:
    """(f0 from mean-crossings over the last `last` s, the median cycle peak, the minimum) of an area track."""
    a = area[-int(last * fs):]
    z = np.flatnonzero((a[:-1] < a.mean()) & (a[1:] >= a.mean()))
    if len(z) < 3 or np.ptp(a) < 1e-4:
        return np.nan, float(a.max()), float(a.min())
    return float(fs / np.median(np.diff(z))), float(np.median([a[i:j].max() for i, j in zip(z[:-1], z[1:])])), float(a.min())


# ----------------------------------------------------------------------------- checks


def check_rules(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for a_ct in (0.0, 0.2, 0.5, 0.8):
        for a_ta in (0.1, 0.25, 0.5, 0.75):
            rows.append(asdict(rules(a_ct, a_ta, 0.5)))
    lines = ["D-180 rules check: the three-mass constants (a_LC 0.5) to compare with Titze & Story (2002) Figs. 7-8",
             f"{'a_CT':>5} {'a_TA':>5} {'eps':>6} {'m1 g':>7} {'m2 g':>7} {'M g':>7} {'k1':>9} {'k2':>9} {'kc':>8} {'K':>9}"]
    for r in rows:
        lines.append(f"{r['a_ct']:5.2f} {r['a_ta']:5.2f} {r['eps']:+6.3f} {r['m1']:7.4f} {r['m2']:7.4f} {r['M']:7.4f} "
                     f"{r['k1']:9.0f} {r['k2']:9.0f} {r['kc']:8.0f} {r['K']:9.0f}")
    print("\n".join(lines))
    (out / "d180_rules.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_decoupled(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    fs = 128000.0
    # Titze & Story (2002) Fig. 3: 0.8 kPa, a_CT 0.2; (a) a_LC 0.5 over a_TA, (b) a_TA 0.25 over a_LC
    cases = [("3a", 0.2, t, 0.5) for t in (0.025, 0.3, 0.5, 0.7)] + [("3b", 0.2, 0.25, l) for l in (0.425, 0.465, 0.5, 0.525)]
    ref = {("3a", 0.025): (111, 0.17), ("3a", 0.3): (128, 0.15), ("3a", 0.5): (131, 0.10), ("3a", 0.7): (123, 0.08),
           ("3b", 0.425): (114, 0.25), ("3b", 0.465): (156, 0.29), ("3b", 0.5): (121, 0.19), ("3b", 0.525): (113, 0.09)}
    lines = ["D-180 decoupled check (no tract, 0.8 kPa, 200 ms, last 100 ms), against Titze & Story (2002) Fig. 3 (their bar-plate model)",
             f"{'fig':>3} {'a_TA':>5} {'a_LC':>5} | {'f0':>6} {'peak':>6} {'min':>6} | paper f0, peak"]
    res = []
    for fig, a_ct, a_ta, a_lc in cases:
        f = rules(a_ct, a_ta, a_lc)
        area = decoupled(f, 0.8 * KPA, 0.2, fs)
        f0, pk, mn = f0_and_peak(area, fs)
        key = (fig, a_ta if fig == "3a" else a_lc)
        lines.append(f"{fig:>3} {a_ta:5.3f} {a_lc:5.3f} | {f0:6.1f} {pk:6.3f} {mn:6.3f} | {ref[key][0]}, {ref[key][1]}")
        res.append(dict(fig=fig, a_ct=a_ct, a_ta=a_ta, a_lc=a_lc, f0=f0, peak=pk, min=mn, paper=ref[key]))
        np.save(out / f"decoupled_{fig}_{a_ta:.3f}_{a_lc:.3f}.npy", area[::8].astype(np.float32))
    print("\n".join(lines))
    (out / "d180_decoupled.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d180_decoupled.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "rules":
        check_rules(Path(sys.argv[2]))
    elif cmd == "decoupled":
        check_decoupled(Path(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
