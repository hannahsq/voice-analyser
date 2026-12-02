r"""Mechanics check, no model (docs/considering.md, 2026-12-02): refit Story's (2005) tier II constriction to the
measured nasal murmurs of Story, Titze & Hoffman (1996), matching the nostril output's zeros as well as the shapes,
then vary the fit (context vowel, place, range) and see whether the three places keep their zeros apart.

    python murmur_refit.py STH96_TABLE_JSON OUT_JSON

STH96_TABLE_JSON: {"areas_cm2": {"m": [...], "n": [...], "ng": [...], ...}, "dx_cm": 0.396825} (Table III, sections
glottis to lips). Port 8 cm above the glottis (STH96's text), areas from the text (/m/ 1.04, /n/ 1.09, /ŋ/ 1.26 cm2).
The skew convention doesn't matter here: swapping which side sc lengthens is the same as replacing sc by 1 / sc, and
sc is fitted freely.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PORT_CM = 8.0
ANP = {"m": 1.04, "n": 1.09, "ng": 1.26}
STORY05 = {  # Story (2005) Table I: q1, q2, lc, rc, sc, mc (read from the page; text extraction drops minus signs)
    "m": (0.0, -3.0, 44.0, 4.0, 1.0, 1.1),
    "n": (-0.5, 0.4, 38.0, 11.0, 3.0, 1.3),
    "ng": (3.0, -1.0, 31.0, 8.0, 1.5, 2.0),
}
F_MAX = 5000.0
W_SHAPE, W_ZERO = 0.5, 50.0  # cm2 rms and cents counted as one unit of error each


def _ml():
    spec = importlib.util.spec_from_file_location("ml", ROOT / "scripts/analysis/murmur_labels.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def shape(theta, n=44):
    from voice_analyser_synth.synth import tube

    q1, q2, lc, rc, sc, mc = theta
    base = tube.vowel_areas(q1, q2)
    a_lc = float(np.interp(lc, np.arange(1, n + 1), base))
    return base * tube.constriction(n, max(a_lc, 1e-6), lc, 0.0, rc, sc, mc)


def zeros(areas, dx, ml, f_max=F_MAX):
    """The nostril output's zeros from the oral side branch: port junction to the first closed section."""
    from voice_analyser_synth.synth import branches
    from voice_analyser_synth.synth.tube import TubeShape, chain_matrix

    closed = np.flatnonzero(areas <= 1e-9)
    if not len(closed):
        return None, np.zeros(0)
    k = int(closed[0]) - 1
    j = branches.port_junction(PORT_CM * dx / 0.396825, len(areas), dx)
    if k <= j:
        return k, np.zeros(0)
    hi = TubeShape(areas[j + 1: k + 1], np.full(k - j, dx), 1.0)
    z = ml._roots(lambda s: chain_matrix(s, hi)[0], f_max=f_max, bws=(60.0,))
    return k, z.imag / (2 * np.pi)


def cost(theta, target_a, target_z, dx, ml):
    q1, q2, lc, rc, sc, mc = theta
    if not (1 < lc <= 44 and 1 <= rc <= 20 and 0.1 <= sc <= 10 and 1.0 <= mc <= 3 and abs(q1) <= 6 and abs(q2) <= 6):
        return 1e6
    a = shape(theta)
    _, z = zeros(a, dx, ml)
    zc = 0.0
    for i, t in enumerate(target_z):
        zc += (1200 * np.log2(z[i] / t) / W_ZERO) ** 2 if i < len(z) else 100.0
    rms = np.sqrt(np.mean((a - target_a) ** 2))
    return (rms / W_SHAPE) ** 2 + zc


def main(table: Path, out: Path) -> None:
    from scipy.optimize import minimize

    from voice_analyser_synth.synth import tube

    ml = _ml()
    T = json.loads(table.read_text(encoding="utf-8"))
    dx = T["dx_cm"]
    res = {}
    for n in ("m", "n", "ng"):
        meas = np.array(T["areas_cm2"][n])
        assert len(meas) == 44
        _, mz = zeros(meas, dx, ml)
        target_z = mz[:2]
        s05 = np.array(STORY05[n])
        _, z05 = zeros(shape(s05), dx, ml)
        best = None
        for start in [s05] + [s05 + np.r_[np.random.default_rng(i).normal(0, [1.0, 1.0, 1.5, 2.0, 0.5, 0.2])] for i in range(7)]:
            r = minimize(cost, start, args=(meas, target_z, dx, ml), method="Nelder-Mead",
                         options=dict(maxiter=1500, xatol=1e-3, fatol=1e-4))
            if best is None or r.fun < best.fun:
                best = r
        th = best.x
        a = shape(th)
        _, zf = zeros(a, dx, ml)
        R = float(np.corrcoef(a, meas)[0, 1])
        rms = float(np.sqrt(np.mean((a - meas) ** 2)))
        # variation around the fit: the context vowel's substrate, place, range, skew, magnitude
        cen = tube.vowel_centres(tube.STORY_LENGTH_CM)
        var = {}
        for ctx in ("A", "i", "u", "N"):
            q1, q2 = cen[ctx]
            var[f"ctx_{ctx}"] = zeros(shape((q1, q2, *th[2:])), dx, ml)[1][:2].tolist()
        rng = np.random.default_rng(0)
        jit = []
        for _ in range(200):
            t2 = th * np.r_[1, 1, 1, np.exp(rng.normal(0, 0.2)), np.exp(rng.normal(0, 0.3)), 1] + np.r_[
                rng.normal(0, 0.5), rng.normal(0, 0.5), rng.normal(0, 1.0), 0, 0, rng.normal(0, 0.1)]
            t2[5] = max(t2[5], 1.0)
            t2[2] = min(t2[2], 44.0)
            z = zeros(shape(t2), dx, ml)[1]
            jit.append(float(z[0]) if len(z) else np.nan)
        res[n] = dict(measured_zeros=mz.tolist(), story05_zeros=z05.tolist(), fit=th.tolist(), fit_zeros=zf.tolist(),
                      fit_R=R, fit_rms=rms, cost=float(best.fun), context=var, jitter_first_zero=jit)
        print(f"/{n}/ measured zeros {np.round(mz).astype(int).tolist()}; Story 2005 fit {np.round(z05).astype(int).tolist()}")
        print(f"     refit q1 {th[0]:.2f} q2 {th[1]:.2f} lc {th[2]:.1f} rc {th[3]:.1f} sc {th[4]:.2f} mc {th[5]:.2f}: "
              f"zeros {np.round(zf).astype(int).tolist()}, shape R {R:.2f} rms {rms:.2f} cm2")
        print(f"     same constriction on context vowels: " + "; ".join(f"{k[4:]} {np.round(v).astype(int).tolist()}" for k, v in var.items()))
        j = np.array(jit)
        print(f"     jittered (200; q +-0.5, lc +-1 section, rc x e^N(0,0.2), sc x e^N(0,0.3), mc +-0.1): first zero "
              f"median {np.nanmedian(j):.0f} Hz, 5-95 % {np.nanpercentile(j, 5):.0f}-{np.nanpercentile(j, 95):.0f}, none below 5 kHz {np.mean(np.isnan(j)):.0%}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
