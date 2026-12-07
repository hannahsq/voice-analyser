"""D-209 figure (after the result): one clip whose inversion fails even at its own level and pressure, and why. The
transglottal pressure (lung pressure less the tract's load, z * U) dips below zero, where the registered validity rule
has no area, although the coupled loop renders through it.

    python scripts/analysis/d209_fail_example.py [--family lf] [--f0-max 300] [--out reports/analysis/d209/fail_example.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BLUE, ORANGE, INK, INK2, SHADE = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
CM_H2O = 980.665  # dyn/cm^2


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    import d209_area_ambiguity as m
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="lf", choices=m.FAMILIES)
    ap.add_argument("--f0-max", type=float, default=300.0)
    ap.add_argument("--periods", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=Path("reports/analysis/d209/fail_example.png"))
    a = ap.parse_args()
    z = dict(np.load("cache/d209/clips.npz"))
    cand = np.flatnonzero(np.isinf(z["exact"]) & (z["family"] == a.family) & (z["f0"] < a.f0_max))
    assert len(cand), "no failing clip matches"
    i = int(z["i"][cand[0]])
    d = m._draw(i)
    area, y, resp, g, _shape = m.make_clip(d)
    ug = m.glottal_flow(y, resp)
    sl = slice(int(m.WIN[0] * m.FS), int(m.WIN[1] * m.FS))
    a_inv = m.invert(ug, resp, g, g.pressure, sl)
    load = np.convolve(ug, resp.z)[: len(ug)]
    pt = (g.pressure - load[sl]) / CM_H2O
    t = np.arange(sl.start, sl.stop) / m.FS * 1000.0
    bad = ~np.isfinite(a_inv)
    # a window of a few periods starting a little before the first failing sample
    per = m.FS / d["f0"]
    k0 = max(0, int(np.flatnonzero(bad)[0] - 0.5 * per))
    w = slice(k0, min(len(t), int(k0 + a.periods * per)))
    tw, badw = t[w], bad[w]

    fig, ax = plt.subplots(3, 1, figsize=(8.5, 7.2), sharex=True, constrained_layout=True)
    runs = np.flatnonzero(np.diff(np.r_[0, badw.astype(int), 0]))
    for axx in ax:
        for s0, s1 in zip(runs[::2], runs[1::2]):
            axx.axvspan(tw[s0], tw[min(s1, len(tw) - 1)], color=SHADE, lw=0, zorder=0)
        axx.grid(axis="y", color="#eeeeee", lw=0.8)
        for sp in ("top", "right"):
            axx.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            axx.spines[sp].set_color(INK2)
        axx.tick_params(colors=INK2, labelsize=9)
    ax[0].plot(tw, area[sl][w], color=BLUE, lw=2.2, label="true area (rendered)")
    ax[0].plot(tw, a_inv[w], color=ORANGE, lw=1.4, label="inverted at the true level and pressure")
    ax[0].set_ylabel("glottal area (cm²)", color=INK)
    ax[1].plot(tw, ug[sl][w], color=BLUE, lw=2.0, label="glottal flow (from the audio)")
    ax[1].axhline(0, color=INK2, lw=0.8)
    ax[1].set_ylabel("flow (cm³/s)", color=INK)
    ax[2].plot(tw, pt[w], color=BLUE, lw=2.0, label="lung pressure − tract load (z ∗ U)")
    ax[2].axhline(0, color=INK2, lw=0.8)
    ax[2].set_ylabel("transglottal pressure (cm H₂O)", color=INK)
    ax[2].set_xlabel("time (ms)", color=INK)
    shade = Patch(color=SHADE, label="inversion has no area (pressure ≤ 0)")
    for axx in ax:
        h, lab = axx.get_legend_handles_labels()
        axx.legend(h + [shade], lab + [shade.get_label()], loc="upper right", fontsize=8.5, frameon=False, labelcolor=INK)
    fam = {"lf": "LF-derived", "rosenberg": "Rosenberg-family", "chimera": "CHIMERA"}[d["family"]]
    fig.suptitle(f"D-209: where the inversion fails. Clip {i}, {fam} pulse, f0 {d['f0']:.0f} Hz, tract {d['L']:.1f} cm, "
                 f"lung pressure {g.pressure / CM_H2O:.1f} cm H₂O", color=INK, fontsize=10.5)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"clip {i}: {int(bad.sum())} failing samples of {len(bad)}; min transglottal pressure {pt.min():.2f} cm H2O; "
          f"min flow {ug[sl].min():.3g} cm^3/s -> {a.out}")


if __name__ == "__main__":
    main()
