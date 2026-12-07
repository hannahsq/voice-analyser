"""D-209 figure (after the result): why gap/peak is ambiguous. For one clip near the median ambiguity: (a) gap/peak over
the level x lung-pressure grid (valid members only, the truth marked); (b) three exact solutions' normalised cycles
(lowest valid level, the true level, highest valid level, at the grid pressure nearest the truth); (c) their
transglottal pressure over the cycle, as a fraction of the lung pressure.

    python scripts/analysis/d209_gap_family.py [--family rosenberg] [--out reports/analysis/d209/gap_family.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    import d209_area_ambiguity as m
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="rosenberg", choices=m.FAMILIES)
    ap.add_argument("--f0-max", type=float, default=250.0)
    ap.add_argument("--out", type=Path, default=Path("reports/analysis/d209/gap_family.png"))
    a = ap.parse_args()
    z = dict(np.load("cache/d209/clips.npz"))
    valid = z["status"] == 0
    amb = m._amb(z, "gap", valid)
    ok = (z["exact"] < m.EXACT_TOL) & (z["family"] == a.family) & (z["f0"] < a.f0_max) & np.isfinite(amb)
    med = np.nanmedian(amb[z["exact"] < m.EXACT_TOL])
    k = int(np.flatnonzero(ok)[np.argmin(np.abs(amb[ok] - med))])
    i = int(z["i"][k])
    d = m._draw(i)
    area, y, resp, g, _ = m.make_clip(d)
    ug = m.glottal_flow(y, resp)
    sl = slice(int(m.WIN[0] * m.FS), int(m.WIN[1] * m.FS))
    load = np.convolve(ug, resp.z)[: len(ug)][sl]
    G = np.where(valid[k], z["M_gap"][k], np.nan)
    pi = int(np.argmin(np.abs(m.PRESSURES - g.pressure)))
    col = np.flatnonzero(valid[k][:, pi])
    li_true = int(np.argmin(np.abs(np.log(m.LEVELS))))
    picks = [(col.min(), ORANGE), (li_true, BLUE), (col.max(), AQUA)]
    cy_t = m.cycle(area[sl], d["f0"], m.WIN[0])
    rot = int(np.argmin(cy_t))
    ph = np.arange(m.BINS) / m.BINS

    fig = plt.figure(figsize=(12.5, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15])
    ax0, ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    cmap = LinearSegmentedColormap.from_list("blue", ["#e8f1fc", "#9cc4f2", BLUE, "#0b3d7a"])
    im = ax0.pcolormesh(m.PRESSURES / 980.665, m.LEVELS, G, cmap=cmap, shading="nearest")
    ax0.set_yscale("log")
    ax0.plot([g.pressure / 980.665], [1.0], marker="o", ms=9, mfc="none", mec=INK, mew=1.6, ls="none", label="truth")
    for li, c in picks:
        ax0.plot([m.PRESSURES[pi] / 980.665], [m.LEVELS[li]], marker="s", ms=7, color=c, mec="white", mew=1.2, ls="none")
    cb = fig.colorbar(im, ax=ax0, shrink=0.85)
    cb.set_label("gap / peak", color=INK)
    ax0.set_xlabel("assumed lung pressure (cm H₂O)", color=INK)
    ax0.set_ylabel("assumed level (× true)", color=INK)
    ax0.set_title("(a) every exact solution's gap/peak\n(blank: invalid)", color=INK, fontsize=10)
    ax0.legend(loc="lower right", fontsize=8.5, frameon=True)
    for li, c in picks:
        lv = m.LEVELS[li]
        ai = m.invert(ug * lv, resp, g, m.PRESSURES[pi], sl)
        cy = m.cycle(ai, d["f0"], m.WIN[0])
        yv = np.roll(cy, -rot) / cy.max()
        lab = f"level ×{lv:.2f}: gap/peak {yv.min():.2f}" + (" (true level)" if li == li_true else "")
        ax1.plot(ph, yv, color=c, lw=2.0, label=lab)
        pt = (m.PRESSURES[pi] - lv * load) / m.PRESSURES[pi]
        cp = np.roll(m.cycle(pt, d["f0"], m.WIN[0]), -rot)
        ax2.plot(ph, cp, color=c, lw=2.0, label=f"level ×{lv:.2f}")
    ax1.plot(ph, np.roll(cy_t, -rot) / cy_t.max(), color=INK, lw=1.0, ls=(0, (3, 2)), label=f"truth: gap/peak {cy_t.min() / cy_t.max():.2f}")
    ax1.set_xlabel("cycle phase (from the area's minimum)", color=INK)
    ax1.set_ylabel("area / its peak", color=INK)
    ax1.set_title(f"(b) three exact solutions at {m.PRESSURES[pi] / 980.665:.1f} cm H₂O\n(each re-renders the same audio)",
                  color=INK, fontsize=10)
    ax1.legend(fontsize=8.5, frameon=False, loc="lower center")
    ax2.axhline(0, color=INK2, lw=0.8)
    ax2.set_xlabel("cycle phase (from the area's minimum)", color=INK)
    ax2.set_ylabel("(lung pressure − tract load) / lung pressure", color=INK)
    ax2.set_title("(c) the pressure left to drive the glottis\n(the load scales with the assumed level)", color=INK, fontsize=10)
    ax2.legend(fontsize=8.5, frameon=False, loc="lower right")
    for ax in (ax0, ax1, ax2):
        ax.tick_params(colors=INK2, labelsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
    fam = {"lf": "LF-derived", "rosenberg": "Rosenberg-family", "chimera": "CHIMERA"}[d["family"]]
    fig.suptitle(f"D-209: why gap/peak is ambiguous. Clip {i}, {fam} pulse, f0 {d['f0']:.0f} Hz, tract {d['L']:.1f} cm, "
                 f"true lung pressure {g.pressure / 980.665:.1f} cm H₂O (gap/peak ambiguity {amb[k]:.2f}, median {med:.2f})",
                 color=INK, fontsize=10.5)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"clip {i} -> {a.out}")


if __name__ == "__main__":
    main()
