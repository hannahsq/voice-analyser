"""D-247 feasibility (cited as seen): true glottal area cycles against two heads' estimates (bi1, seed 243, vibrato versions), nine
evaluation clips: one per family x f0 third, each the clip whose W1L misfit is nearest its cell's median (typical,
not best). Heads: W1L (shape + spectrum, 1e-3, 80 epochs) and W1 S (spectrum only, 40 epochs)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import d228_unnormalised_head as D8
    Te = dict(np.load(ROOT / "cache/d244/truth_eval.npz"))
    tru = D8._shape(np.nan_to_num(Te["area"]))
    hL = "bi1_W1L_LS1_s243"
    eL = D8._shape(np.load(ROOT / f"cache/d244/long_w1l/head_{hL}.npz")["est_vibrato"])
    hS = "bi1_W1_S_s243"
    eS = D8._shape(np.load(ROOT / f"cache/d244/head_{hS}.npz")["est_vibrato"])
    rec = []
    for f in sorted((ROOT / "cache/d244/long_w1l/score").glob("*.json")):
        s = json.loads(f.read_text())
        s2 = json.loads((ROOT / "cache/d244/score" / f.name).read_text())
        if s["vibrato"].get(hL) is None or s2["vibrato"].get(hS) is None:
            continue
        rec.append((int(f.stem), s["family"], s["f0"], s["vibrato"][hL], s2["vibrato"][hS]))
    f0 = np.array([r[2] for r in rec])
    th = np.quantile(f0, [1 / 3, 2 / 3])
    fams = ("rosenberg", "lf", "chimera")
    names = {"rosenberg": "Rosenberg", "lf": "LF", "chimera": "CHIMERA"}
    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    fig, axes = plt.subplots(3, 3, figsize=(12, 9.6), sharex=True, sharey=True)
    x = np.arange(256) / 256
    for r_, fam in enumerate(fams):
        for c_, (lo, hi, lab) in enumerate(((0, th[0], "low f0"), (th[0], th[1], "mid f0"), (th[1], 1e9, "high f0"))):
            cell = [r for r in rec if r[1] == fam and lo <= r[2] < hi]
            m = np.median([r[3] for r in cell])
            i, _, f0i, mL, mS = min(cell, key=lambda r: abs(r[3] - m))
            ax = axes[r_, c_]
            ax.plot(x, tru[i], color="#257de0", lw=2.2, label="True area cycle")
            ax.plot(x, eL[i], color="#f47230", lw=2, ls=(0, (5, 2)), label="W1L: shape + spectrum loss")
            ax.plot(x, eS[i], color="#00b894", lw=2, ls=(0, (1.5, 1.5)), label="W1 S: spectrum loss only")
            ax.set_title(f"{names[fam]}, {lab} ({f0i:.0f} Hz)", loc="left", fontsize=10, color=ink)
            ax.text(0.98, 0.96, f"re-render misfit\nW1L {mL:.2f} dB\nS {mS:.2f} dB", transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.5, color=ink2)
            ax.grid(color=grid, lw=0.8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#bbbbbb")
            ax.tick_params(colors=ink2, labelsize=8.5)
            if c_ == 0:
                ax.set_ylabel("Area / peak", color=ink2, fontsize=9)
            if r_ == 2:
                ax.set_xlabel("Phase (cycles)", color=ink2, fontsize=9)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper left", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.01, 0.995))
    fig.suptitle("Predicted against true glottal area cycles (trunk bi1, seed 243, vibrato clips; typical clip per cell)",
                 x=0.01, y=0.955, ha="left", fontsize=11, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT / "reports/analysis/d247/before_pulses_vs_truth.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
