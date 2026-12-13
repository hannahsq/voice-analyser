"""D-250, exploratory after the result (not registered): the /i/ F1 overread on D-250's fresh clips by F1/f0, against the closed poles (F) and the open-glottis ones (Fa), and the slope of predicted on true log F1."""
import json
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    n = 4000
    rows = [dict(np.load(Path("cache/d250/train/labels") / f"{j:05d}.npz")) for j in range(n)]
    F = np.array([r["F"][:3] for r in rows], float)
    Fa = np.array([r["Fa"][:3] for r in rows], float)
    f0 = np.array([float(r["f0"]) for r in rows])
    S = json.loads(Path("cache/d250/scores.json").read_text())
    i = (F[:, 0] < 350) & (F[:, 1] > 1900)
    u = (F[:, 0] < 400) & (F[:, 1] < 1000)
    for nm, m in (("i", i), ("u", u), ("all", np.ones(n, bool))):
        d = 1200 * np.log2(Fa[m, 0] / F[m, 0])
        print(f"{nm}: Fa1 - F1 median {np.nanmedian(d):+.0f} cents (q25 {np.nanpercentile(d,25):+.0f}, q75 {np.nanpercentile(d,75):+.0f}); f0 median {np.nanmedian(f0[m]):.0f}; F1/f0 median {np.nanmedian(F[m,0]/f0[m]):.2f}")
    R = np.nanmean([np.array(S[f"W_bi1_s{s}"], float) for s in (250, 251)], 0)
    H = np.array(S["H_bi1"], float)
    for nm, P in (("W bi1", R), ("H bi1", H), ("S", np.nanmean([np.array(S[f"S_spec_s{s}"], float) for s in (250, 251)], 0))):
        e = 1200 * np.log2(P[:, 0] / F[:, 0])
        ea = 1200 * np.log2(P[:, 0] / Fa[:, 0])
        r = F[:, 0] / f0
        out = []
        for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 99)):
            m = i & (r >= lo) & (r < hi) & np.isfinite(e)
            out.append(f"F1/f0 {lo}-{hi}: n {m.sum()}, vs F {np.median(e[m]):+.0f}, vs Fa {np.median(ea[m]):+.0f}")
        m = i & np.isfinite(e)
        print(f"{nm} /i/: vs F {np.median(e[m]):+.0f}, vs Fa {np.median(ea[m]):+.0f} | " + "; ".join(out))
        # regression to the mean: error against true F1 across all clips
        m = np.isfinite(e)
        b = np.polyfit(np.log2(F[m, 0]), np.log2(P[m, 0]), 1)
        print(f"   slope of log predicted F1 on log true F1 (all clips): {b[0]:.2f}")
