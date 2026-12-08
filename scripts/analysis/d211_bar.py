# D-211's bar: v3.1's (5b's) F1 error on D-203's coupled and uncoupled clips, per seed, and the seed difference. Moved from the scratchpad 2026-12-08.
import numpy as np
from pathlib import Path
if __name__ == "__main__":
    L = {}
    for p in sorted(Path("cache/d203/labels").glob("*.npz")):
        z = np.load(p); L[int(p.stem)] = (z["Fa"][:4], z["F"][:4], float(z["residual"]))
    rng = np.random.default_rng(0)
    out = {}
    for s in (1, 2):
        for a in "CU":
            z = np.load(f"cache/d203/feat_s{s}_{a}.npz")
            ids, F, n = z["ids"], z["F"], z["n"]
            e = []
            for i, f, k in zip(ids, F, n):
                if int(i) not in L or k == 0: e.append(np.nan); continue
                fa, fc, r = L[int(i)]
                ref = fa if a == "C" else fc
                e.append(abs(1200 * np.log2(f[0] / ref[0])) if r <= 0.01 else np.nan)
            out[(s, a)] = np.array(e)
    for a in "CU":
        for s in (1, 2):
            print(a, s, "median F1 |cents|", round(np.nanmedian(out[(s, a)]), 1), "n", np.isfinite(out[(s, a)]).sum())
        d = out[(2, a)] - out[(1, a)]; ok = np.isfinite(d)
        # paired difference of medians, bootstrap over clips (speaker draw = id // 2)
        ids = np.arange(len(d))[ok] // 2; u = np.unique(ids)
        bs = []
        for _ in range(500):
            pick = rng.choice(u, len(u)); m = np.isin(ids, pick)
            bs.append(np.nanmedian(out[(2, a)][ok][m]) - np.nanmedian(out[(1, a)][ok][m]))
        print(a, "s2 - s1", round(np.nanmedian(out[(2, a)]) - np.nanmedian(out[(1, a)]), 1), np.percentile(bs, [2.5, 97.5]).round(1))
