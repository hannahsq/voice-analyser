"""D-240, exploratory (after the result): as d240_explore_f1_moving, the stationary baseline also unaugmented (D-224's H, clip-mean h, the
same pass D-236's moving clips had), beside the augmented one (D-224's Haug)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d220_tract_emulator as E  # noqa: E402
import d222_cascade_derived as K  # noqa: E402
import d240_tract_rerender as D40  # noqa: E402
from d240_explore_f1_clipsets import _true223  # noqa: E402
from d240_explore_f1_moving import _poles, BANDS  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402


def main():
    ids = np.array([int(i) for i in D40._ids()])
    with ProcessPoolExecutor(16) as ex:
        tr = list(ex.map(_true223, ids.tolist(), chunksize=16))
    Ft = np.array([t[0] for t in tr])
    f0 = np.array([t[1] for t in tr])
    z24 = np.load(ROOT / "cache/d224/feat_eval.npz")
    for tk in ("bi1", "bi2"):
        hd = K._load_head(tk, "LF", "cpu")
        Hs = {"stat_aug": z24[f"Haug_{tk}"][ids], "stat_clean": z24[f"H_{tk}"][ids]}
        for c in ("vibrato", "drift", "fast"):
            Hs[c] = np.load(ROOT / f"cache/d236/trunk_{c}.npz")[f"h_{tk}"][ids]
        Er = {}
        for c, H in Hs.items():
            H = H.astype(np.float32)
            ok = np.all(np.isfinite(H), 1)
            Fp = np.full((len(ids), 3), np.nan)
            Fp[ok] = _poles(K._apply(*hd, H[ok], "cpu"))
            Er[c] = 1200 * np.log2(Fp / Ft)
        both = np.all([np.all(np.isfinite(e), 1) for e in Er.values()], 0)
        print(f"\n{tk}: {both.sum()} clips; |cents| F1 / F2 / F3, signed F1; F1 by f0 band; paired |F1| change against stat_clean")
        for c, e in Er.items():
            line = f"  {c:10s}: " + " / ".join(f"{np.median(np.abs(e[both, k])):.0f}" for k in range(3)) + f", {np.median(e[both, 0]):+.0f}; "
            line += " / ".join(f"{np.median(np.abs(e[both & (f0 >= lo) & (f0 < hi), 0])):.0f}" for lo, hi in BANDS)
            if c != "stat_clean":
                dd = np.abs(e[both, 0]) - np.abs(Er["stat_clean"][both, 0])
                b = [np.median(np.random.default_rng(k).choice(dd, len(dd))) for k in range(1000)]
                line += f"; change {np.median(dd):+.0f} [{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]"
            print(line, flush=True)


if __name__ == "__main__":
    main()
