"""D-240, exploratory (after the result): D-222's L+F tract head on the same D-223 draws, stationary against D-236's moving-f0 renders.
D-236 cached one clip-mean h per clip, so the head is applied to clip-mean h here for every contour (stationary from
D-223's cached frames, averaged); paired by clip."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d220_tract_emulator as E  # noqa: E402
import d222_cascade_derived as K  # noqa: E402
import d223_area_pulse_probe as P  # noqa: E402
import d240_tract_rerender as D40  # noqa: E402
from d240_explore_f1_clipsets import _true223  # noqa: E402

BANDS = ((0, 180), (180, 350), (350, 1e4))


def _poles(M):
    rows = E._params(M)
    with ProcessPoolExecutor(16) as ex:
        return np.concatenate(list(ex.map(E._pole_rows, [rows[k:k + 64] for k in range(0, len(rows), 64)])))[:, :3]


def main():
    ids = np.array([int(i) for i in D40._ids()])
    with ProcessPoolExecutor(16) as ex:
        tr = list(ex.map(_true223, ids.tolist(), chunksize=16))
    Ft = np.array([t[0] for t in tr])
    f0 = np.array([t[1] for t in tr])
    for tk in ("bi1", "bi2"):
        net, mx, sx, my, sy = K._load_head(tk, "LF", "cpu")
        z = np.load(P.CACHE / f"feat_eval_{tk}.npz")
        h, off = z["h"].astype(np.float32), z["off"]
        Hs = {"stationary": np.stack([h[off[i]:off[i + 1]].mean(0) if off[i + 1] > off[i] else np.full(128, np.nan) for i in ids])}
        for c in ("vibrato", "drift", "fast"):
            Hs[c] = np.load(ROOT / f"cache/d236/trunk_{c}.npz")[f"h_{tk}"][ids].astype(np.float32)
        E1 = {}
        for c, H in Hs.items():
            ok = np.all(np.isfinite(H), 1)
            raw = np.full((len(ids), len(E.OUT_T)), np.nan)
            raw[ok] = K._apply(net, mx, sx, my, sy, H[ok], "cpu")
            raw[:, E.OUT_T.index("con")] = raw[:, E.OUT_T.index("con")]
            Fp = np.full((len(ids), 3), np.nan)
            Fp[ok] = _poles(raw[ok])
            E1[c] = 1200 * np.log2(Fp / Ft)
        print(f"\n{tk} (head on clip-mean h; |cents| F1 / F2 / F3, signed F1)")
        both = np.all([np.all(np.isfinite(e), 1) for e in E1.values()], 0)
        for c, e in E1.items():
            line = f"  {c:10s}: " + " / ".join(f"{np.median(np.abs(e[both, k])):.0f}" for k in range(3)) + f", {np.median(e[both, 0]):+.0f}; by f0 band F1 "
            line += " / ".join(f"{np.median(np.abs(e[both & (f0 >= lo) & (f0 < hi), 0])):.0f}" for lo, hi in BANDS)
            if c != "stationary":
                dd = np.abs(e[both, 0]) - np.abs(E1["stationary"][both, 0])
                b = [np.median(np.random.default_rng(k).choice(dd, len(dd))) for k in range(1000)]
                line += f"; paired |F1| change {np.median(dd):+.0f} [{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]"
            print(line, flush=True)


if __name__ == "__main__":
    main()
