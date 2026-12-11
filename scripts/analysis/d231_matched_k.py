"""D-231 follow-up (not a record): each phase set reduced to the same k principal components (standardised, fitted on
the training split) before being added to the input; ridge probes as D-231's."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

KS = (4, 8, 16, 32, 64)


def reduce(pr, Xt, Xe, k):
    mx, sx = np.nanmean(Xt[pr.tr], 0), np.nanstd(Xt[pr.tr], 0) + 1e-6
    Zt, Ze = (Xt - mx) / sx, (Xe - mx) / sx
    _, _, Vt = np.linalg.svd(Zt[pr.tr], full_matrices=False)
    return Zt @ Vt[:k].T, Ze @ Vt[:k].T


def main():
    import d231_phase_feature_probe as D
    pr = D.Probe()
    sets = {x: (pr.St[x], pr.Se[x]) for x in D.SETS}
    sets["flow"] = (pr.Rt["flow"], pr.Re["flow"])
    for inp in ("H_bi1", "H_bi2", "M"):
        It, Ie = pr.It[inp], pr.Ie[inp]
        b = pr.summary(pr.fit(It, Ie))
        print(f"{inp} alone: RMS {b['rms']:.4f}, OQ {b['r2_oq']:.3f}, close {b['r2_close']:.3f}")
        print(f"  {'set':5s} " + "  ".join(f"k={k:<2d} RMS / OQ / close   " for k in KS))
        for x, (Xt, Xe) in sets.items():
            cells = []
            for k in KS:
                kk = min(k, Xt.shape[1])
                Rt, Re = reduce(pr, Xt, Xe, kk)
                s = pr.summary(pr.fit(np.c_[It, Rt], np.c_[Ie, Re]))
                cells.append(f"{s['rms']:.4f} / {s['r2_oq']:.2f} / {s['r2_close']:.2f}")
            print(f"  {x:5s} " + "  ".join(f"{c:24s}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
