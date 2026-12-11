"""D-233 feasibility (i), not a record: the trunks' f0 error against the true f0, by f0 band."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def main():
    import d225_hb_pulse_head as R
    for which in ("train", "eval"):
        F = np.load(ROOT / f"cache/d233/f0_{which}.npz")
        f0 = np.load(R.CACHE / f"prep_{which}.npz")["f0"]
        for tk in ("bi1", "bi2"):
            e = 1200 * np.log2(F[f"f0_{tk}"] / f0)
            ok = np.isfinite(e)
            a = np.abs(e[ok])
            hz = np.abs(F[f"f0_{tk}"] - f0)[ok]
            print(f"{which} {tk}: n {ok.sum()}; |error| median {np.median(a):.1f} cents (90 % {np.quantile(a, 0.9):.1f}, "
                  f"99 % {np.quantile(a, 0.99):.1f}); median signed {np.median(e[ok]):+.1f}; > 1 % (17 cents) "
                  f"{np.mean(a > 17.2):.3f}; |error| Hz median {np.median(hz):.2f}; frame spread median "
                  f"{np.nanmedian(F[f'spread_{tk}']):.1f} cents")
            for lo, hi in ((80, 140), (140, 265), (265, 600)):
                m = ok & (f0 >= lo) & (f0 < hi)
                print(f"    {lo}-{hi} Hz: |error| median {np.median(np.abs(e[m])):.1f} cents, "
                      f"{np.median(np.abs(F[f'f0_{tk}'] - f0)[m]):.2f} Hz")


if __name__ == "__main__":
    main()
