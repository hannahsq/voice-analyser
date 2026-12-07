"""D-208 post hoc: how many second solutions are distinct from the first (normalised q distance >= 0.25)."""
import numpy as np


def main():
    for a in ["a", "b", "c", "d"]:
        z = np.load(f"cache/d208/fit_{a}.npz")
        ok = z["ok"]
        r, r2, d = z["rms"][ok], z["rms2"][ok], z["dist2"][ok]
        near = np.isfinite(r2) & (r2 <= r + 10)
        far = near & (d >= 0.25)
        print(a, f"distinct (>=0.25) within 10 cents: {100 * far.mean():.1f} %, converged back (<0.05): {100 * (near & (d < 0.05)).mean():.1f} %",
              f"median dist of distinct {np.median(d[far]) if far.any() else float('nan'):.2f}")


if __name__ == "__main__":
    main()
