"""D-223 dated note (2026-12-11): how much of the labels' variance is the min-first rotation's jitter? On D-223's
training labels (cache/d223): the share of points within 0.02 of the minimum, and the labels' total variance (summed
over the 128 points) when re-anchored at the steepest fall, at the peak, and at the best circular shift against the mean.

    python scripts/analysis/d223_alignment_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    import d223_area_pulse_probe as P
    mt = P._meta("train")
    X = mt["label"][mt["valid"]].astype(float)
    n = X.shape[1]
    flat = (X <= X.min(1, keepdims=True) + 0.02).sum(1)
    print(f"points within 0.02 of the minimum (of {n}): median {np.median(flat):.0f}, 90th {np.percentile(flat, 90):.0f}")
    close = np.argmin(np.diff(np.c_[X, X[:, :1]], axis=1), 1)
    Xc = np.stack([np.roll(x, n // 2 - c) for x, c in zip(X, close)])
    Xp = np.stack([np.roll(x, n // 2 - c) for x, c in zip(X, np.argmax(X, 1))])
    m = Xc.mean(0)
    Xb = np.stack([max((np.roll(x, s) for s in range(n)), key=lambda y: y @ m) for x in X])
    for name, A in (("min-first (D-223)", X), ("steepest fall", Xc), ("peak", Xp), ("best shift", Xb)):
        print(f"{name:18s} total variance {A.var(0).sum():.2f}")


if __name__ == "__main__":
    main()
