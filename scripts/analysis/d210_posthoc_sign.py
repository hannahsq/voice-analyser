"""D-210 post hoc (after the result): is the ripple score monotonic in the assumed level (under-compensating members
inheriting the flow's notches at the impedance peaks), rather than minimal at the truth?"""
import numpy as np


def main():
    import sys
    sys.path.insert(0, "scripts/analysis")
    import d209_area_ambiguity as m
    z = dict(np.load("cache/d209/clips.npz"))
    s = dict(np.load("cache/d210/scores.npz"))
    li1 = int(np.argmin(np.abs(np.log(m.LEVELS))))
    rho, below, above = [], [], []
    for k in s["keep"]:
        S = s["score"][k]
        st = s["s_true"][k]
        for pi in range(S.shape[1]):
            col = S[:, pi]
            ok = np.isfinite(col)
            if ok.sum() >= 4:
                rho.append(np.corrcoef(np.log(m.LEVELS[ok]), col[ok])[0, 1])
        lo, hi = S[:li1], S[li1 + 1:]
        if np.isfinite(st):
            if np.isfinite(lo).any():
                below.append(np.nanmean(lo < st))
            if np.isfinite(hi).any():
                above.append(np.nanmean(hi > st))
    rho = np.array(rho)
    print(f"correlation of score with log level, per pressure column: median {np.median(rho):+.2f}; positive in {100 * np.mean(rho > 0):.0f} %")
    print(f"members below the true level scoring under the truth: median share {np.median(below):.2f}; "
          f"above it scoring over the truth: {np.median(above):.2f}")


if __name__ == "__main__":
    main()
