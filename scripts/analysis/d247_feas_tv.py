"""D-247 feasibility (cited as seen): excess total variation (TV - 2 x range, zero for any single-peaked cycle) of the true eval cycles and
of W1L's / W1 S's estimates (vibrato), all peak-normalised; and TV itself."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def xtv(C):
    tv = np.abs(np.roll(C, -1, 1) - C).sum(1)
    return tv - 2 * (C.max(1) - C.min(1)), tv


def main():
    import d228_unnormalised_head as D8
    Te = dict(np.load(ROOT / "cache/d244/truth_eval.npz"))
    Tt = dict(np.load(ROOT / "cache/d244/truth_train.npz"))
    for name, C in (("truth eval", D8._shape(np.nan_to_num(Te["area"]))), ("truth train", D8._shape(np.nan_to_num(Tt["area"]))),
                    ("W1L bi1 s243", D8._shape(np.load(ROOT / "cache/d244/long_w1l/head_bi1_W1L_LS1_s243.npz")["est_vibrato"])),
                    ("W1 S bi1 s243", D8._shape(np.load(ROOT / "cache/d244/head_bi1_W1_S_s243.npz")["est_vibrato"]))):
        x, tv = xtv(C)
        print(f"{name}: excess TV median {np.median(x):.3f}, q90 {np.quantile(x, .9):.3f}, max {x.max():.3f}; TV median {np.median(tv):.3f}")


if __name__ == "__main__":
    main()
