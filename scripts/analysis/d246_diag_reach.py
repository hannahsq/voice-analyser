"""D-246 diagnostic, exploratory, after the result: can tube.build_shape reach real close-vowel formants? Nelder-Mead over (q1, q2, L, lratio, las, and a
constriction's lc, rc, lsc, acr) from 40 random starts, minimising the cents error to Praat's median F1-F3 (men's and
women's /i/ and /u/ from formants.py). Reports the best error and its parameters, and whether q1/q2 sit outside
tube's ranges and whether the minimum area is below the prior's 0.1 cm^2."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d220_tract_emulator as E  # noqa: E402
from voice_analyser_synth.synth import tube  # noqa: E402

TARGETS = {"i m": (275, 2163, 2839, 17.5), "u m": (313, 733, 2270, 17.5), "i w": (322, 2544, 3240, 15.0), "u w": (352, 772, 2730, 15.0)}

def params(x, L):
    q1, q2, dl, lr, las, lc, rc, lsc, acr = x
    p = {"q1": q1, "q2": q2, "Ln": L + dl, "lratio": lr, "c1": 0, "c2": 0, "c3": 0, "c4": 0, "las": las, "lper": 0.0,
         "pg": 0.0, "pm": 0.0, "con": 1.0, "lc": lc, "rc": rc, "lsc": lsc, "acr": acr}
    return p

def err(x, tgt, L):
    try:
        sh = E._shape(params(x, L))
        f = E._poles4(sh, E._fmax())[:3]
    except Exception:
        return 1e4
    if not np.all(np.isfinite(f)) or x[8] <= 0.01 or not (3 <= x[6] <= 15) or x[2] < -3 or x[2] > 4:
        return 1e4
    return float(np.sqrt(np.mean((1200 * np.log2(f / np.array(tgt))) ** 2)))

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("tube.Q1_RANGE", tube.Q1_RANGE, "Q2_RANGE", tube.Q2_RANGE)
    for name, (f1, f2, f3, L) in TARGETS.items():
        best = None
        for _ in range(40):
            x0 = [rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(-1, 2), rng.uniform(0, 0.3), rng.uniform(-0.3, 0.3),
                  rng.uniform(13, 43), rng.uniform(3.5, 12.5), rng.uniform(-1, 1), rng.uniform(0.1, 0.8)]
            r = minimize(err, x0, args=((f1, f2, f3), L), method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-3, "fatol": 0.5})
            if best is None or r.fun < best.fun:
                best = r
        x = best.x
        sh = E._shape(params(x, L))
        f = E._poles4(sh, E._fmax())[:3]
        amin = float(np.min(sh.areas)) if hasattr(sh, "areas") else float("nan")
        print(f"{name}: target {f1}/{f2}/{f3}; best {f[0]:.0f}/{f[1]:.0f}/{f[2]:.0f} (RMS {best.fun:.0f} cents); "
              f"q1 {x[0]:+.2f} q2 {x[1]:+.2f} L {L + x[2]:.1f} acr {x[8]:.2f} lc {x[5]:.0f} rc {x[6]:.1f}; min area {amin:.2f}")
