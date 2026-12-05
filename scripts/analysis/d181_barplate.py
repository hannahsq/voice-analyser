r"""D-181: Titze (2002)'s bar-plate body-cover glottis in KL (voice-analyser-synth `synth/barplate.py`, branch
d180-bodycover), with Titze & Story (2002)'s rules. See decisions.md D-181.

    python d181_barplate.py step1 OUT_DIR   (no tract: Titze & Story's Fig. 3, the implementation check)

Step 1 failed (decisions.md D-181), so Part A was never written or run.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

# Titze & Story (2002) Fig. 3, read from the figure: (f0 Hz, peak area cm^2)
FIG3 = [("3a", 0.2, 0.025, 0.5, 111, 0.17), ("3a", 0.2, 0.3, 0.5, 128, 0.15), ("3a", 0.2, 0.5, 0.5, 131, 0.10),
        ("3a", 0.2, 0.7, 0.5, 123, 0.08), ("3b", 0.2, 0.25, 0.425, 114, 0.25), ("3b", 0.2, 0.25, 0.465, 156, 0.29),
        ("3b", 0.2, 0.25, 0.5, 121, 0.19), ("3b", 0.2, 0.25, 0.525, 113, 0.09)]
F0_TOL, AREA_TOL, NEED = 0.15, 0.35, 6
FS_IN = 128000.0


def _fig_measures(area: np.ndarray, fs: float, last: float = 0.1):
    """f0 from mean-crossings and the median cycle peak over the last 100 ms (the figures show 100 ms)."""
    a = area[-int(last * fs):]
    z = np.flatnonzero((a[:-1] < a.mean()) & (a[1:] >= a.mean()))
    if len(z) < 3 or np.ptp(a) < 1e-4:
        return np.nan, float(a.max())
    return float(fs / np.median(np.diff(z))), float(np.median([a[i:j].max() for i, j in zip(z[:-1], z[1:])]))


def step1(out: Path):
    from voice_analyser_synth.synth import barplate as bp

    out.mkdir(parents=True, exist_ok=True)
    lines = ["D-181 Step 1: no tract, 0.8 kPa, 200 ms, against Titze & Story (2002) Fig. 3 (f0 within 15 %, peak area within 35 %)",
             f"{'fig':>3} {'a_TA':>5} {'a_LC':>5} | {'f0':>6} {'peak':>6} | paper | match"]
    res, n_ok = [], 0
    for fig, a_ct, a_ta, a_lc, f0_ref, pk_ref in FIG3:
        pl = bp.rules(a_ct, a_ta, a_lc)
        area = bp.decoupled(pl.params(), 0.8e4, int(0.2 * FS_IN), 1.0 / FS_IN)
        f0, pk = _fig_measures(area, FS_IN)
        ok = bool(f0 == f0 and abs(f0 - f0_ref) <= F0_TOL * f0_ref and abs(pk - pk_ref) <= AREA_TOL * pk_ref)
        n_ok += ok
        lines.append(f"{fig:>3} {a_ta:5.3f} {a_lc:5.3f} | {f0:6.1f} {pk:6.3f} | {f0_ref}, {pk_ref} | {'yes' if ok else 'no'}")
        res.append(dict(fig=fig, a_ct=a_ct, a_ta=a_ta, a_lc=a_lc, f0=f0, peak=pk, paper=[f0_ref, pk_ref], match=ok,
                        plate=asdict(pl)))
    passed = n_ok >= NEED
    lines.append(f"Step 1: {n_ok} of {len(FIG3)} match -> {'PASSED' if passed else 'FAILED'}")
    print("\n".join(lines))
    (out / "d181_step1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d181_step1.json").write_text(json.dumps(dict(rows=res, passed=passed), indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "step1":
        step1(Path(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
