r"""Exploratory, after D-238's result: the sign of the synthetic clips' excitation at the true glottal closure, measured
as for Saarbrücken's at the EGG's closure (`d238_polarity_flip.py`): the LPC residual's largest peak within 1.5 ms
after each closure. Closures are the true area's steepest fall in each cycle. Also checks that the cached evaluation
audio is make_clip's radiated pressure with the same sign."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d223_area_pulse_probe as P  # noqa: E402


def one(i):
    from voice_analyser_bench.eval.closed_phase import _lpc_residual
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    area, y, _, _, _ = d9.make_clip(d)
    cached = np.load(P.CACHE / "eval" / f"{i:05d}.npz")["audio"].astype(float)
    same = float(np.corrcoef(cached[:len(y)], np.asarray(y, float)[:len(cached)])[0, 1])
    fs = int(P.FS)
    r = _lpc_residual(np.asarray(y, float), fs, 18)
    T = int(round(fs / d["f0"]))
    da = np.diff(np.asarray(area, float))
    w = int(0.0015 * fs)
    signs = []
    for a in range(int(0.3 * fs), int(0.85 * fs) - T, T):
        c = a + int(np.argmin(da[a:a + T]))
        seg = r[c:c + w + 1]
        signs.append(np.sign(seg[np.argmax(np.abs(seg))]))
    return d["family"], same, float(np.mean(signs))


if __name__ == "__main__":
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:60]
    rows = [one(int(i)) for i in ids]
    fam = np.array([r[0] for r in rows])
    same = np.array([r[1] for r in rows])
    s = np.array([r[2] for r in rows])
    print(f"cached audio against make_clip's pressure: correlation min {same.min():.4f}")
    print(f"synthetic ({len(s)} clips): mean sign at true closure {s.mean():+.2f}; mostly negative {int((s < 0).sum())}, positive {int((s > 0).sum())}")
    for f in np.unique(fam):
        m = fam == f
        print(f"   {f}: mean {s[m].mean():+.2f}; negative {int((s[m] < 0).sum())} of {int(m.sum())}")
