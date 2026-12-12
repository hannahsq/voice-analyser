r"""Exploratory, after D-238's result: is the synthetic radiated pressure the same sign as the glottal flow derivative
(the physical convention, closure a negative peak)? Per clip: the glottal flow derivative's largest per-cycle peak
sign, and the sign of the pressure's cross-correlation with it at its strongest lag within 0-3 ms."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d223_area_pulse_probe as P  # noqa: E402


def one(i):
    from voice_analyser_synth.synth import interactive as isrc
    captured = {}
    orig = isrc.render

    def wrap(*a, **k):
        r = orig(*a, **k)
        captured.update(r)
        return r
    isrc.render = wrap
    try:
        d9 = P._d9(P.SETS["eval"][0])
        d = d9._draw(i)
        d9.make_clip(d)
    finally:
        isrc.render = orig
    fs = int(P.FS)
    n0, n1 = int(0.3 * fs), int(0.85 * fs)
    dug = np.diff(np.asarray(captured["flow"], float), prepend=0.0)[n0:n1]
    p = np.asarray(captured["pressure"], float)[n0:n1]
    T = int(round(fs / d["f0"]))
    pk = [np.sign(dug[a:a + T][np.argmax(np.abs(dug[a:a + T]))]) for a in range(0, len(dug) - T, T)]
    lags = range(0, int(0.003 * fs))
    xc = [np.dot(p[k:], dug[:len(dug) - k]) for k in lags]
    k = int(np.argmax(np.abs(xc)))
    return d["family"], float(np.mean(pk)), float(np.sign(xc[k])), 1000 * k / fs


if __name__ == "__main__":
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:45]
    rows = [one(int(i)) for i in ids]
    for f in sorted({r[0] for r in rows}):
        rr = [r for r in rows if r[0] == f]
        print(f"{f}: dUg largest peak sign per cycle mean {np.mean([r[1] for r in rr]):+.2f}; pressure vs dUg correlation "
              f"sign + in {sum(r[2] > 0 for r in rr)} of {len(rr)} (lag median {np.median([r[3] for r in rr]):.2f} ms)")
