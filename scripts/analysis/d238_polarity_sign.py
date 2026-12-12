"""Not a record: the sign of each cycle's largest LPC-residual peak, the same measure on synthetic and real clips."""
import sys

import numpy as np

sys.path.insert(0, "scripts/analysis")


def cycle_sign(x, fs, f0, order):
    from voice_analyser_bench.eval.closed_phase import _lpc_residual
    r = _lpc_residual(np.asarray(x, float), fs, order)
    T = int(fs / f0)
    n0, n1 = int(0.3 * len(r)), int(0.85 * len(r))
    s = [np.sign(r[a:a + T][np.argmax(np.abs(r[a:a + T]))]) for a in range(n0, n1 - T, T)]
    return np.mean(s)


if __name__ == "__main__":
    import d223_area_pulse_probe as P
    import d238_prereg as G
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:120]
    syn = np.array([cycle_sign(np.load(P.CACHE / "eval" / f"{i:05d}.npz")["audio"], 16000, float(me["f0"][i]), 18) for i in ids])
    print(f"synthetic ({len(syn)} clips): mean per-cycle sign {syn.mean():+.2f}; clips mostly negative {int((syn < 0).sum())}, positive {int((syn > 0).sum())}")
    fam = np.array(me["family"])[ids]
    for f in np.unique(fam):
        print(f"   family {f}: mean {syn[fam == f].mean():+.2f} ({int((fam == f).sum())} clips)")
    real = []
    for a, person, sex in G.recordings():
        x, fs = G.read_nsp(G.ROOT / a / "vowels" / f"{a}-a_n.nsp")
        egg, _ = G.read_nsp(G.ROOT / a / "vowels" / f"{a}-a_n-egg.egg")
        w = G.egg_window(egg, fs)
        if len(w["f0"]) < 20:
            continue
        real.append(cycle_sign(x, fs, float(np.median(w["f0"])), int(fs / 1000) + 2))
    real = np.array(real)
    print(f"real /a/ normal ({len(real)} speakers): mean per-cycle sign {real.mean():+.2f}; mostly negative {int((real < 0).sum())}, positive {int((real > 0).sum())}")
