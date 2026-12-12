"""D-240, exploratory (after the result): the tract head's (D-222's L+F refit) closed-pole error on D-221's clips (D-203's coupled eval clips)
and on D-223's clips, by f0 band, with a harmonic-locking test (is the predicted F1 nearer a harmonic than the true F1?)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d218_tract_head as d218  # noqa: E402
import d220_tract_emulator as E  # noqa: E402
import d223_area_pulse_probe as P  # noqa: E402
import d240_tract_rerender as D40  # noqa: E402

BANDS = ((0, 180), (180, 350), (350, 1e4))


def _true223(i):
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(int(i))
    from voice_analyser_synth.synth import tube
    sh = tube.build_shape(d["q1"], d["q2"], d["L"], area_scale=(d["L"] / tube.STORY_LENGTH_CM) ** 2)
    return E._poles4(sh, E._fmax())[:3], d["f0"], d["family"]


def _hd(F, f0):
    r = F / f0
    return np.abs(r - np.round(r))


def summarise(name, Fp, Ft, f0, fam=None):
    m = np.all(np.isfinite(Fp), 1) & np.all(np.isfinite(Ft), 1) & np.isfinite(f0)
    Fp, Ft, f0 = Fp[m], Ft[m], f0[m]
    e = 1200 * np.log2(Fp / Ft)
    print(f"\n{name}: {m.sum()} clips; f0 percentiles 5/50/95 {np.percentile(f0, [5, 50, 95]).round(0)}; "
          f"share by band " + " / ".join(f"{np.mean((f0 >= lo) & (f0 < hi)):.2f}" for lo, hi in BANDS))
    print("  all: |cents| F1-F3 " + " / ".join(f"{np.median(np.abs(e[:, k])):.0f}" for k in range(3))
          + "; signed F1 median " + f"{np.median(e[:, 0]):+.0f}")
    for lo, hi in BANDS:
        b = (f0 >= lo) & (f0 < hi)
        if b.sum() < 20:
            continue
        hp, ht = _hd(Fp[b, 0], f0[b]), _hd(Ft[b, 0], f0[b])
        print(f"  f0 {lo}-{int(min(hi, 9999))} ({b.sum()}): |cents| " + " / ".join(f"{np.median(np.abs(e[b, k])):.0f}" for k in range(3))
              + f"; F1 signed {np.median(e[b, 0]):+.0f}; F1 harmonic distance pred {np.median(hp):.3f} true {np.median(ht):.3f}"
              f" (uniform 0.25); pred within 0.1 of a harmonic {np.mean(hp < 0.1):.2f} (true {np.mean(ht < 0.1):.2f}, chance 0.20)")
    if fam is not None:
        fam = fam[m]
        print("  by family |cents| F1: " + ", ".join(f"{f} {np.median(np.abs(e[fam == f, 0])):.0f}" for f in sorted(set(fam))))


def main():
    lab = d218._labels(d218.D203, d218.N_EVAL)
    keep = np.flatnonzero(np.all(np.isfinite(lab["F"][:, :4]), 1) & (lab["residual"] <= 0.01))
    Ft221 = lab["F"][keep, :3].astype(float)
    f0_221 = np.asarray(lab["f0"], float)[keep]
    ids = [int(i) for i in D40._ids()]
    with ProcessPoolExecutor(16) as ex:
        tr = list(ex.map(_true223, ids, chunksize=16))
    Ft223 = np.array([t[0] for t in tr])
    f0_223 = np.array([t[1] for t in tr])
    fam = np.array([t[2] for t in tr])
    pars = D40._params()
    for tk in ("bi1", "bi2"):
        M = np.load(ROOT / f"cache/d222/evalC_{tk}_LF.npy")[keep]
        with ProcessPoolExecutor(16) as ex:
            Fp221 = np.concatenate(list(ex.map(E._pole_rows, [E._params(M[k:k + 64]) for k in range(0, len(M), 64)])))[:, :3]
            rows = [pars[(tk, "LF")][i] for i in ids]
            ok = [r is not None for r in rows]
            Fp = np.full((len(ids), 3), np.nan)
            got = np.concatenate(list(ex.map(E._pole_rows, [[r for r in rows if r is not None][k:k + 64]
                                                               for k in range(0, sum(ok), 64)])))[:, :3]
            Fp[np.array(ok)] = got
        summarise(f"{tk} D-221's clips (D-203 coupled eval)", Fp221, Ft221, f0_221)
        summarise(f"{tk} D-223's clips", Fp, Ft223, f0_223, fam)


if __name__ == "__main__":
    main()
