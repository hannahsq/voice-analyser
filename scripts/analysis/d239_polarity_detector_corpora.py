"""Exploratory (T2 feasibility, 2026-12-13, not registered; noted under D-239): the PD-only polarity classifier (logistic, trained on synthetic clips at both signs)
on ARCTIC's and PTDB-TUG's dev steady stretches (D-238's stretches; not inverted by the EGG check) and on Saarbrücken."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
NPER = 4


def pd_stretch(y, f0, n0, n1, K, FS=16000.0, FMAX=5000.0):
    k = int(min(K, np.floor(FMAX / f0)))
    per = FS / f0
    L = int(round(NPER * per))
    if n1 - n0 < L + per:
        return None
    starts = (n0 + np.arange(int((n1 - n0 - L) / per) + 1) * per).astype(int)
    kk = np.arange(1, k + 1)
    z = np.zeros(K - 1, complex)
    for s in starts:
        t = np.arange(s, s + L) / FS
        ph = np.angle(np.exp(-2j * np.pi * np.outer(kk * f0, t)) @ y[s:s + L])
        z[:k - 1] += np.exp(1j * (ph[1:] - ph[:-1] - ph[0]))
    z /= len(starts)
    return np.r_[z.real, z.imag]


def _file(args):
    import soundfile as sf
    from scipy.signal import resample_poly
    from voice_analyser_bench.eval.closed_phase import egg_instants
    import d238_polarity_corpora as C
    import d225_hb_pulse_head as R
    kind, f, lar = args
    if kind == "arctic":
        d, fs = sf.read(f, dtype="float64")
        x, egg = d[:, 0], d[:, 1]
    else:
        x, fs = sf.read(f, dtype="float64")
        egg, fs2 = sf.read(lar, dtype="float64")
        x = x.mean(1) if x.ndim > 1 else x
        egg = egg.mean(1) if egg.ndim > 1 else egg
        if fs != fs2:
            return []
    e = egg_instants(egg, fs)
    y = resample_poly(x, 16000, int(fs))
    out = []
    for a, b, f0 in C.stretches(e, fs):
        v = pd_stretch(y, f0, int(a * 16000 / fs), int(b * 16000 / fs), R.KH)
        if v is not None:
            out.append(v)
    return out


def main():
    import json
    from sklearn.linear_model import LogisticRegression
    import voice_analyser_bench.eval as ev
    import d239_polarity_detector as D
    tr = D.feats("train", 6000)
    s = slice(124, 246)
    X = np.r_[tr["Xp"][:, s], tr["Xn"][:, s]]
    y = np.r_[np.ones(len(tr["Xp"])), np.zeros(len(tr["Xn"]))]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(C=1.0, max_iter=3000).fit((X - mu) / sd, y)
    np.savez(ROOT / "cache/d239_pol/pd_logreg.npz", mu=mu, sd=sd, coef=m.coef_[0], b=m.intercept_)
    jobs = {}
    for v in ("bdl", "jmk", "slt"):
        jobs[f"arctic {v}"] = [("arctic", f, None) for f in sorted((ROOT / "data/cmu_arctic" / f"cmu_us_{v}_arctic" / "orig").glob("arctic_a*.wav"))[:25]]
    tiers = json.loads((Path(ev.__file__).parent / "tiers.json").read_text(encoding="utf-8"))["speakers"]
    for sexdir in ("FEMALE", "MALE"):
        for spk in sorted((ROOT / "data/ptdb_tug" / sexdir / "MIC").iterdir()):
            if tiers.get(f"ptdb_tug:{spk.name}") != "dev":
                continue
            jobs[f"ptdb {spk.name}"] = [("ptdb", f, ROOT / "data/ptdb_tug" / sexdir / "LAR" / spk.name / f.name.replace("mic_", "lar_", 1))
                                        for f in sorted(spk.glob("mic_*.wav"))[:25]]
    allp = []
    with ProcessPoolExecutor(16) as ex:
        for name, js in jobs.items():
            V = [v for r in ex.map(_file, js) for v in r]
            if not V:
                print(f"{name}: no stretches")
                continue
            p = m.predict_proba((np.array(V) - mu) / sd)[:, 1]
            allp.append(p)
            print(f"{name}: stretches {len(p)}, called normal {np.mean(p > .5):.2f}, mean p {p.mean():.2f}, pooled call {'normal' if p.mean() > .5 else 'INVERTED'}", flush=True)
    p = np.concatenate(allp)
    print(f"ARCTIC + PTDB-TUG stretches: {len(p)}, called normal {np.mean(p > .5):.2f}")


if __name__ == "__main__":
    main()
