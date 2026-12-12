"""Exploratory (T2 feasibility, 2026-12-13, not registered; noted under D-239): can a tiny classifier on the phase sets tell a recording's polarity from audio alone?
Train on D-223's synthetic training clips at both signs (features as D-237/D-238: rps, pd, cc at the trunk's clip f0;
st is sign-invariant); test on D-223's evaluation clips at both signs, then on Saarbrücken's dev vowels (D-238's raw
features; the corpus is inverted by the first harmonic against the EGG, D-238's note)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
OUT = ROOT / "cache/d239_pol"


def _one(args):
    which, i, f0, lag = args
    import d223_area_pulse_probe as P
    import d237_channel_aug as A
    y = np.load(P.CACHE / which / f"{i:05d}.npz")["audio"].astype(float)
    out = []
    for s in (1, -1):
        r = A._sets(s * y, f0, lag)
        if any(x is None for x in r):
            return None
        out.append(np.r_[r[0], r[1], r[3]])
    return i, out


def feats(which, n):
    f = OUT / f"pol_{which}.npz"
    if f.exists():
        return dict(np.load(f))
    import d223_area_pulse_probe as P
    import d231_phase_feature_probe as D31
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    F0 = dict(np.load(ROOT / f"cache/d233/f0_{which}.npz"))
    me = P._meta(which)
    ids = np.flatnonzero(me["valid"] & np.isfinite(F0["f0_bi1"]))[:n]
    with ProcessPoolExecutor(16) as ex:
        R = [r for r in ex.map(_one, [(which, int(i), float(F0["f0_bi1"][i]), lag) for i in ids], chunksize=8) if r]
    ids = np.array([r[0] for r in R])
    Xp = np.array([r[1][0] for r in R])
    Xn = np.array([r[1][1] for r in R])
    np.savez(f, ids=ids, Xp=Xp, Xn=Xn)
    return {"ids": ids, "Xp": Xp, "Xn": Xn}


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    tr = feats("train", 6000)
    ev = feats("eval", 2000)
    nr, npd = 124, 122
    sl = {"pd": slice(nr, nr + npd), "rps": slice(0, nr), "rps+pd": slice(0, nr + npd), "rps+pd+cc": slice(None)}
    z = np.load(ROOT / "cache/d238/trunk.npz")
    Fr = np.load(ROOT / "cache/d238/feats.npz")
    keep = z["keep"]
    Xr = {tk: np.c_[Fr[f"rps_{tk}"], Fr[f"pd_{tk}"], Fr[f"cc_{tk}"]] for tk in ("bi1", "bi2")}
    print(f"train clips {len(tr['ids'])}, eval clips {len(ev['ids'])}; Saarbrücken rows kept {keep.sum()}")
    for name, s in sl.items():
        X = np.r_[tr["Xp"][:, s], tr["Xn"][:, s]]
        y = np.r_[np.ones(len(tr["Xp"])), np.zeros(len(tr["Xn"]))]
        mu, sd = X.mean(0), X.std(0) + 1e-9
        for mname, m in (("logreg", LogisticRegression(C=1.0, max_iter=3000)),
                         ("mlp", MLPClassifier((64,), alpha=1e-3, max_iter=400, random_state=0))):
            m.fit((X - mu) / sd, y)
            pe = m.predict((ev["Xp"][:, s] - mu) / sd)
            ne = m.predict((ev["Xn"][:, s] - mu) / sd)
            acc = (pe.mean() + (1 - ne).mean()) / 2
            line = f"{name:10s} {mname:6s} synthetic eval accuracy {acc:.3f};"
            for tk in ("bi1", "bi2"):
                Xs = Xr[tk][:, s]
                ok = keep & np.all(np.isfinite(Xs), 1)
                pr = m.predict_proba((Xs[ok] - mu) / sd)[:, 1]
                line += f" Saarb. {tk} raw: called normal {np.mean(pr > .5):.2f} (n {ok.sum()}), mean p {pr.mean():.2f};"
            print(line, flush=True)


if __name__ == "__main__":
    main()
