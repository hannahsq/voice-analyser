r"""D-186: how real do KL, the interactive tube and CHIMERA look to D-045's discriminators? D-059's pipeline (its
features and scoring helpers) with CHIMERA added and the synthesisers as they are today. See decisions.md D-186.

    python d186_realness.py render OUT          (CPU: kl, tube; chimera through $CHIMERA_DRIVER's `clip` mode)
    python d186_realness.py features OUT        (GPU in short bursts, then CPU: teacher v3's h and measures)
    python d186_realness.py score OUT           (CPU: D-045's discriminators refitted, applied; the flag per sex)

$CHIMERA_DRIVER: the local CHIMERA driver's executable (D-135; not in this repo).
"""
from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

N_CLIPS = int(os.environ.get("D186_N", 160))
SEED = 5059
CHIMERA_SEED0, CHIMERA_SECS = 5186000, 2.85
SETS = ("kl", "tube", "chimera")


def _d059():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d059_realness as d

    d.N_CLIPS, d.SETS = N_CLIPS, SETS
    return d


def _clip(args):
    name, i = args
    from vocal_analysis.synth import kl_set, sampler

    base = _d059().synth_config()
    if name == "kl":
        c = kl_set.generate(i, replace(kl_set.KLSetConfig(), synth=replace(base, p_tube=1.0)), SEED)
    else:
        c = sampler.generate(i, replace(base, p_tube=1.0, p_interactive=1.0), SEED)
    return name, i, c.audio, c.labels["voiced"]


def _chimera(args):
    out, i = args
    drv = os.environ["CHIMERA_DRIVER"]
    pre = out / "clips" / "chimera" / f"raw_{i:04d}"
    subprocess.run([drv, "clip", str(CHIMERA_SEED0 + i), str(CHIMERA_SECS), str(pre)], check=True, capture_output=True)
    audio = np.fromfile(f"{pre}.f32", dtype="<f4").astype(np.float32)
    rows = Path(f"{pre}.csv").read_text(encoding="utf-8").splitlines()
    head = rows[0].split(",")
    v = np.array([float(r.split(",")[head.index("voicing")]) for r in rows[1:]])
    voiced = v > 0.5
    audio = 0.5 * audio / (np.abs(audio).max() + 1e-12)
    np.savez(out / "clips" / "chimera" / f"{i:04d}.npz", audio=audio, voiced=voiced)
    Path(f"{pre}.f32").unlink()
    return i


def render(out: Path):
    for s in SETS:
        (out / "clips" / s).mkdir(parents=True, exist_ok=True)
    jobs = [(s, i) for s in ("kl", "tube") for i in range(N_CLIPS) if not (out / "clips" / s / f"{i:04d}.npz").exists()]
    with ProcessPoolExecutor(int(os.environ.get("D186_WORKERS", "10"))) as ex:
        for k, (s, i, audio, voiced) in enumerate(ex.map(_clip, jobs, chunksize=2), 1):
            np.savez(out / "clips" / s / f"{i:04d}.npz", audio=audio, voiced=voiced)
            if k % 40 == 0:
                print(f"rendered {k}/{len(jobs)}", flush=True)
    cj = [(out, i) for i in range(N_CLIPS) if not (out / "clips" / "chimera" / f"{i:04d}.npz").exists()]
    with ThreadPoolExecutor(int(os.environ.get("D186_WORKERS", "10"))) as ex:
        list(ex.map(_chimera, cj))
    print(f"chimera: {len(cj)} clips", flush=True)


def features(out: Path):
    _d059().features(out)


def score(out: Path):
    """D-059's score with D-186's sets and flag (copied, since D-059's flag names its own sets)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d9 = _d059()
    D = d9.d045()
    load = lambda p: {k: v for k, v in np.load(p, allow_pickle=True).items()}  # noqa: E731
    syn, zer, so = load(d9.D045_CACHE / "synth.npz"), load(d9.D045_CACHE / "zeroth.npz"), load(d9.D045_CACHE / "so.npz")
    adult = so["group"] == "adult"
    corpora = {"zeroth": zer, "so_adult": {k: v[adult] for k, v in so.items()}}
    sets = {f"{s}_{c}": load(out / f"{s}_{c}.npz") for s in SETS for c in ("clean", "channel")}
    rng = np.random.default_rng(186)
    names = ["H1-H2", "H1-A1", "CPP", "HNR", "tilt", "HF", "jitter", "shimmer", "B1", "B2", "B3"]

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    def boot(v, w, groups, n=1000):
        us = np.unique(groups)
        by = {u: np.flatnonzero(groups == u) for u in us}
        b = [wmed(np.concatenate([v[by[u]] for u in g]), np.concatenate([w[by[u]] for u in g]))
             for g in (rng.choice(us, len(us)) for _ in range(n))]
        return wmed(v, w), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), np.array(b)

    lines = ["D-186: realness (decision function of D-045's discriminators, refitted; log-odds real, > 0 = real side)",
             "per set: median over frames (synthetic sets weighted to the real sex's f0 distribution) [95 % bootstrap over "
             "clips]; train_v2 and real rows are out-of-fold (5-fold, grouped).", ""]
    boots = {}
    for kind in ("h", "a"):
        for cname, d in corpora.items():
            for sx in "fm":
                r = {k: v[d["sex"] == sx] for k, v in d.items()}
                ws = D.f0_weights(syn["f0"], r["f0"])
                model, auc = D.fit_one(D.design(syn, kind), ws, syn["speaker"], D.design(r, kind), r["speaker"])
                X = np.vstack([D.design(syn, kind), D.design(r, kind)])
                y = np.r_[np.zeros(len(syn["f0"])), np.ones(len(r["f0"]))]
                g = np.r_[syn["speaker"], r["speaker"]]
                oof = np.zeros(len(y))
                w = np.r_[ws, np.ones(len(r["f0"]))]
                for tr, te in GroupKFold(5).split(X, y, g):
                    mm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegressionCV(Cs=8, cv=3, max_iter=2000, scoring="roc_auc"))
                    mm.fit(X[tr], y[tr], logisticregressioncv__sample_weight=w[tr])
                    oof[te] = mm.decision_function(X[te])
                lines.append(f"D_{kind} {cname} {sx} (CV AUC {auc:.3f})")
                rows = [("real (out-of-fold)", oof[y == 1], np.ones(int(y.sum())), g[y == 1]),
                        ("train_v2 channel (out-of-fold)", oof[y == 0], ws, g[y == 0])]
                for sname, sd in sets.items():
                    rows.append((sname, model.decision_function(D.design(sd, kind)), D.f0_weights(sd["f0"], r["f0"]), sd["speaker"]))
                for sname, v, wv, gv in rows:
                    med, lo, hi, b = boot(v, wv, gv)
                    boots[kind, cname, sx, sname] = b
                    lines.append(f"  {sname:32s} {med:+7.2f} [{lo:+.2f}, {hi:+.2f}]  ({len(v)} frames)")
                lines.append("")
    for sx in "fm":
        flag = True
        for cname in corpora:
            cb = boots["h", cname, sx, "chimera_channel"]
            for other in ("kl_channel", "tube_channel"):
                dd = cb - boots["h", cname, sx, other]
                ok = np.median(dd) >= 1.0 and np.percentile(dd, 2.5) > 0
                lines.append(f"flag check, {'women' if sx == 'f' else 'men'}, D_h {cname}: chimera_channel - {other} "
                             f"{np.median(dd):+.2f} [{np.percentile(dd, 2.5):+.2f}, {np.percentile(dd, 97.5):+.2f}] -> {'yes' if ok else 'no'}")
                flag &= ok
        lines.append(f"Flag 'CHIMERA closer to real', {'women' if sx == 'f' else 'men'}: {'RAISED' if flag else 'not raised'}")
    lines += ["", "Measures (median over frames, unweighted): " + "  ".join(names)]
    allsets = {"real zeroth": zer, "real so_adult": corpora["so_adult"], "train_v2 channel": syn, **sets}
    for sname, d in allsets.items():
        m = np.column_stack([d["meas"], d["B"]])
        lines.append(f"  {sname:20s} " + "  ".join(f"{np.nanmedian(m[:, j]):7.2f}" for j in range(m.shape[1])))
    text = "\n".join(lines)
    print(text)
    (out / "d186.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"render": render, "features": features, "score": score}[sys.argv[1]](Path(sys.argv[2]))
