r"""D-187's record: D-186's realness pipeline for the KL set only, with `interactive.lf_area_pulse`'s area solve
converged (voice-analyser-synth 314f226), beside D-186's KL features (the same seed and clips before the fix,
`cache/d186`). Descriptive: no flag, no decision rule. See decisions.md D-187.

    python d187_realness.py render OUT          (CPU: kl_set clips, D-186's seed and recipe)
    python d187_realness.py features OUT        (GPU in short bursts, then CPU: teacher v3's h and measures)
    python d187_realness.py score OUT BEFORE    (CPU: D-045's discriminators refitted; BEFORE: D-186's cache)
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _d6():
    import d186_realness as d6

    d6.SETS = ("kl",)
    return d6


def render(out: Path):
    d6 = _d6()
    (out / "clips" / "kl").mkdir(parents=True, exist_ok=True)
    jobs = [("kl", i) for i in range(d6.N_CLIPS) if not (out / "clips" / "kl" / f"{i:04d}.npz").exists()]
    with ProcessPoolExecutor(int(os.environ.get("D187_WORKERS", "10"))) as ex:
        for k, (s, i, audio, voiced) in enumerate(ex.map(d6._clip, jobs, chunksize=2), 1):
            np.savez(out / "clips" / "kl" / f"{i:04d}.npz", audio=audio, voiced=voiced)
            if k % 40 == 0:
                print(f"rendered {k}/{len(jobs)}", flush=True)


def features(out: Path):
    _d6()._d059().features(out)


def score(out: Path, before: Path):
    """D-186's scoring for two sets, KL after (out) and before (D-186's cache) the fix, with paired differences
    (the same clips, bootstrapped together over clips)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d9 = _d6()._d059()
    D = d9.d045()
    load = lambda p: {k: v for k, v in np.load(p, allow_pickle=True).items()}  # noqa: E731
    syn, zer, so = load(d9.D045_CACHE / "synth.npz"), load(d9.D045_CACHE / "zeroth.npz"), load(d9.D045_CACHE / "so.npz")
    adult = so["group"] == "adult"
    corpora = {"zeroth": zer, "so_adult": {k: v[adult] for k, v in so.items()}}
    sets = {}
    for c in ("clean", "channel"):
        sets[f"kl_{c} (before, D-186)"] = load(before / f"kl_{c}.npz")
        sets[f"kl_{c} (fixed)"] = load(out / f"kl_{c}.npz")
    rng = np.random.default_rng(187)
    names = ["H1-H2", "H1-A1", "CPP", "HNR", "tilt", "HF", "jitter", "shimmer", "B1", "B2", "B3"]

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    lines = ["D-187 record: realness of D-186's KL set before and after the LF area fix (decision function of D-045's "
             "discriminators, refitted; log-odds real, > 0 = real side)",
             "per set: median over frames (weighted to the real sex's f0 distribution) [95 % bootstrap over clips]; "
             "fixed - before: paired over the same clips (one resample of clips for both).", ""]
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
                lines.append(f"  {'real (out-of-fold)':34s} {wmed(oof[y == 1], np.ones(int(y.sum()))):+7.2f}")
                vals = {}
                for sname, sd in sets.items():
                    vals[sname] = (model.decision_function(D.design(sd, kind)), D.f0_weights(sd["f0"], r["f0"]), sd["speaker"])
                clips = np.unique(np.concatenate([v[2] for v in vals.values()]))
                for cond in ("clean", "channel"):
                    pair = [vals[f"kl_{cond} (before, D-186)"], vals[f"kl_{cond} (fixed)"]]
                    by = [{u: np.flatnonzero(p[2] == u) for u in clips} for p in pair]
                    meds, boots = [], [[], []]
                    for j, p in enumerate(pair):
                        meds.append(wmed(p[0], p[1]))
                    for _ in range(1000):
                        s = rng.choice(clips, len(clips))
                        for j, p in enumerate(pair):
                            idx = np.concatenate([by[j][u] for u in s])
                            boots[j].append(wmed(p[0][idx], p[1][idx]) if len(idx) else np.nan)
                    b0, b1 = np.array(boots[0]), np.array(boots[1])
                    dd = b1 - b0
                    for j, lab in enumerate(("before, D-186", "fixed")):
                        b = b0 if j == 0 else b1
                        lines.append(f"  {f'kl_{cond} ({lab})':34s} {meds[j]:+7.2f} [{np.nanpercentile(b, 2.5):+.2f}, {np.nanpercentile(b, 97.5):+.2f}]")
                    lines.append(f"  {f'kl_{cond}: fixed - before':34s} {meds[1] - meds[0]:+7.2f} [{np.nanpercentile(dd, 2.5):+.2f}, {np.nanpercentile(dd, 97.5):+.2f}]")
                lines.append("")
    lines += ["Measures (median over frames, unweighted): " + "  ".join(names)]
    for sname, d in {"real zeroth": zer, "real so_adult": corpora["so_adult"], **sets}.items():
        m = np.column_stack([d["meas"], d["B"]])
        lines.append(f"  {sname:26s} " + "  ".join(f"{np.nanmedian(m[:, j]):7.2f}" for j in range(m.shape[1])))
    text = "\n".join(lines)
    print(text)
    (out / "d187.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "score":
        score(out, Path(sys.argv[3]))
    else:
        {"render": render, "features": features}[cmd](out)
