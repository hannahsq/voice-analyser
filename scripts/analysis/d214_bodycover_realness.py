r"""D-214: how real do the body-cover clips look to D-045's discriminators, beside D-186's KL, interactive tube and
CHIMERA sets? Descriptive, deciding nothing. See decisions.md D-214.

    python d214_bodycover_realness.py features OUT   (CPU: teacher v3's h and measures on D-207's body-cover clips)
    python d214_bodycover_realness.py score OUT      (CPU: D-045's discriminators refitted, as D-186; the comparisons)
    python d214_bodycover_realness.py pfeatures OUT  (CPU: Parakeet's layers on the same clips; amendment 2)
    python d214_bodycover_realness.py score4 OUT     (CPU: D_h, D_p, D_h2, D_p2 (D-196), three real corpora; amendment 2)

Clips: D-207's kept body-cover clips (cache/d207/clips/bc{F,M}_*.npz; KL's tract driven by the body-cover glottis,
1 s static /A i u/ at two tract lengths per set), peak-normalised to 0.5. Frames come from 0.35-0.95 s only (after the
onset; D-207's f0 truth starts at 0.3 s). Each set scored clean and through teacher v3's channel augmentation, as
D-059. D-186's sets are its cached features (cache/d186), not re-rendered.

Amendment 1 (after the results): a recipe control, D-207's static cascade (K), uncoupled (U) and coupled (C)
tube clips, LF or CHIMERA source, clean or with variation (sets stK_lf_clean etc.; 0.6 s, frames 0.05-0.55 s,
bootstrapped over vowel draws).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLIPS = Path("cache/d207/clips")
D186 = Path("cache/d186")
SEED = 5214
PER_CLIP = 60
T_LO, T_HI, ONSET = 0.35, 0.95, 0.3
BC_SETS = ("bcF", "bcM")
D186_SETS = ("kl", "tube", "chimera")
ST_SETS = tuple(f"st{e}_{f}_{c}" for e in "KUC" for f in ("lf", "chi") for c in ("clean", "variation"))
ST_T = (0.05, 0.55)
N_BOOT = 1000
D045_CACHE_H = Path("cache/d045/synth.npz")


def _d059():
    sys.path.insert(0, str(HERE))
    import d059_realness as d

    return d


def _setting(path: Path) -> str:
    """bcF_07_1_A -> bcF_07: the source setting (its six clips share one glottis)."""
    return "_".join(path.stem.split("_")[:2])


def features(out: Path):
    import torch

    from vocal_analysis.features.vqt import HOP
    from vocal_analysis.synth.channel import ChannelConfig, augment

    out.mkdir(parents=True, exist_ok=True)
    D = _d059().d045()
    T = D.Trunk(torch.device(os.environ.get("VA_DEVICE", "cpu")))
    cfg3 = json.load(open(D.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    rng = np.random.default_rng(SEED)
    for s in BC_SETS:
        files = sorted(CLIPS.glob(f"{s}_*.npz"))
        for cond in ("clean", "channel"):
            path = out / f"{s}_{cond}.npz"
            if path.exists():
                continue
            rows = []
            for i, f in enumerate(files):
                z = np.load(f)
                x = z["audio"].astype(np.float64)
                x = 0.5 * x / (np.abs(x).max() + 1e-12)
                if cond == "channel":
                    mask = np.arange(len(x)) >= ONSET * 16000
                    x, _ = augment(x, np.random.default_rng([SEED, i]), channel, mask, codec_stream=False)
                r = T.file(x.astype(np.float32))
                t = np.arange(len(r["f0"])) * HOP / 16000
                keep = (t >= T_LO) & (t <= T_HI)
                r = {**r, "voiced_p": np.where(keep, r["voiced_p"], 0.0)}
                idx = D.select(r, rng, PER_CLIP)
                if len(idx):
                    rows.append(D.rows_from(r, idx, x, idx * HOP, {"speaker": _setting(f), "sex": "?", "age": -1,
                                                                    "clip": f.stem}))
            np.savez(path, **D.stack(rows))
            D.log(f"{s} {cond}: {len(files)} clips, {sum(len(r['f0']) for r in rows)} frames")
    for k, s in enumerate(ST_SETS):  # amendment 1: the recipe control, each set with its own generator
        files = sorted(CLIPS.glob(f"{s[2:]}_*.npz"))
        for cond in ("clean", "channel"):
            path = out / f"{s}_{cond}.npz"
            if path.exists():
                continue
            rng_s = np.random.default_rng([SEED, k, cond == "channel"])
            rows = []
            for i, f in enumerate(files):
                x = np.load(f)["audio"].astype(np.float64)
                x = 0.5 * x / (np.abs(x).max() + 1e-12)
                if cond == "channel":
                    x, _ = augment(x, np.random.default_rng([SEED, k, i]), channel, np.ones(len(x), bool),
                                   codec_stream=False)
                r = T.file(x.astype(np.float32))
                t = np.arange(len(r["f0"])) * HOP / 16000
                keep = (t >= ST_T[0]) & (t <= ST_T[1])
                r = {**r, "voiced_p": np.where(keep, r["voiced_p"], 0.0)}
                idx = D.select(r, rng_s, PER_CLIP)
                if len(idx):
                    rows.append(D.rows_from(r, idx, x, idx * HOP, {"speaker": f"{s}_v{f.stem.split('_')[-1]}",
                                                                    "sex": "?", "age": -1, "clip": f.stem}))
            np.savez(path, **D.stack(rows))
            D.log(f"{s} {cond}: {len(files)} clips, {sum(len(r['f0']) for r in rows)} frames")


def score(out: Path):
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
    sets = {f"{s}_{c}": load(D186 / f"{s}_{c}.npz") for s in D186_SETS for c in ("clean", "channel")}
    sets |= {f"{s}_{c}": load(out / f"{s}_{c}.npz") for s in BC_SETS + ST_SETS for c in ("clean", "channel")}
    rng = np.random.default_rng(214)
    names = ["H1-H2", "H1-A1", "CPP", "HNR", "tilt", "HF", "jitter", "shimmer", "B1", "B2", "B3"]

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    def boot(v, w, groups, n=N_BOOT):
        us = np.unique(groups)
        by = {u: np.flatnonzero(groups == u) for u in us}
        b = []
        for g in (rng.choice(us, len(us)) for _ in range(n)):
            ww = np.concatenate([w[by[u]] for u in g])
            b.append(wmed(np.concatenate([v[by[u]] for u in g]), ww) if ww.sum() > 0 else np.nan)
        return wmed(v, w), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5)), np.array(b)

    lines = ["D-214: realness (decision function of D-045's discriminators, refitted as D-186; log-odds real, > 0 = real "
             "side)", "per set: median over frames (synthetic sets weighted to the real sex's f0 distribution) [95 % "
             "bootstrap: clips for D-186's sets, source settings for the body-cover sets, vowel draws for the static (st) sets]; real and train_v2 rows "
             "out-of-fold (5-fold, grouped). Effective frames = (sum w)^2 / sum w^2.", ""]
    boots, js = {}, {}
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
                    rows.append((sname, model.decision_function(D.design(sd, kind)), D.f0_weights(sd["f0"], r["f0"]),
                                 sd["speaker"]))
                for sname, v, wv, gv in rows:
                    med, lo, hi, b = boot(v, wv, gv)
                    boots[kind, cname, sx, sname] = b
                    neff = wv.sum() ** 2 / max((wv ** 2).sum(), 1e-12)
                    js[f"D_{kind} {cname} {sx} {sname}"] = [med, lo, hi, len(v), neff]
                    lines.append(f"  {sname:32s} {med:+7.2f} [{lo:+.2f}, {hi:+.2f}]  ({len(v)} frames, eff {neff:.0f})")
                lines.append("")
    lines.append("Differences, D_h, channel sets (median [95 %] of independent bootstraps):")
    for bc, sx in (("bcF", "f"), ("bcM", "m"), ("bcF", "m"), ("bcM", "f")):
        for cname in corpora:
            for other in D186_SETS + (ST_SETS if bc[2:] == sx.upper() else ()):
                dd = boots["h", cname, sx, f"{bc}_channel"] - boots["h", cname, sx, f"{other}_channel"]
                q = np.nanpercentile(dd, [50, 2.5, 97.5])
                js[f"diff D_h {cname} {sx} {bc}-{other}"] = list(map(float, q))
                lines.append(f"  {'women' if sx == 'f' else 'men  '} {cname:8s} {bc}_channel - {other}_channel "
                             f"{q[0]:+6.2f} [{q[1]:+.2f}, {q[2]:+.2f}]")
    lines += ["", "Measures (median over frames, unweighted): " + "  ".join(names)]
    allsets = {"real zeroth": zer, "real so_adult": corpora["so_adult"], "train_v2 channel": syn, **sets}
    for sname, d in allsets.items():
        m = np.column_stack([d["meas"], d["B"]])
        lines.append(f"  {sname:20s} " + "  ".join(f"{np.nanmedian(m[:, j]):7.2f}" for j in range(m.shape[1])))
        js[f"measures {sname}"] = [float(np.nanmedian(m[:, j])) for j in range(m.shape[1])]
    lines += ["", "Frame f0 (median, 10th-90th percentile, Hz):"]
    for sname, d in allsets.items():
        lines.append(f"  {sname:20s} {np.median(d['f0']):6.0f} ({np.percentile(d['f0'], 10):.0f}-"
                     f"{np.percentile(d['f0'], 90):.0f})")
    text = "\n".join(lines)
    print(text)
    (out / "d214.txt").write_text(text + "\n", encoding="utf-8")
    (out / "d214.json").write_text(json.dumps(js, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- amendment 2: D-196's discriminators

def _jobs():
    """(set name, files, window, group of a clip, channel rng of clip i, channel mask of x) for every D-214 set."""
    bc = [(s, sorted(CLIPS.glob(f"{s}_*.npz")), (T_LO, T_HI), _setting, lambda k, i: np.random.default_rng([SEED, i]),
           lambda x: np.arange(len(x)) >= ONSET * 16000) for s in BC_SETS]
    st = [(s, sorted(CLIPS.glob(f"{s[2:]}_*.npz")), ST_T, (lambda f, s=s: f"{s}_v{f.stem.split('_')[-1]}"),
           (lambda k, i, kk=k: np.random.default_rng([SEED, kk, i])), lambda x: np.ones(len(x), bool))
          for k, s in enumerate(ST_SETS)]
    return bc + st


def pfeatures(out: Path):
    import d196_parakeet_realness as m

    from vocal_analysis.synth.channel import ChannelConfig, augment

    F = m.Feat()
    cfg3 = json.load(open(F.D.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    for j, (s, files, (lo, hi), group, crng, cmask) in enumerate(_jobs()):
        for cond in ("clean", "channel"):
            path = out / f"p_{s}_{cond}.npz"
            if path.exists():
                continue
            rng = np.random.default_rng([SEED, 2, j, cond == "channel"])
            rows = []
            for i, f in enumerate(files):
                x = np.load(f)["audio"].astype(np.float64)
                x = 0.5 * x / (np.abs(x).max() + 1e-12)
                if cond == "channel":
                    x, _ = augment(x, crng(None, i), channel, cmask(x), codec_stream=False)
                r, P = F.run(x)
                t = (np.arange(len(r["f0"])) + 0.5) * 0.01  # a 10 ms frame's centre
                inside = (t >= lo) & (t <= hi)
                r = {**r, "voiced_p": np.where(inside, r["voiced_p"], 0.0)}
                keep, f0 = m.p_frames(r, P, rng)
                if len(keep):
                    rows.append({"P": P[keep], "f0": f0, "speaker": np.full(len(keep), group(f)),
                                 "clip": np.full(len(keep), i)})
            np.savez(path, **{k: np.concatenate([q[k] for q in rows]) for k in rows[0]})
            m.log(f"{s} {cond}: {sum(len(q['f0']) for q in rows)} Parakeet frames from {len(rows)} clips")


def score4(out: Path):
    import torch

    import d196_factorial as fc
    import d196_parakeet_realness as m

    dev = torch.device(os.environ.get("VA_DEVICE", "cpu"))
    c196 = Path("cache/d196")
    st1 = json.loads(Path("reports/analysis/d196/stage1.json").read_text(encoding="utf-8"))["disc"]
    st2 = json.loads(Path("reports/analysis/d196/stage2.json").read_text(encoding="utf-8"))["disc"]
    names = [f"{s}_{c}" for s in D186_SETS + BC_SETS + ST_SETS for c in ("channel", "clean")]

    def load_set(kind, name):
        s, c = name.rsplit("_", 1)
        if kind == "p":
            return m._ld(c196 / "sets" / f"D-186_{s}_{c}.npz") if s in D186_SETS else m._ld(out / f"p_{name}.npz")
        d = m._ld((D186 if s in D186_SETS else out) / f"{name}.npz")
        d.pop("clip", None)  # clip stems; D-196's _clip_of reads the trailing digits of speaker instead
        return d

    rng = np.random.default_rng(2142)

    def boot(v, w, g, n=N_BOOT):
        us = np.unique(g)
        by = {u: np.flatnonzero(g == u) for u in us}
        b = []
        for pick in (rng.choice(us, len(us)) for _ in range(n)):
            ii = np.concatenate([by[u] for u in pick])
            b.append(m.wmed(v[ii], w[ii]) if w[ii].sum() > 0 else np.nan)
        return m.wmed(v, w), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))

    res = {}
    lines = ["D-214 amendment 2: realness under D_h, D_p (train_v2 negatives) and D_h2, D_p2 (D-196's factorial), refitted "
             "per real corpus and sex (inner CV only); f0-weighted median [95 % bootstrap over groups]; position: 0 = the "
             "discriminator's negatives, 1 = real (D-196's out-of-fold medians)", ""]
    negs = {"h": m._ld(D045_CACHE_H), "p": m._ld(c196 / "train_v2.npz")}
    for kind in os.environ.get("D214_KINDS", "h,p,h2,p2").split(","):
        base = kind[0]
        neg2 = fc._neg(c196 / "stage2", base, fc.CELLS + list(fc.ALWAYS)) if kind.endswith("2") else None
        for corpus in m.CORPORA:
            real_all = m._real(c196, base, corpus)
            for sx in "fm":
                real = {k: v[real_all["sex"] == sx] for k, v in real_all.items()}
                key = f"{kind}|{corpus}|{sx}"
                m.log(f"fitting D_{kind} {corpus} {sx}")
                if kind.endswith("2"):
                    fd = fc.Fact(base, neg2, real, outer=False, dev=dev)
                    ref = st2[key]
                    r_med, n_med = ref["real"], ref["train_v2_free_negatives"]
                else:
                    fd = m.Fitted(base, negs[base], real, outer=False, dev=dev)
                    ref = st1[key]
                    r_med, n_med = ref["real"], ref["train_v2"]
                lines.append(f"D_{kind} {corpus} {sx}: real {r_med:+.2f}, negatives {n_med:+.2f} (D-196)")
                for name in names:
                    d = load_set(kind[0], name)
                    v, w, _ = fd.score(d)
                    med, lo, hi = boot(v, w, d["speaker"].astype(str))
                    pos = (med - n_med) / (r_med - n_med)
                    neff = w.sum() ** 2 / max((w ** 2).sum(), 1e-12)
                    res[f"{key}|{name}"] = [med, lo, hi, pos, neff]
                    lines.append(f"   {name:24s} {med:+7.2f} [{lo:+7.2f}, {hi:+7.2f}]  position {pos:+.2f}  (eff {neff:.0f})")
                lines.append("")
                del fd
    text = "\n".join(lines)
    print(text)
    (out / "d214_amend2.txt").write_text(text + "\n", encoding="utf-8")
    (out / "d214_amend2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(HERE))
    {"features": features, "score": score, "pfeatures": pfeatures, "score4": score4}[sys.argv[1]](Path(sys.argv[2]))
