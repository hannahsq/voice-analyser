r"""D-195: CHIMERA's steady pulse as the cascade's source (`p_chimera_cascade`), crossed with where the formants come from.
train_v2's synth config, p_interactive 0: a cascade formants + LF (p_tube 0), b cascade formants + CHIMERA, c tube poles
+ LF (p_tube 1), d tube poles + CHIMERA. Seed 5195, 160 clips per arm; D-190's discriminators and scoring. See
decisions.md D-195.

    python d195_cascade_source.py render OUT    (CPU: four arms x 160 clips)
    python d195_cascade_source.py checks OUT    (CPU: check 1 peak / RMS, check 2 aspiration-to-voice per arm; exit 1 to stop)
    python d195_cascade_source.py features OUT  (GPU in short bursts, then CPU: teacher v3's h and measures)
    python d195_cascade_source.py score OUT     (CPU: discriminators, b - a (decision), d - c, c - a (flag), measures per f0 bin)

Needs voice-analyser-synth f462d8e or later (`p_chimera_cascade`); the source is drawn in its own generator, so a-b and c-d
share every other draw of the clip; a and c share the draws before the tube choice (f0, tract length, phrasing).
"""
from __future__ import annotations

import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
N_CLIPS = int(os.environ.get("D195_N", 160))
SEED = int(os.environ.get("D195_SEED", 5195))  # fresh (5195 registered; smoke tests set another through the environment)
SETS = ("a", "b", "c", "d")
PAIRS = (("b", "a"), ("d", "c"))  # check 2's paired arms
ASP_CLIPS = 20  # check 2: the first 20 clips with voiced frames in every arm
ASP_TOL_DB = 3.0  # check 2: a paired difference beyond this is looked at before scoring


def _cfg(arm: str):
    import d059_realness as d9
    return replace(d9.synth_config(), p_interactive=0.0, p_tube=1.0 if arm in "cd" else 0.0,
                   p_chimera_cascade=1.0 if arm in "bd" else 0.0)


def _d059():
    import d059_realness as d9
    d9.N_CLIPS, d9.SETS = N_CLIPS, SETS
    return d9


def _render_one(args):
    from voice_analyser_synth.synth import sampler
    arm, i, out = args
    c = sampler.generate(i, _cfg(arm), SEED)
    np.savez(out / "clips" / arm / f"{i:04d}.npz", audio=c.audio, voiced=c.labels["voiced"])
    m = c.meta.get("chimera_cascade", {})
    return arm, i, {"tract": c.meta["tract"], **{k: m[k] for k in ("tension", "breathiness") if k in m}}


def render(out: Path):
    for s in SETS:
        (out / "clips" / s).mkdir(parents=True, exist_ok=True)
    jobs = [(s, i, out) for s in SETS for i in range(N_CLIPS) if not (out / "clips" / s / f"{i:04d}.npz").exists()]
    pp = out / "params.json"
    params = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else {}
    with ProcessPoolExecutor(int(os.environ.get("D195_WORKERS", "10"))) as ex:
        for k, (arm, i, p) in enumerate(ex.map(_render_one, jobs, chunksize=4), 1):
            params[f"{arm}{i}"] = p
            if k % 80 == 0:
                print(f"rendered {k}/{len(jobs)}", flush=True)
    pp.write_text(json.dumps(params, indent=1, sort_keys=True), encoding="utf-8")


def asp_ratio(arm: str, i: int):
    """Aspiration minus voice, 1-5 kHz, over clip i's voiced frames (dB); None without any."""
    from scipy.signal import butter, sosfilt
    from voice_analyser_synth.synth import sampler
    sos = butter(4, [1000, 5000], "band", fs=16000, output="sos")
    c = sampler.generate(i, _cfg(arm), SEED, keep_components=True)
    m = np.repeat(c.labels["voiced"], 160)
    if not m.any() or "aspiration" not in c.components:
        return None
    v, a = np.asarray(c.components["voiced"], float), np.asarray(c.components["aspiration"], float)
    m = np.pad(m[: len(v)], (0, max(0, len(v) - len(m))))[: len(v)] > 0
    return float(10 * np.log10(np.sum(sosfilt(sos, a)[m] ** 2) / np.sum(sosfilt(sos, v)[m] ** 2)))


def checks(out: Path, before: Path = Path("cache/d059/clips/cascade")):
    lines, ok = ["D-195 checks (before any scoring)", ""], True
    heard = {tuple(x) for x in json.loads((out / "heard.json").read_text(encoding="utf-8"))} if (out / "heard.json").exists() else set()
    crest = lambda x: float(np.abs(x).max() / (np.sqrt(np.mean(x ** 2)) + 1e-20))  # noqa: E731
    ref = np.array([crest(np.load(p)["audio"].astype(float)) for p in sorted(before.glob("*.npz"))])
    lo, hi = ref.min(), ref.max()
    lines.append(f"1. peak / RMS within D-059's cascade clips' range [{lo:.2f}, {hi:.2f}] ({len(ref)} clips; outside: listened to):")
    flagged = []
    for s in SETS:
        cf = np.array([crest(np.load(out / "clips" / s / f"{i:04d}.npz")["audio"].astype(float)) for i in range(N_CLIPS)])
        bad = np.flatnonzero((cf < lo) | (cf > hi))
        flagged += [(s, int(b)) for b in bad]
        lines.append(f"   {s}: range [{cf.min():.2f}, {cf.max():.2f}], outside: {len(bad)}" + (f" (clips {bad.tolist()})" if len(bad) else ""))
    r = {s: [] for s in SETS}
    used, i = [], 0
    while len(used) < ASP_CLIPS and i < N_CLIPS:
        x = {s: asp_ratio(s, i) for s in SETS}
        if all(v is not None for v in x.values()):
            used.append(i)
            for s in SETS:
                r[s].append(x[s])
        i += 1
    med = {s: float(np.median(v)) for s, v in r.items()}
    lines.append(f"2. aspiration minus voice, 1-5 kHz, voiced frames, clips {used}: " + ", ".join(f"{s} {med[s]:+.1f}" for s in SETS) + " dB")
    for x, y in PAIRS:
        d = float(np.median(np.array(r[x]) - np.array(r[y])))
        lines.append(f"   paired median {x} - {y} {d:+.1f} dB (looked at before scoring if beyond +/- {ASP_TOL_DB:.0f})")
        ok &= abs(d) <= ASP_TOL_DB
    unheard = [f for f in flagged if f not in heard]
    ok &= not unheard
    lines += ["", ("ALL PASSED" if ok else "NOT PASSED: stop before scoring")
              + (f"; check 1's clips: {flagged}, not yet heard: {unheard}" if flagged else "")]
    text = "\n".join(lines)
    print(text)
    (out / "checks.txt").write_text(text + "\n", encoding="utf-8")
    (out / "flagged.json").write_text(json.dumps(flagged), encoding="utf-8")
    return ok


def features(out: Path):
    _d059().features(out)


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
    corpora = {"so_adult": {k: v[adult] for k, v in so.items()}, "zeroth": zer}
    sets = {f"{s}_{c}": load(out / f"{s}_{c}.npz") for s in SETS for c in ("clean", "channel")}
    refs = {"D-059 cascade (seed 5059)_channel": load(Path("cache/d059/cascade_channel.npz")),
            "D-189 b (KL, CHIMERA pulse + turbulence)_channel": load(Path("cache/d189/b_channel.npz")),
            "D-186 chimera (own recipe)_channel": load(Path("cache/d186/chimera_channel.npz"))}
    rng = np.random.default_rng(195)
    drop = []  # no interactive clips: nothing to drop
    pr = json.loads((out / "params.json").read_text(encoding="utf-8"))
    names = ["H1-H2", "H1-A1", "CPP", "HNR", "tilt", "HF", "jitter", "shimmer", "B1", "B2", "B3"]

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    clip_of = lambda d: np.array([int(re.search(r"(\d+)$", str(s)).group(1)) for s in d["speaker"]])  # noqa: E731
    lines = [f"D-195: cascade clips (sampler, seed {SEED}, train_v2's synth config, p_interactive 0): a cascade formants + LF, "
             "b cascade formants + CHIMERA, c tube poles + LF, d tube poles + CHIMERA; through D-045's discriminators refitted "
             "as D-186 (log-odds real, > 0 = real side)",
             "per arm: f0-weighted median over frames [95 % bootstrap over clips]; position: 0 = train_v2, 1 = real "
             "(out-of-fold medians); differences over clip indices with one resample shared by all arms (1000): b - a and "
             "d - c paired, c - a partly paired (the same f0, tract length and phrasing).", ""]
    holds, flag = {}, {}
    for kind in ("h", "a"):
        for cname, d in corpora.items():
            for sx in "fm":
                r = {k: v[d["sex"] == sx] for k, v in d.items()}
                ws = D.f0_weights(syn["f0"], r["f0"])
                model, auc = D.fit_one(D.design(syn, kind), ws, syn["speaker"], D.design(r, kind), r["speaker"])
                X = np.vstack([D.design(syn, kind), D.design(r, kind)])
                y = np.r_[np.zeros(len(syn["f0"])), np.ones(len(r["f0"]))]
                g = np.r_[syn["speaker"], r["speaker"]]
                w = np.r_[ws, np.ones(len(r["f0"]))]
                oof = np.zeros(len(y))
                for tr, te in GroupKFold(5).split(X, y, g):
                    mm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegressionCV(Cs=8, cv=3, max_iter=2000, scoring="roc_auc"))
                    mm.fit(X[tr], y[tr], logisticregressioncv__sample_weight=w[tr])
                    oof[te] = mm.decision_function(X[te])
                real_m, syn_m = wmed(oof[y == 1], np.ones(int(y.sum()))), wmed(oof[y == 0], ws)
                pos = lambda v: (v - syn_m) / (real_m - syn_m)  # noqa: E731
                lines.append(f"D_{kind} {cname} {sx} (CV AUC {auc:.3f}): real {real_m:+.2f}, train_v2 {syn_m:+.2f}")
                for cond in ("channel", "clean"):
                    vals = {}
                    for s in SETS:
                        sd = sets[f"{s}_{cond}"]
                        vals[s] = (model.decision_function(D.design(sd, kind)), D.f0_weights(sd["f0"], r["f0"]), clip_of(sd))
                    keep = [c for c in range(N_CLIPS) if c not in drop]  # amendment 1: paired drop
                    for s in SETS:
                        k_ = np.isin(vals[s][2], keep)
                        vals[s] = tuple(x[k_] for x in vals[s])
                    by = {s: {c: np.flatnonzero(v[2] == c) for c in keep} for s, v in vals.items()}
                    med = {s: wmed(v[0], v[1]) for s, v in vals.items()}
                    B = {s: [] for s in SETS}
                    for _ in range(1000):
                        pick = rng.choice(keep, len(keep))
                        for s, v in vals.items():
                            idx = np.concatenate([by[s][c] for c in pick])
                            B[s].append(wmed(v[0][idx], v[1][idx]))
                    B = {s: np.array(b) for s, b in B.items()}
                    for s in SETS:
                        lines.append(f"  {s + '_' + cond:12s} {med[s]:+7.2f} [{np.percentile(B[s], 2.5):+.2f}, {np.percentile(B[s], 97.5):+.2f}]  position {pos(med[s]):.2f}")
                    diffs = {"b - a (source, cascade formants)": (med["b"] - med["a"], B["b"] - B["a"]),
                             "d - c (source, tube poles)": (med["d"] - med["c"], B["d"] - B["c"]),
                             "c - a (formants, LF)": (med["c"] - med["a"], B["c"] - B["a"]),
                             "(d - c) - (b - a) (interaction)": (med["d"] - med["c"] - med["b"] + med["a"],
                                                                 B["d"] - B["c"] - B["b"] + B["a"])}
                    for name, (e, eb) in diffs.items():
                        lo, hi = np.percentile(eb, 2.5), np.percentile(eb, 97.5)
                        h = e >= 1.0 and lo > 0
                        tag = ("  holds" if name.startswith("b - a") else "  flag holds" if name.startswith("c - a") else "") if h else ""
                        lines.append(f"  {name:34s} {e:+6.2f} [{lo:+.2f}, {hi:+.2f}]{tag}")
                        if kind == "h" and cname == "so_adult" and cond == "channel":
                            if name.startswith("b - a"):
                                holds[sx] = h
                            elif name.startswith("c - a"):
                                flag[sx] = h
                    if cond == "channel":
                        for rn, rd in refs.items():
                            v = model.decision_function(D.design(rd, kind))
                            m = wmed(v, D.f0_weights(rd["f0"], r["f0"]))
                            lines.append(f"  reference {rn:44s} {m:+7.2f}  position {pos(m):.2f}")
                lines.append("")
    conf = holds["f"] and holds["m"]
    lines.append("Decision (speechocean762 adults, D_h channel; b - a >= +1 log-odds with its 95 % interval above 0, both sexes): "
                 + ("CONFIRMED" if conf else "NOT CONFIRMED") + f" (women: {'holds' if holds['f'] else 'does not hold'}; "
                 f"men: {'holds' if holds['m'] else 'does not hold'})")
    lines.append("Flag 'tube formants more real' (c - a, same rule; changes no default): "
                 + ("RAISED" if flag["f"] and flag["m"] else "not raised") + f" (women: {'holds' if flag['f'] else 'does not hold'}; "
                 f"men: {'holds' if flag['m'] else 'does not hold'})")
    lines += ["", "Measures (median over frames, unweighted): " + "  ".join(names)]
    allsets = {"real so_adult": corpora["so_adult"], "real zeroth": zer,
               **{k: v for k, v in sets.items() if k.endswith("channel")}, **refs}
    for sname, d in allsets.items():
        m = np.column_stack([d["meas"], d["B"]])
        lines.append(f"  {sname:44s} " + "  ".join(f"{np.nanmedian(m[:, j]):7.2f}" for j in range(m.shape[1])))
    bins = [(80, 130), (130, 180), (180, 250), (250, 350), (350, 2000)]
    lines += ["", "Measures per f0 bin (median [frames]; pooled ones above mix f0 with source): " + "  ".join(f"{a}-{b}" for a, b in bins)]
    for j, mname in ((0, "H1-H2"), (4, "tilt"), (5, "HF")):
        lines.append(f" {mname}")
        for sname, d in allsets.items():
            f0, mv = d["f0"], d["meas"][:, j]
            row = ""
            for a_, b_ in bins:
                kk = (f0 >= a_) & (f0 < b_) & np.isfinite(mv)
                row += f"{np.median(mv[kk]):+8.1f} [{kk.sum():5d}]" if kk.sum() >= 30 else f"{'-':>17s}"
            lines.append(f"  {sname:44s}{row}")
    tracts = {s: sorted({v["tract"] for k, v in pr.items() if k[0] == s}) for s in SETS}
    t = np.array([v["tension"] for k, v in pr.items() if k[0] in "bd"])
    bb = np.array([v["breathiness"] for k, v in pr.items() if k[0] in "bd"])
    lines.append(f"\nTracts per arm: {tracts}. Arms b and d CHIMERA draws: tension "
                 f"{t.min():.2f}-{t.max():.2f} (median {np.median(t):.2f}), breathiness {bb.min():.2f}-{bb.max():.2f} "
                 f"(median {np.median(bb):.2f})")
    text = "\n".join(lines)
    print(text)
    (out / "d195.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "checks":
        sys.exit(0 if checks(out) else 1)
    {"render": render, "features": features, "score": score}[cmd](out)
