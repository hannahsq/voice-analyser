r"""D-190: CHIMERA's area pulse as the interactive tube's source, against the tube as it is. Arm A is the interactive
tube (train_v2's synth config, p_tube 1, p_interactive 1: D-059's tube set); arm B the same clips with p_chimera_pulse 1.0
(the tube's aspiration kept). Seed 5190, 160 clips per arm; D-189's discriminators and scoring. See decisions.md D-190.

    python d190_tube_source.py render OUT      (CPU: two arms x 160 clips)
    python d190_tube_source.py checks OUT      (CPU: check 1 peak / RMS, check 2 aspiration-to-voice per arm; exit 1 to stop)
    python d190_tube_source.py features OUT    (GPU in short bursts, then CPU: teacher v3's h and measures)
    python d190_tube_source.py score OUT       (CPU: discriminators, B - A, the decision, measures per f0 bin)

Needs voice-analyser-synth 97e70a9 or later (D-193's default load and `interactive.residual_oscillation`); the pulse is drawn in its own generator, so both arms share
every other draw of the clip.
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
N_CLIPS = int(os.environ.get("D190_N", 160))
SEED = 5190  # fresh
SETS = ("a", "b")
ASP_CLIPS = 20  # check 2: the first 20 clips with voiced frames in both arms
ASP_TOL_DB = 3.0  # check 2: an arm difference beyond this stops the chain to be looked at (D-190: "looked at before scoring")


def _cfg(arm: str):
    import d059_realness as d9
    return replace(d9.synth_config(), p_tube=1.0, p_interactive=1.0, p_chimera_pulse=1.0 if arm == "b" else 0.0)


def _d059():
    import d059_realness as d9
    d9.N_CLIPS, d9.SETS = N_CLIPS, SETS
    return d9


def _render_one(args):
    from voice_analyser_synth.synth import interactive, sampler
    arm, i, out = args
    c = sampler.generate(i, _cfg(arm), SEED)
    # amendment 1 (D-193): the same clip uncoupled, for the residual-oscillation detector
    u = sampler.generate(i, replace(_cfg(arm), interactive_coupled=False), SEED)
    res = interactive.residual_oscillation(c.audio, u.audio)
    np.savez(out / "clips" / arm / f"{i:04d}.npz", audio=c.audio, voiced=c.labels["voiced"], residual=res)
    k = c.meta["tube"]
    return arm, i, {"pulse": k["pulse"], **k.get("chimera", {}), "residual": res}


def render(out: Path):
    for s in SETS:
        (out / "clips" / s).mkdir(parents=True, exist_ok=True)
    jobs = [(s, i, out) for s in SETS for i in range(N_CLIPS) if not (out / "clips" / s / f"{i:04d}.npz").exists()]
    pp = out / "pulses.json"
    params = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else {}
    with ProcessPoolExecutor(int(os.environ.get("D190_WORKERS", "10"))) as ex:
        for k, (arm, i, p) in enumerate(ex.map(_render_one, jobs, chunksize=2), 1):
            params[f"{arm}{i}"] = p
            if k % 40 == 0:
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


def dropped(out: Path) -> list[int]:
    """Amendment 1 (D-193): clips with residual oscillation above 1 % in either arm, dropped from both."""
    return sorted({i for s in SETS for i in range(N_CLIPS)
                   if float(np.load(out / "clips" / s / f"{i:04d}.npz")["residual"]) > 0.01})


def checks(out: Path, before: Path = Path("cache/d193/clips")):
    from voice_analyser_synth.synth import interactive
    lines, ok = ["D-190 checks (before any scoring)", ""], True
    heard = {tuple(x) for x in json.loads((out / "heard.json").read_text(encoding="utf-8"))} if (out / "heard.json").exists() else set()
    crest = lambda x: float(np.abs(x).max() / (np.sqrt(np.mean(x ** 2)) + 1e-20))  # noqa: E731
    drop = dropped(out)
    keep = [i for i in range(N_CLIPS) if i not in drop]
    lines.append(f"0. residual oscillation (amendment 1): clips above 1 % in either arm, dropped from both: {len(drop)} {drop}")
    # amendment 1: the range from D-193's R7 clips without residual oscillation
    ref = []
    for p in sorted(before.glob("*.npz")):
        z = np.load(p)
        if interactive.residual_oscillation(z["r7_audio"], z["unc_audio"]) <= 0.01:
            ref.append(crest(z["r7_audio"].astype(float)))
    ref = np.array(ref)
    lo, hi = ref.min(), ref.max()
    lines.append(f"1. peak / RMS within D-193's clean R7 clips' range [{lo:.2f}, {hi:.2f}] ({len(ref)} clips; outside: listened to):")
    flagged = []
    for s in SETS:
        cf = np.full(N_CLIPS, np.nan)
        for i in keep:
            cf[i] = crest(np.load(out / "clips" / s / f"{i:04d}.npz")["audio"].astype(float))
        bad = np.flatnonzero((cf < lo) | (cf > hi))
        flagged += [(s, int(b)) for b in bad]
        lines.append(f"   {s}: range [{np.nanmin(cf):.2f}, {np.nanmax(cf):.2f}], outside: {len(bad)}" + (f" (clips {bad.tolist()})" if len(bad) else ""))
    r = {s: [] for s in SETS}
    used, i = [], 0
    while len(used) < ASP_CLIPS and i < N_CLIPS:
        if i in drop:
            i += 1
            continue
        x = {s: asp_ratio(s, i) for s in SETS}
        if all(v is not None for v in x.values()):
            used.append(i)
            for s in SETS:
                r[s].append(x[s])
        i += 1
    med = {s: float(np.median(v)) for s, v in r.items()}
    d = float(np.median(np.array(r["b"]) - np.array(r["a"])))
    lines.append(f"2. aspiration minus voice, 1-5 kHz, voiced frames, clips {used}: a {med['a']:+.1f} dB, b {med['b']:+.1f} dB; "
                 f"paired median b - a {d:+.1f} dB (looked at before scoring if beyond +/- {ASP_TOL_DB:.0f})")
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
    refs = {"D-059 tube (seed 5059)_channel": load(Path("cache/d059/tube_channel.npz")),
            "D-189 a (KL, Rosenberg / LF)_channel": load(Path("cache/d189/a_channel.npz")),
            "D-189 b (KL, CHIMERA pulse)_channel": load(Path("cache/d189/b_channel.npz")),
            "D-186 chimera (own recipe)_channel": load(Path("cache/d186/chimera_channel.npz"))}
    rng = np.random.default_rng(190)
    drop = dropped(out)
    pr = json.loads((out / "pulses.json").read_text(encoding="utf-8"))
    low_breath = {i for i in range(N_CLIPS) if pr.get(f"b{i}", {}).get("breathiness", 1.0) < 0.1}
    names = ["H1-H2", "H1-A1", "CPP", "HNR", "tilt", "HF", "jitter", "shimmer", "B1", "B2", "B3"]

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    clip_of = lambda d: np.array([int(re.search(r"(\d+)$", str(s)).group(1)) for s in d["speaker"]])  # noqa: E731
    lines = ["D-190: interactive-tube clips (sampler, seed 5190, train_v2's synth config, p_tube 1, p_interactive 1) as they are (a) and with CHIMERA's pulse (b), "
             "through D-045's discriminators refitted as D-186 (log-odds real, > 0 = real side)",
             "per arm: f0-weighted median over frames [95 % bootstrap over clips]; position: 0 = train_v2, 1 = real "
             "(out-of-fold medians); b - a paired over clips (one resample shared by both arms, 1000).",
             f"amendment 1: rendered with the loop's load rolled off from 7 kHz (D-193's default); clips with residual oscillation "
             f"above 1 % in either arm, dropped from both: {len(drop)} {drop}", ""]
    holds = {}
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
                    e, eb = med["b"] - med["a"], B["b"] - B["a"]
                    lo, hi = np.percentile(eb, 2.5), np.percentile(eb, 97.5)
                    h = e >= 1.0 and lo > 0
                    lines.append(f"  b - a {e:+6.2f} [{lo:+.2f}, {hi:+.2f}]" + ("  holds" if h else ""))
                    if kind == "h" and cname == "so_adult" and cond == "channel":
                        holds[sx] = h
                    if cond == "channel" and low_breath:  # D-190: b's clips with breathiness below 0.1, reported
                        vb = vals["b"]
                        k = np.isin(vb[2], sorted(low_breath))
                        lines.append(f"  b, breathiness < 0.1 ({len(low_breath)} clips) {wmed(vb[0][k], vb[1][k]):+7.2f}; "
                                     f"the other b clips {wmed(vb[0][~k], vb[1][~k]):+7.2f}")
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
    pa = [v["pulse"] for k, v in pr.items() if k.startswith("a")]
    t = np.array([v["tension"] for k, v in pr.items() if k.startswith("b")])
    bb = np.array([v["breathiness"] for k, v in pr.items() if k.startswith("b")])
    lines.append(f"\nArm a pulses: {pa.count('lf')} LF, {pa.count('rosenberg')} Rosenberg. Arm b CHIMERA draws: tension "
                 f"{t.min():.2f}-{t.max():.2f} (median {np.median(t):.2f}), breathiness {bb.min():.2f}-{bb.max():.2f} "
                 f"(median {np.median(bb):.2f})")
    text = "\n".join(lines)
    print(text)
    (out / "d190.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "checks":
        sys.exit(0 if checks(out) else 1)
    {"render": render, "features": features, "score": score}[cmd](out)
