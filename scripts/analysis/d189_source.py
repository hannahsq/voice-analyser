r"""D-189: CHIMERA's area pulse as KL's source, confirmed on fresh clips. Arm A is `kl_set` as it is (p_lf_pulse 0.3,
D-187's fix); arm B the same clips with `p_chimera_pulse` 1.0 (every clip). Seed 5189, 160 clips per arm, train_v2's
synth config, KL's tract; D-188's checks, discriminators and scoring. See decisions.md D-189.

    python d189_source.py reference OUT   (CPU: amendment 2's check-3 reference, D-188's k_chi in KL's tract)
    python d189_source.py render OUT      (CPU: two arms x 160 clips)
    python d189_source.py checks OUT      (CPU: D-188's checks on both arms; exit 1 if any fails)
    python d189_source.py features OUT    (GPU in short bursts, then CPU: teacher v3's h and measures)
    python d189_source.py score OUT       (CPU: discriminators, B - A, the decision)

Unlike D-188, nothing is wrapped: the CHIMERA pulse is `kl_set`'s own option (voice-analyser-synth 209705c or later),
drawn in its own generator, so both arms share every other draw of the clip.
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
N_CLIPS = int(os.environ.get("D189_N", 160))
SEED = 5189  # fresh (D-188 decided on D-186's seed 5059)
SETS = ("a", "b")
TURB_REF_DB, TURB_TOL_DB, TURB_CLIPS = -23.8, 3.0, 10  # D-188's check 3
FIRST_TURB_CLIP = 0  # no calibration here (D-188's gain is kl_set's): check 3 takes the first 10 B clips with voiced frames


def _cfg(arm: str):
    import d059_realness as d9
    from voice_analyser_synth.synth import kl_set
    cfg = replace(kl_set.KLSetConfig(), synth=replace(d9.synth_config(), p_tube=1.0))
    # arm a pins the pre-D-189 mix (CHIMERA's pulse became kl_set's default after this entry confirmed it)
    return replace(cfg, p_chimera_pulse=1.0 if arm == "b" else 0.0)


def _d059():
    import d059_realness as d9
    d9.N_CLIPS, d9.SETS = N_CLIPS, SETS
    return d9


def _render_one(args):
    from voice_analyser_synth.synth import kl_set
    arm, i, out = args
    c = kl_set.generate(i, _cfg(arm), SEED)
    np.savez(out / "clips" / arm / f"{i:04d}.npz", audio=c.audio, voiced=c.labels["voiced"])
    k = c.meta["kl"]
    return arm, i, {"pulse": k["pulse"], **k.get("chimera", {})}


def render(out: Path):
    for s in SETS:
        (out / "clips" / s).mkdir(parents=True, exist_ok=True)
    jobs = [(s, i, out) for s in SETS for i in range(N_CLIPS) if not (out / "clips" / s / f"{i:04d}.npz").exists()]
    pp = out / "pulses.json"
    params = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else {}
    with ProcessPoolExecutor(int(os.environ.get("D189_WORKERS", "10"))) as ex:
        for k, (arm, i, p) in enumerate(ex.map(_render_one, jobs, chunksize=2), 1):
            params[f"{arm}{i}"] = p
            if k % 40 == 0:
                print(f"rendered {k}/{len(jobs)}", flush=True)
    pp.write_text(json.dumps(params, indent=1, sort_keys=True), encoding="utf-8")


def turbulence_ratio(i: int):
    """Arm B's turbulence minus voice, 1-5 kHz, over clip i's voiced frames (dB; D-188's check 3); None without any."""
    from scipy.signal import butter, sosfilt
    from voice_analyser_synth.synth import kl_set
    sos = butter(4, [1000, 5000], "band", fs=16000, output="sos")
    cfg = _cfg("b")
    on = kl_set.generate(i, cfg, SEED, keep_components=True)
    m = np.repeat(on.labels["voiced"], 160)
    if not m.any():
        return None
    off = kl_set.generate(i, replace(cfg, chimera_noise_gain=0.0), SEED, keep_components=True)
    a, b = np.asarray(on.components["voiced"], float), np.asarray(off.components["voiced"], float)
    m = np.pad(m[: len(a)], (0, max(0, len(a) - len(m))))
    return float(10 * np.log10(np.sum(sosfilt(sos, a - b)[m > 0] ** 2) / np.sum(sosfilt(sos, b)[m > 0] ** 2)))


def reference(out: Path):
    """Amendment 2 (proposed): check 3's reference in KL's tract, D-188's k_chi arm (the arm whose gain this entry
    confirms) on the clips D-188's own check 3 used (from clip 11, the first 10 with voiced frames), at its calibrated
    gain. D-188 calibrated and checked in CHIMERA's tract (c_chi), where the same turbulence sits about 11 dB higher."""
    import d188_parts as p8
    from scipy.signal import butter, sosfilt
    p = out / "turb_ref.json"
    if p.exists():
        print(p.read_text(encoding="utf-8")); return
    sos = butter(4, [1000, 5000], "band", fs=16000, output="sos")
    o8 = Path("cache/d188")
    gain = p8.noise_gain(o8)
    ratios, used, i = [], [], 11
    while len(ratios) < TURB_CLIPS and i < p8.N_CLIPS:
        on, _ = p8.generate("k_chi", i, o8, noise=True, keep_components=True, gain=gain)
        m = np.repeat(on.labels["voiced"], 160)
        if m.any():
            off, _ = p8.generate("k_chi", i, o8, noise=False, keep_components=True)
            a, b = np.asarray(on.components["voiced"], float), np.asarray(off.components["voiced"], float)
            m = np.pad(m[: len(a)], (0, max(0, len(a) - len(m))))
            ratios.append(float(10 * np.log10(np.sum(sosfilt(sos, a - b)[m > 0] ** 2) / np.sum(sosfilt(sos, b)[m > 0] ** 2))))
            used.append(i)
        i += 1
    rec = {"arm": "D-188 k_chi", "clips": used, "ratios": ratios, "median": float(np.median(ratios)), "gain": gain}
    p.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))


def checks(out: Path, before: Path = Path("cache/d187")):
    from voice_analyser_synth.synth import kl_set
    lines, ok = ["D-189 checks (D-188's, before any scoring)", ""], True
    tr = out / "turb_ref.json"
    ref_db = json.loads(tr.read_text(encoding="utf-8"))["median"] if tr.exists() else TURB_REF_DB
    ref_name = "D-188's k_chi (KL's tract, amendment 2)" if tr.exists() else "CHIMERA's own"
    heard = {tuple(x) for x in json.loads((out / "heard.json").read_text(encoding="utf-8"))} if (out / "heard.json").exists() else set()
    crest = lambda x: float(np.abs(x).max() / (np.sqrt(np.mean(x ** 2)) + 1e-20))  # noqa: E731
    ref = np.array([crest(np.load(p)["audio"].astype(float)) for p in sorted((before / "clips" / "kl").glob("*.npz"))])
    lo, hi = ref.min(), ref.max()
    lines.append(f"1. peak / RMS within D-187's KL clips' range [{lo:.2f}, {hi:.2f}] (outside: reported and listened to):")
    flagged = []
    for s in SETS:
        cf = np.array([crest(np.load(out / "clips" / s / f"{i:04d}.npz")["audio"].astype(float)) for i in range(N_CLIPS)])
        bad = np.flatnonzero((cf < lo) | (cf > hi))
        flagged += [(s, int(b)) for b in bad]
        lines.append(f"   {s}: range [{cf.min():.2f}, {cf.max():.2f}], outside: {len(bad)}" + (f" (clips {bad.tolist()})" if len(bad) else ""))
    lines.append("2. closures at or below the velum port: nothing to check (KL's tract never closes there; D-189)")
    ratios, used, i = [], [], FIRST_TURB_CLIP
    while len(ratios) < TURB_CLIPS and i < N_CLIPS:
        r = turbulence_ratio(i)
        if r is not None:
            ratios.append(r); used.append(i)
        i += 1
    med = float(np.median(ratios))
    gain_db = 20 * np.log10(kl_set.KLSetConfig().chimera_noise_gain / 3.2e-6)
    lines.append(f"3. b turbulence minus voice, 1-5 kHz, voiced frames, clips {used} (gain {gain_db:+.1f} dB over CHIMERA's): "
                 f"median {med:+.1f} dB (range {min(ratios):+.1f} to {max(ratios):+.1f}); {ref_name} {ref_db:+.1f} "
                 f"+/- {TURB_TOL_DB:.0f}")
    ok &= abs(med - ref_db) <= TURB_TOL_DB
    unheard = [f for f in flagged if f not in heard]
    ok &= not unheard  # check 1's clips are listened to before scoring (heard.json), as registered in D-188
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
    refs = {"D-188 k_lf (D-186's clips, all LF)_channel": load(Path("cache/d188/k_lf_channel.npz")),
            "D-188 k_chi (D-186's clips)_channel": load(Path("cache/d188/k_chi_channel.npz")),
            "D-186 chimera (own recipe)_channel": load(Path("cache/d186/chimera_channel.npz"))}
    rng = np.random.default_rng(189)
    names = ["H1-H2", "H1-A1", "CPP", "HNR", "tilt", "HF", "jitter", "shimmer", "B1", "B2", "B3"]

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    clip_of = lambda d: np.array([int(re.search(r"(\d+)$", str(s)).group(1)) for s in d["speaker"]])  # noqa: E731
    lines = ["D-189: KL clips (kl_set, seed 5189, train_v2's synth config) as they are (a) and with CHIMERA's pulse (b), "
             "through D-045's discriminators refitted as D-186 (log-odds real, > 0 = real side)",
             "per arm: f0-weighted median over frames [95 % bootstrap over clips]; position: 0 = train_v2, 1 = real "
             "(out-of-fold medians); b - a paired over clips (one resample shared by both arms, 1000).", ""]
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
                    by = {s: {c: np.flatnonzero(v[2] == c) for c in range(N_CLIPS)} for s, v in vals.items()}
                    med = {s: wmed(v[0], v[1]) for s, v in vals.items()}
                    B = {s: [] for s in SETS}
                    for _ in range(1000):
                        pick = rng.integers(0, N_CLIPS, N_CLIPS)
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
    pr = json.loads((out / "pulses.json").read_text(encoding="utf-8"))
    pa = [v["pulse"] for k, v in pr.items() if k.startswith("a")]
    t = np.array([v["tension"] for k, v in pr.items() if k.startswith("b")])
    bb = np.array([v["breathiness"] for k, v in pr.items() if k.startswith("b")])
    lines.append(f"\nArm a pulses: {pa.count('lf')} LF, {pa.count('rosenberg')} Rosenberg. Arm b CHIMERA draws: tension "
                 f"{t.min():.2f}-{t.max():.2f} (median {np.median(t):.2f}), breathiness {bb.min():.2f}-{bb.max():.2f} "
                 f"(median {np.median(bb):.2f})")
    text = "\n".join(lines)
    print(text)
    (out / "d189.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "checks":
        sys.exit(0 if checks(out) else 1)
    {"reference": reference, "render": render, "features": features, "score": score}[cmd](out)
