r"""D-197: CHIMERA's glottal turbulence without a loop as the aspiration of train_v2's non-interactive clips. train_v2's
synth config as it is (p_tube 0.6, p_interactive 0): arm a the old aspiration, arm b `p_turbulence_aspiration` 1 at the
calibrated gain. Seed 5197, 160 clips per arm; D-190's discriminators and scoring. See decisions.md D-197.

    python d197_turbulence_aspiration.py calibrate OUT  (CPU: the gain, KL's scaled to CHIMERA's -23.8 dB; exit 1 if not verified)
    python d197_turbulence_aspiration.py render OUT     (CPU: two arms x 160 clips, with their aspiration-to-voice ratios)
    python d197_turbulence_aspiration.py checks OUT     (CPU: check 1 peak / RMS, 2 calibration, 3 turbulence per clip; exit 1 to stop)
    python d197_turbulence_aspiration.py features OUT   (GPU in short bursts, then CPU: teacher v3's h and measures)
    python d197_turbulence_aspiration.py score OUT      (CPU: discriminators, b - a (decision), b - a per tract kind)

Needs voice-analyser-synth 9df568f or later (`p_turbulence_aspiration`); the noise's draws are in their own generator,
so both arms share every other draw of the clip.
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
N_CLIPS = int(os.environ.get("D197_N", 160))
SEED = int(os.environ.get("D197_SEED", 5197))  # fresh (5197 registered; smoke tests set another through the environment)
SETS = ("a", "b")
KL_GAIN = 2.6687809050701922e-05  # the starting point (kl_set's chimera_noise_gain; the option's default)
TURB_REF_DB, TURB_TOL_DB = -23.8, 3.0  # CHIMERA's own ratio; verification within +/- 3 dB
TURB_CLIPS = int(os.environ.get("D197_TURB_CLIPS", 10))  # 10 clips to calibrate, the next 10 to verify (smoke tests set fewer)
LOUD_SHARE = 0.1  # check 3: more than this share of clips with turbulence above the voice -> listened to


def _gain(out: Path) -> float:
    return float(json.loads((out / "calib.json").read_text(encoding="utf-8"))["gain"])


def _cfg(arm: str, gain: float | None = None):
    import d059_realness as d9
    base = replace(d9.synth_config(), p_interactive=0.0)
    return base if arm == "a" else replace(base, p_turbulence_aspiration=1.0, turbulence_aspiration_gain=gain)


def _ratio(c):
    """Aspiration minus voice, 1-5 kHz, over the clip's voiced frames (dB); None without any."""
    from scipy.signal import butter, sosfilt
    sos = butter(4, [1000, 5000], "band", fs=16000, output="sos")
    m = np.repeat(c.labels["voiced"], 160)
    if not m.any() or "aspiration" not in c.components:
        return None
    v, a = np.asarray(c.components["voiced"], float), np.asarray(c.components["aspiration"], float)
    m = np.pad(m[: len(v)], (0, max(0, len(v) - len(m))))[: len(v)] > 0
    return float(10 * np.log10(np.sum(sosfilt(sos, a)[m] ** 2) / np.sum(sosfilt(sos, v)[m] ** 2)))


def turbulence_ratio(i: int, gain: float):
    from voice_analyser_synth.synth import sampler
    return _ratio(sampler.generate(i, _cfg("b", gain), SEED, keep_components=True))


def calibrate(out: Path) -> bool:
    """KL's gain scaled once so the median ratio over the first 10 clips with voiced frames is -23.8 dB (linear in the
    gain), verified on the next 10 such clips within +/- 3 dB."""
    out.mkdir(parents=True, exist_ok=True)
    p = out / "calib.json"
    if p.exists():
        return bool(json.loads(p.read_text(encoding="utf-8"))["verified"])
    r0, used, i = [], [], 0
    while len(r0) < TURB_CLIPS and i < N_CLIPS:
        r = turbulence_ratio(i, KL_GAIN)
        if r is not None:
            r0.append(r); used.append(i)
        i += 1
    gain = KL_GAIN * 10 ** ((TURB_REF_DB - float(np.median(r0))) / 20)
    r1, ver = [], []
    while len(r1) < TURB_CLIPS and i < N_CLIPS:
        r = turbulence_ratio(i, gain)
        if r is not None:
            r1.append(r); ver.append(i)
        i += 1
    med = float(np.median(r1))
    ok = abs(med - TURB_REF_DB) <= TURB_TOL_DB
    c = {"gain": gain, "gain_db_re_kl": 20 * np.log10(gain / KL_GAIN), "calib_clips": used, "ratios_at_kl": r0,
         "median_at_kl": float(np.median(r0)), "verify_clips": ver, "ratios_verify": r1, "median_verify": med, "verified": ok}
    p.write_text(json.dumps(c, indent=1), encoding="utf-8")
    print(f"calibration: median at KL's gain {c['median_at_kl']:+.1f} dB on clips {used}; gain {c['gain_db_re_kl']:+.1f} dB re KL's "
          f"({gain:.4g}); verification on clips {ver}: median {med:+.1f} dB (range {min(r1):+.1f} to {max(r1):+.1f}), "
          f"{'within' if ok else 'OUTSIDE'} {TURB_REF_DB:+.1f} +/- {TURB_TOL_DB:.0f}")
    return ok


def _d059():
    import d059_realness as d9
    d9.N_CLIPS, d9.SETS = N_CLIPS, SETS
    return d9


def _render_one(args):
    from voice_analyser_synth.synth import sampler
    arm, i, out, gain = args
    c = sampler.generate(i, _cfg(arm, gain), SEED, keep_components=True)
    r = _ratio(c)
    np.savez(out / "clips" / arm / f"{i:04d}.npz", audio=c.audio, voiced=c.labels["voiced"], ratio=np.nan if r is None else r)
    return arm, i, {"tract": c.meta["tract"], "ratio": r, "hnr_db": c.meta["hnr_db"]}


def render(out: Path):
    gain = _gain(out)
    for s in SETS:
        (out / "clips" / s).mkdir(parents=True, exist_ok=True)
    jobs = [(s, i, out, gain) for s in SETS for i in range(N_CLIPS) if not (out / "clips" / s / f"{i:04d}.npz").exists()]
    pp = out / "params.json"
    params = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else {}
    with ProcessPoolExecutor(int(os.environ.get("D197_WORKERS", "10"))) as ex:
        for k, (arm, i, p) in enumerate(ex.map(_render_one, jobs, chunksize=4), 1):
            params[f"{arm}{i}"] = p
            if k % 80 == 0:
                print(f"rendered {k}/{len(jobs)}", flush=True)
    pp.write_text(json.dumps(params, indent=1, sort_keys=True), encoding="utf-8")


def _ratios(out: Path, arm: str) -> np.ndarray:
    return np.array([float(np.load(out / "clips" / arm / f"{i:04d}.npz")["ratio"]) for i in range(N_CLIPS)])


def checks(out: Path, before: Path = Path("cache/d195/clips")):
    lines, ok = ["D-197 checks (before any scoring)", ""], True
    heard = json.loads((out / "heard.json").read_text(encoding="utf-8")) if (out / "heard.json").exists() else {}
    heard_clips = {tuple(x) for x in heard.get("clips", [])}
    crest = lambda x: float(np.abs(x).max() / (np.sqrt(np.mean(x ** 2)) + 1e-20))  # noqa: E731
    ref = np.array([crest(np.load(p)["audio"].astype(float)) for s in ("a", "c") for p in sorted((before / s).glob("*.npz"))])
    lo, hi = ref.min(), ref.max()
    lines.append(f"1. peak / RMS within D-195's arms a and c range [{lo:.2f}, {hi:.2f}] ({len(ref)} clips; outside: listened to):")
    flagged = []
    for s in SETS:
        cf = np.array([crest(np.load(out / "clips" / s / f"{i:04d}.npz")["audio"].astype(float)) for i in range(N_CLIPS)])
        bad = np.flatnonzero((cf < lo) | (cf > hi))
        flagged += [(s, int(b)) for b in bad]
        lines.append(f"   {s}: range [{cf.min():.2f}, {cf.max():.2f}], outside: {len(bad)}" + (f" (clips {bad.tolist()})" if len(bad) else ""))
    c = json.loads((out / "calib.json").read_text(encoding="utf-8"))
    lines.append(f"2. calibration: median at KL's gain {c['median_at_kl']:+.1f} dB (clips {c['calib_clips']}); gain {c['gain_db_re_kl']:+.1f} dB "
                 f"re KL's ({c['gain']:.4g}); verification median {c['median_verify']:+.1f} dB (clips {c['verify_clips']}, range "
                 f"{min(c['ratios_verify']):+.1f} to {max(c['ratios_verify']):+.1f}): {'PASS' if c['verified'] else 'FAIL'}")
    ok &= bool(c["verified"])
    t, ta = _ratios(out, "b"), _ratios(out, "a")
    kv = np.flatnonzero(np.isfinite(t))
    loud = [int(i) for i in kv if t[i] > 0]
    share = len(loud) / max(len(kv), 1)
    lines.append(f"3. b's turbulence minus voice, 1-5 kHz, voiced frames, per clip ({len(kv)} with voiced frames): median "
                 f"{np.median(t[kv]):+.1f} dB, 10th-90th {np.percentile(t[kv], 10):+.1f} to {np.percentile(t[kv], 90):+.1f}, range "
                 f"{t[kv].min():+.1f} to {t[kv].max():+.1f}; above 0 dB: {len(loud)} ({share:.1%}) {loud}"
                 + (f"; more than {LOUD_SHARE:.0%}: a few listened to before scoring" if share > LOUD_SHARE else ""))
    ka = np.flatnonzero(np.isfinite(ta))
    lines.append(f"   (a's aspiration minus voice, the same measure: median {np.median(ta[ka]):+.1f} dB, 10th-90th "
                 f"{np.percentile(ta[ka], 10):+.1f} to {np.percentile(ta[ka], 90):+.1f})")
    if share > LOUD_SHARE and not heard.get("check3"):
        ok = False
    unheard = [f for f in flagged if f not in heard_clips]
    ok &= not unheard
    lines += ["", ("ALL PASSED" if ok else "NOT PASSED: stop before scoring")
              + (f"; check 1's clips: {flagged}, not yet heard: {unheard}" if flagged else "")
              + ("; check 3 not yet heard" if share > LOUD_SHARE and not heard.get("check3") else "")]
    text = "\n".join(lines)
    print(text)
    (out / "checks.txt").write_text(text + "\n", encoding="utf-8")
    (out / "flagged.json").write_text(json.dumps({"check1": flagged, "check3_loud": loud}), encoding="utf-8")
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
            "D-195 a (cascade formants, seed 5195)_channel": load(Path("cache/d195/a_channel.npz")),
            "D-195 c (tube poles, seed 5195)_channel": load(Path("cache/d195/c_channel.npz")),
            "D-194 b (tube, CHIMERA pulse + turbulence)_channel": load(Path("cache/d194/b_channel.npz")),
            "D-189 b (KL, CHIMERA pulse + turbulence)_channel": load(Path("cache/d189/b_channel.npz"))}
    rng = np.random.default_rng(197)
    pr = json.loads((out / "params.json").read_text(encoding="utf-8"))
    tract = {i: pr[f"a{i}"]["tract"] for i in range(N_CLIPS)}
    subsets = {"all": list(range(N_CLIPS)), **{f"{t} clips": [i for i in range(N_CLIPS) if tract[i] == t] for t in ("cascade", "tube")}}
    names = ["H1-H2", "H1-A1", "CPP", "HNR", "tilt", "HF", "jitter", "shimmer", "B1", "B2", "B3"]

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    clip_of = lambda d: np.array([int(re.search(r"(\d+)$", str(s)).group(1)) for s in d["speaker"]])  # noqa: E731
    cal = json.loads((out / "calib.json").read_text(encoding="utf-8"))
    lines = [f"D-197: train_v2's non-interactive clips (sampler, seed {SEED}, train_v2's synth config, p_interactive 0): a the old "
             f"aspiration, b CHIMERA's turbulence without a loop (gain {cal['gain']:.4g}, {cal['gain_db_re_kl']:+.1f} dB re KL's); through "
             "D-045's discriminators refitted as D-186 (log-odds real, > 0 = real side)",
             "per arm: f0-weighted median over frames [95 % bootstrap over clips]; position: 0 = train_v2, 1 = real "
             "(out-of-fold medians); b - a paired over clips (one resample shared by both arms, 1000), overall and per tract kind "
             f"({len(subsets['cascade clips'])} cascade-formant clips, {len(subsets['tube clips'])} tube-pole clips).",
             "D-196's discriminators (Parakeet trunk, factorial negatives) are added when they exist.", ""]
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
                    for sname, keep in subsets.items():
                        by = {s_: {c: np.flatnonzero(v[2] == c) for c in keep} for s_, v in vals.items()}
                        sub = {s_: np.concatenate([by[s_][c] for c in keep]) for s_ in SETS}
                        med = {s_: wmed(v[0][sub[s_]], v[1][sub[s_]]) for s_, v in vals.items()}
                        B = {s_: [] for s_ in SETS}
                        for _ in range(1000):
                            pick = rng.choice(keep, len(keep))
                            for s_, v in vals.items():
                                idx = np.concatenate([by[s_][c] for c in pick])
                                B[s_].append(wmed(v[0][idx], v[1][idx]))
                        B = {s_: np.array(b) for s_, b in B.items()}
                        tag_ = "" if sname == "all" else f" ({sname})"
                        for s_ in SETS:
                            lines.append(f"  {s_ + '_' + cond + tag_:28s} {med[s_]:+7.2f} [{np.percentile(B[s_], 2.5):+.2f}, {np.percentile(B[s_], 97.5):+.2f}]  position {pos(med[s_]):.2f}")
                        e, eb = med["b"] - med["a"], B["b"] - B["a"]
                        lo, hi = np.percentile(eb, 2.5), np.percentile(eb, 97.5)
                        h = e >= 1.0 and lo > 0
                        lines.append(f"  b - a{tag_:22s} {e:+6.2f} [{lo:+.2f}, {hi:+.2f}]" + ("  holds" if h and sname == "all" else ""))
                        if kind == "h" and cname == "so_adult" and cond == "channel" and sname == "all":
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
    lines.append("")
    for arm in SETS:
        r = np.array([v["ratio"] for k, v in pr.items() if k[0] == arm and v["ratio"] is not None])
        lines.append(f"Aspiration minus voice, 1-5 kHz, voiced frames, arm {arm}: median {np.median(r):+.1f} dB, "
                     f"10th-90th {np.percentile(r, 10):+.1f} to {np.percentile(r, 90):+.1f}, range {r.min():+.1f} to {r.max():+.1f}")
    h = np.array([v["hnr_db"] for k, v in pr.items() if k[0] == "a" and v["hnr_db"] is not None])
    lines.append(f"Arm a's HNR draws: {h.min():.1f}-{h.max():.1f} dB (unused in b)")
    text = "\n".join(lines)
    print(text)
    (out / "d197.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd in ("checks", "calibrate"):
        sys.exit(0 if {"checks": checks, "calibrate": calibrate}[cmd](out) else 1)
    {"render": render, "features": features, "score": score}[cmd](out)
