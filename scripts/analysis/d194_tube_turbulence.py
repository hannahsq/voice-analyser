r"""D-194: CHIMERA's glottal turbulence in the interactive tube, replacing its aspiration. Interactive-tube clips at
train_v2's synth config (p_tube 1, p_interactive 1, D-193's load): arm a CHIMERA's pulse with the tube's aspiration
(D-190's b), arm b the pulse with CHIMERA's turbulence at the calibrated gain, arm c the tube as it is (reported only).
Seed 5194, 160 clips per arm; D-190's discriminators and scoring. See decisions.md D-194.

    python d194_tube_turbulence.py calibrate OUT  (CPU: the gain, KL's scaled to CHIMERA's -23.8 dB; exit 1 if not verified)
    python d194_tube_turbulence.py render OUT     (CPU: three arms x 160 clips, each with its uncoupled render)
    python d194_tube_turbulence.py checks OUT     (CPU: residual drop, check 1 peak / RMS, check 3 turbulence per clip; exit 1 to stop)
    python d194_tube_turbulence.py features OUT   (GPU in short bursts, then CPU: teacher v3's h and measures)
    python d194_tube_turbulence.py score OUT      (CPU: discriminators, b - a, b - c, the decision, measures per f0 bin)

Needs voice-analyser-synth e5ad87a or later (`interactive_chimera_noise_gain`); the pulse and the noise seed are drawn in
their own generator, so the arms share every other draw of the clip (c has no CHIMERA draws).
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
N_CLIPS = int(os.environ.get("D194_N", 160))
SEED = int(os.environ.get("D194_SEED", 5194))  # fresh (5194 registered; smoke tests set another through the environment)
SETS = ("a", "b", "c")
KL_GAIN = 2.6687809050701922e-05  # kl_set's chimera_noise_gain (D-188 amendment 1, D-189)
TURB_REF_DB, TURB_TOL_DB = -23.8, 3.0  # CHIMERA's own ratio; verification within +/- 3 dB
TURB_CLIPS = int(os.environ.get("D194_TURB_CLIPS", 10))  # 10 clips to calibrate, the next 10 to verify (smoke tests set fewer)
LOUD_SHARE = 0.1  # check 3: more than this share of clips with turbulence above the voice -> listened to


def _gain(out: Path) -> float:
    return float(json.loads((out / "calib.json").read_text(encoding="utf-8"))["gain"])


def _cfg(arm: str, gain: float | None = None):
    import d059_realness as d9
    base = replace(d9.synth_config(), p_tube=1.0, p_interactive=1.0)
    if arm == "c":
        return base
    return replace(base, p_chimera_pulse=1.0, interactive_chimera_noise_gain=gain if arm == "b" else None)


def turbulence_ratio(i: int, gain: float):
    """D-188's measure: b's voiced component minus a's (the turbulence; the same clip, pulse and draws), against a's,
    1-5 kHz, over clip i's voiced frames (dB); None without any."""
    from scipy.signal import butter, sosfilt
    from voice_analyser_synth.synth import sampler
    sos = butter(4, [1000, 5000], "band", fs=16000, output="sos")
    off = sampler.generate(i, _cfg("a"), SEED, keep_components=True)
    m = np.repeat(off.labels["voiced"], 160)
    if not m.any():
        return None
    on = sampler.generate(i, _cfg("b", gain), SEED, keep_components=True)
    a, b = np.asarray(on.components["voiced"], float), np.asarray(off.components["voiced"], float)
    m = np.pad(m[: len(b)], (0, max(0, len(b) - len(m))))[: len(b)] > 0
    return float(10 * np.log10(np.sum(sosfilt(sos, a - b)[m] ** 2) / np.sum(sosfilt(sos, b)[m] ** 2)))


def calibrate(out: Path) -> bool:
    """KL's gain scaled once so the median ratio over the first 10 clips with voiced frames is -23.8 dB (linear in the
    gain), verified on the next 10 such clips within +/- 3 dB."""
    out.mkdir(parents=True, exist_ok=True)
    p = out / "calib.json"
    if p.exists():
        c = json.loads(p.read_text(encoding="utf-8"))
        return bool(c["verified"])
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
    from voice_analyser_synth.synth import interactive, sampler
    arm, i, out, gain = args
    cfg = _cfg(arm, gain)
    c = sampler.generate(i, cfg, SEED)
    # D-190 amendment 1 (D-193): the same clip uncoupled, for the residual-oscillation detector
    u = sampler.generate(i, replace(cfg, interactive_coupled=False), SEED)
    res = interactive.residual_oscillation(c.audio, u.audio)
    turb = turbulence_ratio(i, gain) if arm == "b" else None  # check 3
    np.savez(out / "clips" / arm / f"{i:04d}.npz", audio=c.audio, voiced=c.labels["voiced"], residual=res,
             turb=np.nan if turb is None else turb)
    k = c.meta["tube"]
    return arm, i, {"pulse": k["pulse"], **k.get("chimera", {}), "residual": res, "turb": turb}


def render(out: Path):
    for s in SETS:
        (out / "clips" / s).mkdir(parents=True, exist_ok=True)
    gain = _gain(out)
    jobs = [(s, i, out, gain) for s in SETS for i in range(N_CLIPS) if not (out / "clips" / s / f"{i:04d}.npz").exists()]
    pp = out / "pulses.json"
    params = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else {}
    with ProcessPoolExecutor(int(os.environ.get("D194_WORKERS", "10"))) as ex:
        for k, (arm, i, p) in enumerate(ex.map(_render_one, jobs, chunksize=2), 1):
            params[f"{arm}{i}"] = p
            if k % 40 == 0:
                print(f"rendered {k}/{len(jobs)}", flush=True)
    pp.write_text(json.dumps(params, indent=1, sort_keys=True), encoding="utf-8")


def dropped(out: Path) -> list[int]:
    """D-190 amendment 1 (D-193): clips with residual oscillation above 1 % in any arm, dropped from all."""
    return sorted({i for s in SETS for i in range(N_CLIPS)
                   if float(np.load(out / "clips" / s / f"{i:04d}.npz")["residual"]) > 0.01})


def turb(out: Path) -> np.ndarray:
    """Check 3: b's turbulence-to-voice ratio per clip (NaN without voiced frames)."""
    return np.array([float(np.load(out / "clips" / "b" / f"{i:04d}.npz")["turb"]) for i in range(N_CLIPS)])


def checks(out: Path, before: Path = Path("cache/d193/clips")):
    from voice_analyser_synth.synth import interactive
    lines, ok = ["D-194 checks (before any scoring)", ""], True
    heard = json.loads((out / "heard.json").read_text(encoding="utf-8")) if (out / "heard.json").exists() else {}
    heard_clips = {tuple(x) for x in heard.get("clips", [])}
    crest = lambda x: float(np.abs(x).max() / (np.sqrt(np.mean(x ** 2)) + 1e-20))  # noqa: E731
    drop = dropped(out)
    keep = [i for i in range(N_CLIPS) if i not in drop]
    lines.append(f"0. residual oscillation (D-190 amendment 1): clips above 1 % in any arm, dropped from all: {len(drop)} {drop}")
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
    c = json.loads((out / "calib.json").read_text(encoding="utf-8"))
    lines.append(f"2. calibration: median at KL's gain {c['median_at_kl']:+.1f} dB (clips {c['calib_clips']}); gain {c['gain_db_re_kl']:+.1f} dB "
                 f"re KL's ({c['gain']:.4g}); verification median {c['median_verify']:+.1f} dB (clips {c['verify_clips']}, range "
                 f"{min(c['ratios_verify']):+.1f} to {max(c['ratios_verify']):+.1f}): {'PASS' if c['verified'] else 'FAIL'}")
    ok &= bool(c["verified"])
    t = turb(out)
    kv = np.array([i for i in keep if np.isfinite(t[i])])
    loud = [int(i) for i in kv if t[i] > 0]
    share = len(loud) / max(len(kv), 1)
    lines.append(f"3. b's turbulence minus voice, 1-5 kHz, voiced frames, per kept clip ({len(kv)} with voiced frames): median "
                 f"{np.median(t[kv]):+.1f} dB, 10th-90th {np.percentile(t[kv], 10):+.1f} to {np.percentile(t[kv], 90):+.1f}, range "
                 f"{t[kv].min():+.1f} to {t[kv].max():+.1f}; above 0 dB: {len(loud)} ({share:.1%}) {loud}"
                 + (f"; more than {LOUD_SHARE:.0%}: a few listened to before scoring" if share > LOUD_SHARE else ""))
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
    refs = {"D-190 a (tube as is, seed 5190)_channel": load(Path("cache/d190/a_channel.npz")),
            "D-190 b (tube, CHIMERA pulse + aspiration)_channel": load(Path("cache/d190/b_channel.npz")),
            "D-189 a (KL, Rosenberg / LF)_channel": load(Path("cache/d189/a_channel.npz")),
            "D-189 b (KL, CHIMERA pulse)_channel": load(Path("cache/d189/b_channel.npz")),
            "D-186 chimera (own recipe)_channel": load(Path("cache/d186/chimera_channel.npz"))}
    rng = np.random.default_rng(194)
    drop = dropped(out)
    pr = json.loads((out / "pulses.json").read_text(encoding="utf-8"))
    tr = turb(out)
    loud = {i for i in range(N_CLIPS) if np.isfinite(tr[i]) and tr[i] > 0}  # check 3's clips, reported separately
    names = ["H1-H2", "H1-A1", "CPP", "HNR", "tilt", "HF", "jitter", "shimmer", "B1", "B2", "B3"]

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    clip_of = lambda d: np.array([int(re.search(r"(\d+)$", str(s)).group(1)) for s in d["speaker"]])  # noqa: E731
    cal = json.loads((out / "calib.json").read_text(encoding="utf-8"))
    lines = [f"D-194: interactive-tube clips (sampler, seed {SEED}, train_v2's synth config, p_tube 1, p_interactive 1, D-193's load): "
             "a CHIMERA's pulse with the tube's aspiration, b the pulse with CHIMERA's turbulence (aspiration off), c the tube as it is; "
             "through D-045's discriminators refitted as D-186 (log-odds real, > 0 = real side)",
             "per arm: f0-weighted median over frames [95 % bootstrap over clips]; position: 0 = train_v2, 1 = real "
             "(out-of-fold medians); b - a and b - c paired over clips (one resample shared by all arms, 1000).",
             f"turbulence gain {cal['gain']:.4g} ({cal['gain_db_re_kl']:+.1f} dB re KL's; calibration median {cal['median_verify']:+.1f} dB on verification); "
             f"clips with residual oscillation above 1 % in any arm, dropped from all: {len(drop)} {drop}", ""]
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
                    for x, y in (("b", "a"), ("b", "c")):
                        e, eb = med[x] - med[y], B[x] - B[y]
                        lo, hi = np.percentile(eb, 2.5), np.percentile(eb, 97.5)
                        h = e >= 1.0 and lo > 0
                        lines.append(f"  {x} - {y} {e:+6.2f} [{lo:+.2f}, {hi:+.2f}]" + ("  holds" if h and y == "a" else ""))
                        if kind == "h" and cname == "so_adult" and cond == "channel" and y == "a":
                            holds[sx] = h
                    kl = sorted(loud - set(drop))
                    if cond == "channel" and kl:  # check 3's clips (turbulence above the voice), reported
                        vb = vals["b"]
                        k = np.isin(vb[2], kl)
                        if k.any() and (~k).any():
                            lines.append(f"  b, turbulence above the voice ({len(kl)} clips) {wmed(vb[0][k], vb[1][k]):+7.2f}; "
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
    pa = [v["pulse"] for k, v in pr.items() if k.startswith("c")]
    t = np.array([v["tension"] for k, v in pr.items() if k.startswith("b")])
    bb = np.array([v["breathiness"] for k, v in pr.items() if k.startswith("b")])
    lines.append(f"\nArm c pulses:{pa.count('lf')} LF, {pa.count('rosenberg')} Rosenberg. Arms a and b CHIMERA draws: tension "
                 f"{t.min():.2f}-{t.max():.2f} (median {np.median(t):.2f}), breathiness {bb.min():.2f}-{bb.max():.2f} "
                 f"(median {np.median(bb):.2f})")
    text = "\n".join(lines)
    print(text)
    (out / "d194.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd in ("checks", "calibrate"):
        sys.exit(0 if {"checks": checks, "calibrate": calibrate}[cmd](out) else 1)
    {"render": render, "features": features, "score": score}[cmd](out)
