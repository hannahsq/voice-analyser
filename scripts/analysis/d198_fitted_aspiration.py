r"""D-198: the cascade's aspiration fitted to the turbulence in KL and the tube. See decisions.md D-198.

    python d198_fitted_aspiration.py part1 OUT          (CPU: references, KL and the tube, 160 clips each, turbulence on and off)
    python d198_fitted_aspiration.py part1-report OUT   (CPU: the three measures per engine and f0 band; exit 1 if the engines disagree)

Part 1 references (seed 6198, train_v2's synth config, labels off): KL as kl_set's defaults (CHIMERA's pulse and
turbulence); the tube as D-194's arm b (CHIMERA's pulse, turbulence at D-194's calibrated gain, D-193's load). Each clip
is rendered with the turbulence on and off on the same draws; the noise is the difference. The glottal flow and the
pulse's phase are captured by wrapping `kl.render` / `interactive.render` and `chimera_source.area_track`.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
N_CLIPS = int(os.environ.get("D198_N", 160))
REF_SEED = int(os.environ.get("D198_REF_SEED", 6198))  # part 1's references (registered: 6198)
ENGINES = ("kl", "tube")
FS = 16000
TUBE_GAIN = 1.0367e-05  # replaced by cache/d194/calib.json's exact value when present
CENTRES = 1000.0 * 2.0 ** (np.arange(-10, 9) / 3.0)  # third-octave centres, 99 Hz to 6.35 kHz
REF_BANDS = (CENTRES >= 990) & (CENTRES <= 1600)  # 1-2 kHz: the shape's reference level
F0_BANDS = ((0, 130), (130, 180), (180, 250), (250, 350), (350, 5000))
N_PHASE = 32
AGREE_SHAPE_DB, AGREE_TIMING_R, AGREE_LEVEL_DB = 3.0, 0.9, 3.0


def _tube_gain() -> float:
    p = Path("cache/d194/calib.json")
    return float(json.loads(p.read_text(encoding="utf-8"))["gain"]) if p.exists() else TUBE_GAIN


def _cfg_tube(on: bool):
    import d059_realness as d9
    return replace(d9.synth_config(), p_tube=1.0, p_interactive=1.0, p_chimera_pulse=1.0,
                   interactive_chimera_noise_gain=_tube_gain() if on else None)


def _cfg_kl():
    import d059_realness as d9
    from voice_analyser_synth.synth import kl_set
    return kl_set.KLSetConfig(synth=replace(d9.synth_config(), p_tube=1.0))


def _render(engine: str, i: int, on: bool, coupled: bool = True) -> dict:
    """One clip with the turbulence on or off: audio components, glottal flow (16 kHz), the pulse's phase, labels, meta."""
    from voice_analyser_synth.synth import chimera_source, interactive, kl, kl_set, sampler
    got = {}
    orig_area, orig_kl, orig_it = chimera_source.area_track, kl.render, interactive.render

    def area_wrap(*a, **k):
        r = orig_area(*a, **k)
        got["phase"] = r["phase"]
        return r

    def kl_wrap(*a, **k):
        if k.get("flow") is None:  # the voiced render (aspiration and whisper prescribe a flow)
            if not on:
                k.pop("glottal_noise", None)
            r = orig_kl(*a, **k)
            got["flow"] = np.asarray(r["ug"], float)
            return r
        return orig_kl(*a, **k)

    def it_wrap(*a, **k):
        r = orig_it(*a, **k)
        got["flow"] = np.asarray(r["flow"], float)
        return r

    try:
        chimera_source.area_track, kl.render, interactive.render = area_wrap, kl_wrap, it_wrap
        if engine == "kl":
            c = kl_set.generate(i, _cfg_kl(), REF_SEED, keep_components=True, labels=False)
        else:
            c = sampler.generate(i, replace(_cfg_tube(on), interactive_coupled=coupled), REF_SEED, keep_components=True,
                                 labels=False)
    finally:
        chimera_source.area_track, kl.render, interactive.render = orig_area, orig_kl, orig_it
    return {"clip": c, **got}


def _third_octaves(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Power per third-octave band (CENTRES) of x over the masked samples (Welch, 1024-sample segments within runs)."""
    from scipy.signal import welch
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    acc, wsum = None, 0
    for s, e in zip(edges[::2], edges[1::2]):
        if e - s < 1024:
            continue
        f, p = welch(x[s:e], FS, nperseg=1024)
        acc = p * (e - s) if acc is None else acc + p * (e - s)
        wsum += e - s
    if acc is None:
        return np.full(len(CENTRES), np.nan)
    acc = acc / wsum
    lo, hi = CENTRES * 2 ** (-1 / 6), CENTRES * 2 ** (1 / 6)
    return np.array([acc[(f >= a) & (f < b)].mean() if np.any((f >= a) & (f < b)) else np.nan for a, b in zip(lo, hi)])


def _ratio_db(noise: np.ndarray, voice: np.ndarray, mask: np.ndarray) -> float:
    from scipy.signal import butter, sosfilt
    sos = butter(4, [1000, 5000], "band", fs=FS, output="sos")
    return float(10 * np.log10(np.sum(sosfilt(sos, noise)[mask] ** 2) / np.sum(sosfilt(sos, voice)[mask] ** 2)))


def _one(args):
    engine, i, out = args
    p = out / "part1" / engine / f"{i:04d}.npz"
    if p.exists():
        return engine, i
    on, off = _render(engine, i, True), _render(engine, i, False)
    c_on, c_off = on["clip"], off["clip"]
    v = c_on.labels["voiced"]
    rec = {"has_voice": bool(v.any())}
    if v.any():
        n = min(len(on["flow"]), len(off["flow"]), len(on["phase"]))
        m = np.repeat(v, 160)
        m = np.pad(m[:n], (0, max(0, n - len(m))))[:n] > 0
        nu = on["flow"][:n] - off["flow"][:n]  # the noise in the glottal flow
        shape = _third_octaves(np.diff(nu, prepend=0.0), m)  # differentiated: the cascade's aspiration is a radiated source
        ph = np.minimum((on["phase"][:n] % 1.0 * N_PHASE).astype(int), N_PHASE - 1)
        pw = np.bincount(ph[m], nu[m] ** 2, N_PHASE) / np.maximum(np.bincount(ph[m], None, N_PHASE), 1)
        fl = np.bincount(ph[m], off["flow"][:n][m], N_PHASE) / np.maximum(np.bincount(ph[m], None, N_PHASE), 1)
        vo_on, vo_off = np.asarray(c_on.components["voiced"], float), np.asarray(c_off.components["voiced"], float)
        k = min(len(vo_on), len(vo_off))
        mv = np.repeat(v, 160)
        mv = np.pad(mv[:k], (0, max(0, k - len(mv))))[:k] > 0
        meta = c_on.meta
        g = meta["kl"]["glottis"] if engine == "kl" else meta["tube"]["glottis"]
        rec.update(shape=shape, timing=pw / pw.mean(), flow_profile=fl / fl.max(),
                   level=_ratio_db(vo_on[:k] - vo_off[:k], vo_off[:k], mv), f0=float(np.median(c_on.labels["f0"][v])),
                   length=float(meta["length_cm"]), peak_area=float(g["peak_area_cm2"]), pressure=float(g["pressure"]))
        if engine == "tube":  # D-193's detector on the turbulence render (D-190 amendment 1's rule)
            from voice_analyser_synth.synth import interactive
            unc = _render(engine, i, True, coupled=False)["clip"].audio
            rec["residual"] = interactive.residual_oscillation(c_on.audio, unc)
    np.savez(p, **rec)
    return engine, i


def part1(out: Path):
    for e in ENGINES:
        (out / "part1" / e).mkdir(parents=True, exist_ok=True)
    jobs = [(e, i, out) for e in ENGINES for i in range(N_CLIPS)]
    with ProcessPoolExecutor(int(os.environ.get("D198_WORKERS", "10"))) as ex:
        for k, _ in enumerate(ex.map(_one, jobs, chunksize=2), 1):
            if k % 40 == 0:
                print(f"part 1: {k}/{len(jobs)}", flush=True)


def _load(out: Path, engine: str) -> list[dict]:
    rows = []
    for i in range(N_CLIPS):
        z = dict(np.load(out / "part1" / engine / f"{i:04d}.npz"))
        if bool(z["has_voice"]) and float(z.get("residual", 0.0)) <= 0.01:
            rows.append({"i": i, **z})
    return rows


def _summ(rows: list[dict]) -> dict:
    sh = np.array([10 * np.log10(r["shape"] / np.nanmean(r["shape"][REF_BANDS])) for r in rows])
    tm = np.array([r["timing"] for r in rows])
    return {"n": len(rows), "shape_db": np.nanmedian(sh, 0), "timing": np.median(tm, 0),
            "flow_profile": np.median(np.array([r["flow_profile"] for r in rows]), 0),
            "level": np.array([float(r["level"]) for r in rows])}


def part1_report(out: Path) -> bool:
    lines = [f"D-198 part 1: the turbulence in KL and the tube (seed {REF_SEED}, {N_CLIPS} clips each, train_v2's synth config, "
             "labels off); noise = turbulence on minus off on the same draws", ""]
    data = {e: _load(out, e) for e in ENGINES}
    n_drop = N_CLIPS - sum(1 for i in range(N_CLIPS) if (out / "part1" / "tube" / f"{i:04d}.npz").exists()
                           and float(dict(np.load(out / "part1" / "tube" / f"{i:04d}.npz")).get("residual", 0.0)) <= 0.01)
    lines.append(f"clips with voiced frames: KL {len(data['kl'])}, tube {len(data['tube'])} (tube clips with residual oscillation "
                 f"above 1 % dropped: {n_drop})")
    summ = {}
    for e in ENGINES:
        summ[e] = {"all": _summ(data[e])}
        for a, b in F0_BANDS:
            sub = [r for r in data[e] if a <= float(r["f0"]) < b]
            if len(sub) >= 5:
                summ[e][f"{a}-{b}"] = _summ(sub)
    lines += ["", "1. Shape: the differentiated noise flow per third octave, dB re its 1-2 kHz level (median over clips)",
              "   centre Hz " + " ".join(f"{c:6.0f}" for c in CENTRES)]
    for e in ENGINES:
        for k, s in summ[e].items():
            lines.append(f"   {e:4s} {k:9s} (n {s['n']:3d}) " + " ".join(f"{x:+6.1f}" for x in s["shape_db"]))
    lines += ["", f"2. Timing: noise power by glottal phase ({N_PHASE} bins from the pulse's opening; mean 1), and the voiced flow's profile (peak 1)"]
    for e in ENGINES:
        s = summ[e]["all"]
        lines.append(f"   {e:4s} noise " + " ".join(f"{x:4.2f}" for x in s["timing"]))
        lines.append(f"   {e:4s} flow  " + " ".join(f"{x:4.2f}" for x in s["flow_profile"]))
    lines += ["", "3. Level: noise minus voice, 1-5 kHz, voiced frames (dB)"]
    fits = {}
    for e in ENGINES:
        rows = data[e]
        lv = np.array([float(r["level"]) for r in rows])
        X = np.column_stack([np.ones(len(rows)), np.log2([float(r["f0"]) / 200.0 for r in rows]),
                             np.log2([float(r["length"]) / 17.5 for r in rows])])
        coef, *_ = np.linalg.lstsq(X, lv, rcond=None)
        res = lv - X @ coef
        Xa = np.column_stack([X, np.log2([float(r["peak_area"]) for r in rows]), [float(r["pressure"]) / 980.665 for r in rows]])
        ca, *_ = np.linalg.lstsq(Xa, lv, rcond=None)
        fits[e] = {"coef": coef.tolist(), "sd": float(res.std(ddof=3)), "coef_with_glottis": ca.tolist(),
                   "sd_with_glottis": float((lv - Xa @ ca).std(ddof=5))}
        lines.append(f"   {e:4s} median {np.median(lv):+.1f}, 10th-90th {np.percentile(lv, 10):+.1f} to {np.percentile(lv, 90):+.1f}; "
                     f"law a + b log2(f0/200) + c log2(L/17.5): a {coef[0]:+.1f}, b {coef[1]:+.1f}, c {coef[2]:+.1f}, residual SD "
                     f"{fits[e]['sd']:.1f} dB (with log2 peak area and pressure: SD {fits[e]['sd_with_glottis']:.1f})")
        for k, s in summ[e].items():
            if k != "all":
                lines.append(f"        f0 {k:9s} median {np.median(s['level']):+.1f} (n {s['n']})")
    # agreement (registered): shape within 3 dB per band, timing r >= 0.9, level medians within 3 dB
    ds = np.abs(summ["kl"]["all"]["shape_db"] - summ["tube"]["all"]["shape_db"])
    r = float(np.corrcoef(summ["kl"]["all"]["timing"], summ["tube"]["all"]["timing"])[0, 1])
    dl = abs(float(np.median(summ["kl"]["all"]["level"]) - np.median(summ["tube"]["all"]["level"])))
    ok = bool(np.nanmax(ds) <= AGREE_SHAPE_DB and r >= AGREE_TIMING_R and dl <= AGREE_LEVEL_DB)
    lines += ["", f"Agreement (registered): shape |KL - tube| max {np.nanmax(ds):.1f} dB (bar {AGREE_SHAPE_DB}), "
              f"timing r {r:.2f} (bar {AGREE_TIMING_R}), level medians {dl:.1f} dB apart (bar {AGREE_LEVEL_DB}): "
              + ("AGREE: the fit uses both, weighted equally" if ok else "DISAGREE: stop after part 1 (Hannah chooses the reference)")]
    text = "\n".join(lines)
    print(text)
    (out / "part1.txt").write_text(text + "\n", encoding="utf-8")
    js = {e: {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in s.items()} for k, s in summ[e].items()}
          for e in ENGINES}
    (out / "part1.json").write_text(json.dumps({"summary": js, "level_fits": fits, "agree": ok}, indent=1), encoding="utf-8")
    return ok


# ---------------------------------------------------------------- part 2: the fit (amendment 1's combined target)

FIT_CLIPS = range(0, 120)  # registered: the fit uses clips 0-119; 120-159 are held out
HI_BANDS = CENTRES >= 3990  # amendment 1: KL's shape alone at 4, 5 and 6.3 kHz
TARGET_DB = -23.8


def _bw_pow(f, fc, order, kind):
    r = (f / fc) ** (2 * order)
    return r / (1 + r) if kind == "hp" else 1 / (1 + r)


def model_shape_db(hp_hz: float, lp_hz: float, tilt: float) -> np.ndarray:
    """The fitted noise filter's level per third-octave centre (dB re its 1-2 kHz mean): second-order Butterworth
    high-pass and low-pass, times (f / 1 kHz)^tilt in dB per octave."""
    p = _bw_pow(CENTRES, hp_hz, 2, "hp") * _bw_pow(CENTRES, lp_hz, 2, "lp") * (CENTRES / 1000.0) ** (tilt / (10 * np.log10(2)))
    db = 10 * np.log10(p)
    return db - db[REF_BANDS].mean()


def _target(out: Path, rows_by_engine: dict | None = None) -> dict:
    data = rows_by_engine or {e: [r for r in _load(out, e) if r["i"] in FIT_CLIPS] for e in ENGINES}
    s = {e: _summ(data[e]) for e in ENGINES}
    shape = 0.5 * (s["kl"]["shape_db"] + s["tube"]["shape_db"])
    shape[HI_BANDS] = s["kl"]["shape_db"][HI_BANDS]
    timing = 0.5 * (s["kl"]["timing"] + s["tube"]["timing"])
    flow = 0.5 * (s["kl"]["flow_profile"] + s["tube"]["flow_profile"])
    fits = []
    for e in ENGINES:
        rows = data[e]
        lv = np.array([float(r["level"]) for r in rows])
        X = np.column_stack([np.ones(len(rows)), np.log2([float(r["f0"]) / 200.0 for r in rows]),
                             np.log2([float(r["length"]) / 17.5 for r in rows])])
        coef, *_ = np.linalg.lstsq(X, lv, rcond=None)
        fits.append((coef, float((lv - X @ coef).std(ddof=3)), X))
    b, c = float(np.mean([f[0][1] for f in fits])), float(np.mean([f[0][2] for f in fits]))
    sd = float(np.mean([f[1] for f in fits]))
    Xall = np.vstack([f[2] for f in fits])
    a = TARGET_DB - float(np.median(Xall[:, 1] * b + Xall[:, 2] * c))  # the law's median over the reference clips: -23.8
    return {"shape_db": shape, "timing": timing, "flow_profile": flow, "level": {"a": a, "b": b, "c": c, "sd": sd},
            "n": {e: len(data[e]) for e in ENGINES}}


def fit(out: Path) -> dict:
    t = _target(out)
    band = (CENTRES >= 99) & (CENTRES <= 6400)
    best = None
    for hp in np.geomspace(80, 3000, 60):
        for lp in np.geomspace(800, 12000, 60):
            if lp <= hp:
                continue
            for tilt in np.arange(-12, 12.01, 0.5):
                e = np.mean((model_shape_db(hp, lp, tilt)[band] - t["shape_db"][band]) ** 2)
                if best is None or e < best[0]:
                    best = (e, hp, lp, tilt)
    _, hp, lp, tilt = best
    # timing: the noise amplitude follows floor + (1 - floor) g^k, g the flow (peak 1); its power is that squared
    g = t["flow_profile"] / t["flow_profile"].max()
    bt = None
    for fl in np.arange(0.0, 0.51, 0.01):
        for k in np.arange(0.25, 8.01, 0.05):
            m2 = (fl + (1 - fl) * g ** k) ** 2
            m2 = m2 / m2.mean()
            e = np.mean((m2 - t["timing"]) ** 2)
            if bt is None or e < bt[0]:
                bt = (e, fl, k)
    _, fl, k = bt
    m2 = (fl + (1 - fl) * g ** k) ** 2
    res = {"hp_hz": float(hp), "lp_hz": float(lp), "tilt_db_oct": float(tilt), "floor": float(fl), "k": float(k),
           "level": t["level"], "target": {kk: (v.tolist() if isinstance(v, np.ndarray) else v) for kk, v in t.items()},
           "shape_rms_db": float(np.sqrt(best[0])), "timing_r": float(np.corrcoef(m2, t["timing"])[0, 1])}
    (out / "fit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = [f"D-198 part 2 fit (reference clips 0-119; amendment 1's combined target): n {t['n']}",
             f"shape: high-pass {hp:.0f} Hz, low-pass {lp:.0f} Hz (2nd order each), tilt {tilt:+.1f} dB/oct; rms error {res['shape_rms_db']:.2f} dB",
             "   centre Hz " + " ".join(f"{c_:6.0f}" for c_ in CENTRES),
             "   target    " + " ".join(f"{x:+6.1f}" for x in t["shape_db"]),
             "   model     " + " ".join(f"{x:+6.1f}" for x in model_shape_db(hp, lp, tilt)),
             f"timing: amplitude floor {fl:.2f} + (1 - floor) g^{k:.2f} (g the flow, peak 1); power profile r {res['timing_r']:.3f} with the target",
             f"level (dB, noise minus voice, 1-5 kHz): {t['level']['a']:+.2f} {t['level']['b']:+.2f} log2(f0/200) {t['level']['c']:+.2f} log2(L/17.5), "
             f"+ N(0, {t['level']['sd']:.2f})"]
    print("\n".join(lines))
    (out / "fit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


HELD_OUT = range(120, 160)
CHECK_BANDS = (CENTRES >= 300) & (CENTRES <= 6400)


def _cfg_fitted():
    import d059_realness as d9
    return replace(d9.synth_config(), p_interactive=0.0, aspiration_model="fitted")


def _check_one(args):
    """A held-out recipe through the cascade's fitted model: the aspiration's source (before the tract), its glottal
    phase, the level against the voice and the law's prediction."""
    i, out = args
    from voice_analyser_synth.synth import sampler, voice
    got = {}
    orig = voice._fitted_aspiration

    def wrap(traj, cycles, va, voiced, white, fit_, asp_tract, fs):
        got["src"] = orig(traj, cycles, va, voiced, white, fit_, lambda x: x, fs)
        got["pred"] = fit_["a"] + fit_["b"] * np.log2(float(np.median(traj.f0[traj.voice_amp > 0.5 * traj.voice_amp.max()])) / 200.0) \
            + fit_["c"] * np.log2(fit_["length_cm"] / 17.5)
        return orig(traj, cycles, va, voiced, white, fit_, asp_tract, fs)

    try:
        voice._fitted_aspiration = wrap
        c = sampler.generate(i, _cfg_fitted(), REF_SEED, keep_components=True, labels=False)
    finally:
        voice._fitted_aspiration = orig
    v = c.labels["voiced"]
    if not v.any() or "src" not in got:
        return i, None
    src, cyc = got["src"], np.asarray(c.components["cycles"])
    n = min(len(src), len(cyc))
    m = np.repeat(v, 160)
    m = np.pad(m[:n], (0, max(0, n - len(m))))[:n] > 0
    ph = np.minimum((cyc[:n] % 1.0 * N_PHASE).astype(int), N_PHASE - 1)
    pw = np.bincount(ph[m], src[:n][m] ** 2, N_PHASE) / np.maximum(np.bincount(ph[m], None, N_PHASE), 1)
    asp, vo = np.asarray(c.components["aspiration"], float), np.asarray(c.components["voiced"], float)
    k = min(len(asp), len(vo))
    mv = np.repeat(v, 160)
    mv = np.pad(mv[:k], (0, max(0, k - len(mv))))[:k] > 0
    return i, {"shape": _third_octaves(src[:n], m), "timing": pw / pw.mean(), "level": _ratio_db(asp[:k], vo[:k], mv),
               "pred": float(got["pred"]), "e": float(c.meta["fitted_aspiration"]["e_db"]), "tract": c.meta["tract"]}


def check(out: Path) -> bool:
    t = json.loads((out / "fit.json").read_text(encoding="utf-8"))
    tgt = t["target"]
    with ProcessPoolExecutor(int(os.environ.get("D198_WORKERS", "10"))) as ex:
        rows = [r for _, r in ex.map(_check_one, [(i, out) for i in HELD_OUT]) if r is not None]
    sh = np.nanmedian([10 * np.log10(r["shape"] / np.nanmean(r["shape"][REF_BANDS])) for r in rows], 0)
    d_sh = np.abs(sh - np.array(tgt["shape_db"]))
    tm = np.median([r["timing"] for r in rows], 0)
    rt = float(np.corrcoef(tm, tgt["timing"])[0, 1])
    res = np.array([r["level"] - r["pred"] for r in rows])
    sd_t = float(tgt["level"]["sd"])
    c1 = bool(np.nanmax(d_sh[CHECK_BANDS]) <= 3.0)
    c2 = rt >= 0.9
    c3 = bool(abs(np.median(res)) <= 3.0 and abs(res.std(ddof=1) - sd_t) <= 0.3 * sd_t)
    ok = c1 and c2 and c3
    lines = [f"D-198 part 2 held-out check: reference recipes {HELD_OUT.start}-{HELD_OUT.stop - 1} (seed {REF_SEED}) through the cascade's "
             f"fitted model (train_v2's synth config, p_interactive 0); {len(rows)} with voiced frames "
             f"({sum(r['tract'] == 'tube' for r in rows)} tube-pole, {sum(r['tract'] == 'cascade' for r in rows)} cascade-formant)",
             "   centre Hz " + " ".join(f"{c_:6.0f}" for c_ in CENTRES),
             "   target    " + " ".join(f"{x:+6.1f}" for x in tgt["shape_db"]),
             "   held out  " + " ".join(f"{x:+6.1f}" for x in sh),
             f"1. shape within 3 dB per band 300 Hz - 6.3 kHz: max |diff| {np.nanmax(d_sh[CHECK_BANDS]):.2f} dB: {'PASS' if c1 else 'FAIL'}",
             f"2. timing r {rt:.3f} (bar 0.9): {'PASS' if c2 else 'FAIL'}",
             "   target    " + " ".join(f"{x:4.2f}" for x in tgt["timing"]),
             "   held out  " + " ".join(f"{x:4.2f}" for x in tm),
             f"3. level, measured minus the law (without the drawn deviation): median {np.median(res):+.2f} dB (bar 3), SD {res.std(ddof=1):.2f} "
             f"against the target's {sd_t:.2f} (bar 30 %): {'PASS' if c3 else 'FAIL'}; measured minus law with the deviation: median "
             f"{np.median([r['level'] - r['pred'] - r['e'] for r in rows]):+.2f}, SD {np.std([r['level'] - r['pred'] - r['e'] for r in rows], ddof=1):.2f}",
             "", f"Decision: the fit is {'ACCEPTED' if ok else 'NOT ACCEPTED (part 3 does not run)'}"]
    text = "\n".join(lines)
    print(text)
    (out / "check.txt").write_text(text + "\n", encoding="utf-8")
    return ok


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "part1":
        part1(out)
    elif cmd == "part1-report":
        sys.exit(0 if part1_report(out) else 1)
    elif cmd == "fit":
        fit(out)
    elif cmd == "check":
        sys.exit(0 if check(out) else 1)
