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


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "part1":
        part1(out)
    elif cmd == "part1-report":
        sys.exit(0 if part1_report(out) else 1)
