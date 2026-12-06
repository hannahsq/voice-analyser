r"""D-199: the cascade's aspiration fitted per source, each against KL and tube references with that source. See
decisions.md D-199 (and D-198, whose measures and combination rule this reuses).

    python d199_source_fitted_aspiration.py part1 OUT          (CPU: references, KL and the tube x LF / Rosenberg / CHIMERA,
                                                                turbulence on and off, plus the gain-linearity spot check)
    python d199_source_fitted_aspiration.py part1-report OUT   (CPU: per source and engine, the three measures; the gain
                                                                rescale; the combined targets)

Part 1 references (seed 6199, train_v2's synth config, labels off). The interactive tube (D-193's load) and KL, each with
  - LF: the LF-derived area pulse, Ra, Rg and Rk each off Fant's line with probability 1/2 (`p_lf_offline` 0.5, D-158's
    ranges), turbulence on any pulse, 240 clips;
  - Rosenberg: the area pulse at the clip's speed-quotient draw, turbulence on any pulse, 160 clips;
  - CHIMERA: its pulse with tension and breathiness drawn (D-189's ranges), its turbulence, 160 clips.
Each clip is rendered with the turbulence on and off on the same draws; the noise is the difference. The glottal flow is
captured by wrapping `kl.render` / `interactive.render`; the pulse's phase from `chimera_source.area_track` (CHIMERA) or
`interactive.glottal_area_track`'s cycles (LF, Rosenberg).

The gain: one per engine (KL's `chimera_noise_gain`, the tube's D-194 calibration), rescaled so that the median level over
the engine's CHIMERA clips is CHIMERA's -23.8 dB. The turbulence is linear in the gain, so the rescale is a level offset
applied to every source of that engine; the implied gains are reported, and a spot check re-renders 10 CHIMERA and 10 LF
clips per engine at the rescaled gain (reported, deciding nothing).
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
import d198_fitted_aspiration as d198  # noqa: E402  (measures: third octaves, the level ratio, the f0 bands)

REF_SEED = int(os.environ.get("D199_REF_SEED", 6199))  # registered: 6199
SCALE = float(os.environ.get("D199_SCALE", 1.0))  # smoke tests only: fewer clips per source
N_BY_SOURCE = {s: max(2, int(round(n * SCALE))) for s, n in (("lf", 240), ("rosenberg", 160), ("chimera", 160))}
SOURCES = tuple(N_BY_SOURCE)
ENGINES = ("kl", "tube")
CENTRES, REF_BANDS, N_PHASE, FS = d198.CENTRES, d198.REF_BANDS, d198.N_PHASE, d198.FS
TARGET_DB = -23.8
P_OFFLINE = 0.5
N_SPOT = int(os.environ.get("D199_SPOT", 10))


def _base():
    import d059_realness as d9
    return d9.synth_config()


def _cfg(engine: str, source: str, on: bool, gain: float | None = None):
    """The clip's config. gain None: the engine's default gain (KL's chimera_noise_gain; the tube's D-194 calibration)."""
    from voice_analyser_synth.synth import kl_set
    base = _base()
    if engine == "tube":
        g = d198._tube_gain() if gain is None else gain
        c = replace(base, p_tube=1.0, p_interactive=1.0, interactive_chimera_noise_gain=g if on else None)
        if source == "chimera":
            return replace(c, p_chimera_pulse=1.0)
        return replace(c, p_chimera_pulse=0.0, p_lf_pulse=1.0 if source == "lf" else 0.0, interactive_turbulence_any_pulse=True,
                       p_lf_offline=P_OFFLINE if source == "lf" else 0.0)
    k = kl_set.KLSetConfig(synth=replace(base, p_tube=1.0, p_lf_offline=P_OFFLINE if source == "lf" else 0.0))
    if gain is not None:
        k = replace(k, chimera_noise_gain=gain)
    if source == "chimera":
        return replace(k, p_chimera_pulse=1.0)
    return replace(k, p_chimera_pulse=0.0, p_lf_pulse=1.0 if source == "lf" else 0.0, turbulence_any_pulse=True)


def _render(engine: str, source: str, i: int, on: bool, coupled: bool = True, gain: float | None = None) -> dict:
    """One clip with the turbulence on or off: the clip, its glottal flow (16 kHz), the pulse's phase and the Rd track."""
    from voice_analyser_synth.synth import chimera_source, interactive, kl, kl_set, sampler
    got = {}
    o_area, o_kl, o_it, o_gat = chimera_source.area_track, kl.render, interactive.render, interactive.glottal_area_track

    def area_wrap(*a, **k):
        r = o_area(*a, **k)
        got["phase"] = r["phase"]
        return r

    def gat_wrap(traj, *a, **k):
        r = o_gat(traj, *a, **k)
        got["cycles"] = np.asarray(r["cycles"], float)
        got["rd"] = float(np.median(traj.rd[traj.voice_amp > 0.5 * traj.voice_amp.max()])) if traj.voice_amp.max() > 0 else np.nan
        return r

    def kl_wrap(*a, **k):
        if k.get("flow") is None:  # the voiced render (aspiration and whisper prescribe a flow)
            if not on:
                k.pop("glottal_noise", None)
            r = o_kl(*a, **k)
            got["flow"] = np.asarray(r["ug"], float)
            return r
        return o_kl(*a, **k)

    def it_wrap(*a, **k):
        r = o_it(*a, **k)
        got["flow"] = np.asarray(r["flow"], float)
        return r

    try:
        chimera_source.area_track, kl.render, interactive.render = area_wrap, kl_wrap, it_wrap
        interactive.glottal_area_track = gat_wrap
        cfg = _cfg(engine, source, on, gain)
        if engine == "kl":
            c = kl_set.generate(i, cfg, REF_SEED, keep_components=True, labels=False)
        else:
            c = sampler.generate(i, replace(cfg, interactive_coupled=coupled), REF_SEED, keep_components=True, labels=False)
    finally:
        chimera_source.area_track, kl.render, interactive.render = o_area, o_kl, o_it
        interactive.glottal_area_track = o_gat
    phase = got.get("phase") if source == "chimera" else got["cycles"] % 1.0
    return {"clip": c, "flow": got["flow"], "phase": phase, "rd": got["rd"]}


def _source_params(engine: str, source: str, meta: dict, rd: float) -> dict:
    m = meta["kl"] if engine == "kl" else meta["tube"]
    assert m["pulse"] == source, (engine, source, m["pulse"])
    if source == "lf":
        f = (m if engine == "kl" else meta).get("lf_offline", {"ra": 1.0, "rg": 1.0, "rk": 1.0})
        return {"rd": rd, "ra_f": float(f["ra"]), "rg_f": float(f["rg"]), "rk_f": float(f["rk"])}
    if source == "rosenberg":
        return {"rd": rd, "sq": float(m["area_sq"])}
    return {"tension": float(m["chimera"]["tension"]), "breathiness": float(m["chimera"]["breathiness"])}


def _measure(on: dict, off: dict, engine: str, source: str) -> dict:
    c_on, c_off = on["clip"], off["clip"]
    v = c_on.labels["voiced"]
    rec = {"has_voice": bool(v.any())}
    if not v.any():
        return rec
    n = min(len(on["flow"]), len(off["flow"]), len(on["phase"]))
    m = np.repeat(v, 160)
    m = np.pad(m[:n], (0, max(0, n - len(m))))[:n] > 0
    nu = on["flow"][:n] - off["flow"][:n]  # the noise in the glottal flow
    shape = d198._third_octaves(np.diff(nu, prepend=0.0), m)  # differentiated: the cascade's aspiration is radiated
    ph = np.minimum((np.asarray(on["phase"][:n]) % 1.0 * N_PHASE).astype(int), N_PHASE - 1)
    cnt = np.maximum(np.bincount(ph[m], None, N_PHASE), 1)
    pw = np.bincount(ph[m], nu[m] ** 2, N_PHASE) / cnt
    fl = np.bincount(ph[m], off["flow"][:n][m], N_PHASE) / cnt
    vo_on, vo_off = np.asarray(c_on.components["voiced"], float), np.asarray(c_off.components["voiced"], float)
    k = min(len(vo_on), len(vo_off))
    mv = np.repeat(v, 160)
    mv = np.pad(mv[:k], (0, max(0, k - len(mv))))[:k] > 0
    meta = c_on.meta
    g = meta["kl"]["glottis"] if engine == "kl" else meta["tube"]["glottis"]
    rec.update(shape=shape, timing=pw / pw.mean(), flow_profile=fl / fl.max(),
               level=d198._ratio_db(vo_on[:k] - vo_off[:k], vo_off[:k], mv), f0=float(np.median(c_on.labels["f0"][v])),
               length=float(meta["length_cm"]), peak_area=float(g["peak_area_cm2"]), pressure=float(g["pressure"]),
               **_source_params(engine, source, meta, on["rd"]))
    return rec


def _one(args):
    engine, source, i, out = args
    p = out / "part1" / engine / source / f"{i:04d}.npz"
    if p.exists():
        return
    on, off = _render(engine, source, i, True), _render(engine, source, i, False)
    rec = _measure(on, off, engine, source)
    if rec["has_voice"] and engine == "tube":  # D-193's detector on the turbulence render (D-190 amendment 1's rule)
        from voice_analyser_synth.synth import interactive
        rec["residual"] = interactive.residual_oscillation(on["clip"].audio, _render(engine, source, i, True, coupled=False)["clip"].audio)
    np.savez(p, **rec)


def _workers() -> int:
    return int(os.environ.get("D199_WORKERS", "10"))


def part1(out: Path):
    jobs = []
    for e in ENGINES:
        for s in SOURCES:
            (out / "part1" / e / s).mkdir(parents=True, exist_ok=True)
            jobs += [(e, s, i, out) for i in range(N_BY_SOURCE[s])]
    jobs.sort(key=lambda j: (j[2], j[0], j[1]))  # interleaved, so a partial run covers every cell
    with ProcessPoolExecutor(_workers()) as ex:
        for k, _ in enumerate(ex.map(_one, jobs, chunksize=1), 1):
            if k % 50 == 0:
                print(f"part 1: {k}/{len(jobs)}", flush=True)
    offsets = gain_offsets(out)
    (out / "gains.json").write_text(json.dumps(offsets, indent=1), encoding="utf-8")
    spot(out, offsets)


def _load(out: Path, engine: str, source: str) -> list[dict]:
    rows = []
    for i in range(N_BY_SOURCE[source]):
        z = dict(np.load(out / "part1" / engine / source / f"{i:04d}.npz"))
        # a clip whose flow never passes the Reynolds gate has no turbulence at all (noise exactly 0: level -inf, no
        # shape or timing); counted by `_n_silent`, left out of the measures (noted in the log, not registered)
        if bool(z["has_voice"]) and float(z.get("residual", 0.0)) <= 0.01 and np.isfinite(float(z["level"])):
            rows.append({"i": i, **{k: (v if v.ndim else v.item()) for k, v in z.items()}})
    return rows


def _n_silent(out: Path, engine: str, source: str) -> int:
    n = 0
    for i in range(N_BY_SOURCE[source]):
        z = np.load(out / "part1" / engine / source / f"{i:04d}.npz")
        n += int(bool(z["has_voice"]) and not np.isfinite(float(z["level"])))
    return n


def _n_dropped(out: Path, source: str) -> int:
    n = 0
    for i in range(N_BY_SOURCE[source]):
        z = np.load(out / "part1" / "tube" / source / f"{i:04d}.npz")
        n += int(bool(z["has_voice"]) and float(z["residual"]) > 0.01)
    return n


def _default_gain(engine: str) -> float:
    from voice_analyser_synth.synth import kl_set
    return kl_set.KLSetConfig().chimera_noise_gain if engine == "kl" else d198._tube_gain()


def gain_offsets(out: Path) -> dict:
    """Per engine: the dB offset that puts the CHIMERA clips' median level at -23.8, the implied gain, and the split-half
    difference (even against odd clips)."""
    res = {}
    for e in ENGINES:
        rows = _load(out, e, "chimera")
        lv = np.array([r["level"] for r in rows])
        idx = np.array([r["i"] for r in rows])
        off = TARGET_DB - float(np.median(lv))
        half = float(np.median(lv[idx % 2 == 0]) - np.median(lv[idx % 2 == 1]))
        res[e] = {"offset_db": off, "gain_before": _default_gain(e), "gain": _default_gain(e) * 10 ** (off / 20),
                  "split_half_db": half, "n": len(rows)}
    return res


def _spot_one(args):
    engine, source, i, gain, out = args
    on, off = _render(engine, source, i, True, gain=gain), _render(engine, source, i, False, gain=gain)
    rec = _measure(on, off, engine, source)
    return engine, source, i, (float(rec["level"]) if rec["has_voice"] else None)


def spot(out: Path, offsets: dict):
    """Linearity: N_SPOT voiced CHIMERA and LF clips per engine re-rendered at the rescaled gain; measured level against
    the default-gain level plus the offset. Reported, deciding nothing."""
    p = out / "spot.json"
    if p.exists() or N_SPOT <= 0:
        return
    jobs, want = [], {}
    for e in ENGINES:
        for s in ("chimera", "lf"):
            rows = _load(out, e, s)[:N_SPOT]
            for r in rows:
                want[(e, s, r["i"])] = r["level"] + offsets[e]["offset_db"]
                jobs.append((e, s, r["i"], offsets[e]["gain"], out))
    res = []
    with ProcessPoolExecutor(_workers()) as ex:
        for e, s, i, lv in ex.map(_spot_one, jobs, chunksize=1):
            if lv is not None:
                res.append({"engine": e, "source": s, "i": i, "predicted": want[(e, s, i)], "measured": lv})
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- part 1 report


def _summ(rows: list[dict]) -> dict:
    sh = np.array([10 * np.log10(r["shape"] / np.nanmean(r["shape"][REF_BANDS])) for r in rows])
    return {"n": len(rows), "shape_db": np.nanmedian(sh, 0), "timing": np.median([r["timing"] for r in rows], 0),
            "flow_profile": np.median([r["flow_profile"] for r in rows], 0), "level": np.array([r["level"] for r in rows])}


def _peak_phase(prof: np.ndarray) -> float:
    return (int(np.argmax(prof)) + 0.5) / len(prof)


def _source_terms(source: str, rows: list[dict]) -> tuple[list[str], np.ndarray]:
    if source == "lf":
        return (["Rd-1.5", "log2 Ra_f", "log2 Rg_f", "log2 Rk_f"],
                np.column_stack([[r["rd"] - 1.5 for r in rows]] + [np.log2([r[k] for r in rows]) for k in ("ra_f", "rg_f", "rk_f")]))
    if source == "rosenberg":
        return ["Rd-1.5", "sq-1.45"], np.column_stack([[r["rd"] - 1.5 for r in rows], [r["sq"] - 1.45 for r in rows]])
    return ["tension-0.5", "breath-0.25"], np.column_stack([[r["tension"] - 0.5 for r in rows], [r["breathiness"] - 0.25 for r in rows]])


def level_law(source: str, rows_by_engine: dict, offsets: dict) -> dict:
    """Least squares over both engines' clips (levels rescaled): a + b log2(f0/200) + c log2(L/17.5) + the source's terms
    + an engine term (centred, so a is the engines' mean). Coefficients with 95 % intervals (normal approximation)."""
    rows = [(e, r) for e in ENGINES for r in rows_by_engine[e]]
    lv = np.array([r["level"] + offsets[e]["offset_db"] for e, r in rows])
    names, S = _source_terms(source, [r for _, r in rows])
    X = np.column_stack([np.ones(len(rows)), np.log2([r["f0"] / 200.0 for _, r in rows]),
                         np.log2([r["length"] / 17.5 for _, r in rows]), S, [0.5 if e == "kl" else -0.5 for e, _ in rows]])
    coef, *_ = np.linalg.lstsq(X, lv, rcond=None)
    res = lv - X @ coef
    dof = len(lv) - X.shape[1]
    sd = float(np.sqrt(res @ res / dof))
    se = sd * np.sqrt(np.diag(np.linalg.pinv(X.T @ X)))
    allnames = ["a", "b log2(f0/200)", "c log2(L/17.5)"] + names + ["engine (KL - tube)"]
    return {"terms": {nm: {"coef": float(c), "ci": [float(c - 1.96 * s), float(c + 1.96 * s)]} for nm, c, s in zip(allnames, coef, se)},
            "sd": sd, "n": len(lv)}


def part1_report(out: Path) -> None:
    offsets = json.loads((out / "gains.json").read_text(encoding="utf-8"))
    lines = [f"D-199 part 1: the turbulence in KL and the tube per source (seed {REF_SEED}, train_v2's synth config, labels off); "
             "noise = turbulence on minus off on the same draws", ""]
    data = {s: {e: _load(out, e, s) for e in ENGINES} for s in SOURCES}
    lines.append("clips with voiced frames (tube clips with residual oscillation above 1 % dropped):")
    for s in SOURCES:
        lines.append(f"   {s:9s} of {N_BY_SOURCE[s]}: KL {len(data[s]['kl'])}, tube {len(data[s]['tube'])} (dropped {_n_dropped(out, s)}; "
                     f"voiced but no turbulence at all, left out: KL {_n_silent(out, 'kl', s)}, tube {_n_silent(out, 'tube', s)})")
    lines += ["", "Gain, one per engine, rescaled so the median over its CHIMERA clips is -23.8 dB (linear in the gain; a level offset):"]
    for e in ENGINES:
        o = offsets[e]
        lines.append(f"   {e:4s} offset {o['offset_db']:+.2f} dB: gain {o['gain_before']:.4g} -> {o['gain']:.4g}; split-half (even - odd "
                     f"clips) {o['split_half_db']:+.2f} dB (n {o['n']})")
    sp = out / "spot.json"
    if sp.exists():
        res = json.loads(sp.read_text(encoding="utf-8"))
        for e in ENGINES:
            for s in ("chimera", "lf"):
                d = [r["measured"] - r["predicted"] for r in res if r["engine"] == e and r["source"] == s]
                if d:
                    lines.append(f"   linearity spot check, {e} {s}: re-rendered at the new gain, measured minus predicted median "
                                 f"{np.median(d):+.2f} dB, range {min(d):+.2f} to {max(d):+.2f} (n {len(d)})")
    summ, comb, laws = {}, {}, {}
    for s in SOURCES:
        summ[s] = {e: _summ(data[s][e]) for e in ENGINES}
        k, t = summ[s]["kl"], summ[s]["tube"]
        shape = 0.5 * (k["shape_db"] + t["shape_db"])
        shape[d198.HI_BANDS] = k["shape_db"][d198.HI_BANDS]  # amendment 1 (Hannah): KL only at 4 kHz and above
        comb[s] = {"shape_db": shape, "timing": 0.5 * (k["timing"] + t["timing"]),
                   "flow_profile": 0.5 * (k["flow_profile"] + t["flow_profile"])}
        laws[s] = level_law(s, data[s], offsets)
    lines += ["", "1. Shape: the differentiated noise flow per third octave, dB re its 1-2 kHz level (median over clips); "
              "combined: the engines' mean below 4 kHz, KL's alone at 4 kHz and above",
              "   centre Hz              " + " ".join(f"{c:6.0f}" for c in CENTRES)]
    for s in SOURCES:
        for e in ENGINES:
            lines.append(f"   {s:9s} {e:4s} (n {summ[s][e]['n']:3d}) " + " ".join(f"{x:+6.1f}" for x in summ[s][e]["shape_db"]))
        lines.append(f"   {s:9s} combined        " + " ".join(f"{x:+6.1f}" for x in comb[s]["shape_db"]))
        d = np.abs(summ[s]["kl"]["shape_db"] - summ[s]["tube"]["shape_db"])
        lines.append(f"   {s:9s} |KL - tube| max {np.nanmax(d[~d198.HI_BANDS]):.1f} dB below 4 kHz, {np.nanmax(d[d198.HI_BANDS]):.1f} at 4 kHz and above")
    lines += ["", f"2. Timing: noise power by the pulse's own glottal phase ({N_PHASE} bins from its opening; mean 1), and the voiced "
              "flow's profile (peak 1); combined: the engines' mean"]
    for s in SOURCES:
        for e in ENGINES:
            lines.append(f"   {s:9s} {e:4s} noise " + " ".join(f"{x:4.2f}" for x in summ[s][e]["timing"]))
            lines.append(f"   {s:9s} {e:4s} flow  " + " ".join(f"{x:4.2f}" for x in summ[s][e]["flow_profile"]))
        r = float(np.corrcoef(summ[s]["kl"]["timing"], summ[s]["tube"]["timing"])[0, 1])
        lines.append(f"   {s:9s} KL-tube timing r {r:.2f}; noise peak at phase {_peak_phase(comb[s]['timing']):.2f}, "
                     f"flow peak at {_peak_phase(comb[s]['flow_profile']):.2f} (combined)")
    lines += ["", "3. Level: noise minus voice, 1-5 kHz, voiced frames (dB; each engine's offset applied)"]
    for s in SOURCES:
        for e in ENGINES:
            lv = summ[s][e]["level"] + offsets[e]["offset_db"]
            lines.append(f"   {s:9s} {e:4s} median {np.median(lv):+.1f}, 10th-90th {np.percentile(lv, 10):+.1f} to {np.percentile(lv, 90):+.1f}")
        lw = laws[s]
        lines.append(f"   {s:9s} law over both engines (n {lw['n']}), residual SD {lw['sd']:.2f} dB:")
        for nm, v in lw["terms"].items():
            lines.append(f"      {nm:20s} {v['coef']:+7.2f}  [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]")
    for s in SOURCES:
        for e in ENGINES:
            for a, b in d198.F0_BANDS:
                sub = [r for r in data[s][e] if a <= r["f0"] < b]
                if len(sub) >= 5:
                    lines.append(f"   {s:9s} {e:4s} f0 {a}-{b}: level median {np.median([r['level'] for r in sub]) + offsets[e]['offset_db']:+.1f} (n {len(sub)})")
    text = "\n".join(lines)
    print(text)
    (out / "part1.txt").write_text(text + "\n", encoding="utf-8")
    tolist = lambda d: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}  # noqa: E731
    js = {"gains": offsets, "summary": {s: {e: tolist(summ[s][e]) for e in ENGINES} for s in SOURCES},
          "combined": {s: tolist(comb[s]) for s in SOURCES}, "level_laws": laws}
    (out / "part1.json").write_text(json.dumps(js, indent=1), encoding="utf-8")



# ---------------------------------------------------------------- part 2: fits per source, and the model checks

FIT_FRAC = 0.75  # registered: each source's last quarter is held out
CHECK_BANDS = (CENTRES >= 300) & (CENTRES <= 6400)
FLOORS, KS = np.arange(0.0, 0.501, 0.01), np.arange(0.25, 8.001, 0.05)


def _cut(source: str) -> int:
    return int(N_BY_SOURCE[source] * FIT_FRAC)


def _split(rows: list[dict], source: str, held: bool) -> list[dict]:
    return [r for r in rows if (r["i"] >= _cut(source)) == held]


def model_flow(source: str, r: dict) -> np.ndarray:
    """Timing's g per phase bin (peak 1), amendment 1: LF the cascade's uncoupled flow at the clip's Rd and factors;
    Rosenberg and CHIMERA the clip's measured flow profile (turbulence off)."""
    if source != "lf":
        return np.asarray(r["flow_profile"], float) / np.max(r["flow_profile"])
    from voice_analyser_synth.synth import interactive as it
    f = (r["ra_f"], r["rg_f"], r["rk_f"])
    grid, tab = it.lf_flow_table() if all(x == 1.0 for x in f) else it.lf_flow_table_free(f)
    j = int(np.clip(np.round((r["rd"] - grid[0]) / 0.05), 0, len(grid) - 1))
    g = tab[j].reshape(N_PHASE, -1).mean(1)
    return g / g.max()


def timing_profile(g: np.ndarray, floor: float, k: float) -> np.ndarray:
    m2 = (floor + (1 - floor) * np.clip(g, 0, 1) ** k) ** 2
    return m2 / m2.mean()


def _fit_timing_clip(g: np.ndarray, prof: np.ndarray) -> tuple[float, float]:
    gg = np.clip(g, 1e-9, 1)[None, None, :]
    fl = FLOORS[:, None, None]
    m2 = (fl + (1 - fl) * gg ** KS[None, :, None]) ** 2
    m2 = m2 / m2.mean(-1, keepdims=True)
    e = np.mean((m2 - prof[None, None, :]) ** 2, -1)
    a, b = np.unravel_index(np.argmin(e), e.shape)
    return float(FLOORS[a]), float(KS[b])


def _groups(source: str, rows: list[dict]) -> dict:
    """Three groups per source parameter for the shape rule: terciles, or for an off-line factor below 1 / on the line /
    above 1 (half the clips sit at 1)."""
    out = {}
    for nm in {"lf": ("rd", "ra_f", "rg_f", "rk_f"), "rosenberg": ("rd", "sq"), "chimera": ("tension", "breathiness")}[source]:
        v = np.array([r[nm] for r in rows])
        if nm.endswith("_f"):
            idx = [v < 1.0, v == 1.0, v > 1.0]
        else:
            q = np.quantile(v, [1 / 3, 2 / 3])
            idx = [v <= q[0], (v > q[0]) & (v <= q[1]), v > q[1]]
        out[nm] = idx
    return out


def _combined_shape(rows_by_engine: dict) -> np.ndarray:
    k, t = _summ(rows_by_engine["kl"])["shape_db"], _summ(rows_by_engine["tube"])["shape_db"]
    sh = 0.5 * (k + t)
    sh[d198.HI_BANDS] = k[d198.HI_BANDS]
    return sh


def _fit_shape(target: np.ndarray) -> tuple[float, float, float, float]:
    band = (CENTRES >= 99) & (CENTRES <= 6400)
    best = None
    for hp in np.geomspace(80, 3000, 60):
        for lp in np.geomspace(800, 12000, 60):
            if lp <= hp:
                continue
            for tilt in np.arange(-12, 12.01, 0.5):
                e = np.mean((d198.model_shape_db(hp, lp, tilt)[band] - target[band]) ** 2)
                if best is None or e < best[0]:
                    best = (e, hp, lp, tilt)
    return float(best[1]), float(best[2]), float(best[3]), float(np.sqrt(best[0]))


def _terms(source: str, r: dict) -> np.ndarray:
    """The source's linear terms (centred as the level law's)."""
    if source == "lf":
        return np.array([r["rd"] - 1.5, np.log2(r["ra_f"]), np.log2(r["rg_f"]), np.log2(r["rk_f"])])
    if source == "rosenberg":
        return np.array([r["rd"] - 1.5, r["sq"] - 1.45])
    return np.array([r["tension"] - 0.5, r["breathiness"] - 0.25])


def _law_predict(law: dict, source: str, r: dict) -> float:
    c = [v["coef"] for v in law["terms"].values()]
    x = np.r_[1.0, np.log2(r["f0"] / 200.0), np.log2(r["length"] / 17.5), _terms(source, r), 0.0]  # engine term at its mean
    return float(np.dot(c, x))


def fit(out: Path) -> dict:
    offsets = json.loads((out / "gains.json").read_text(encoding="utf-8"))
    res, lines = {}, [f"D-199 part 2 fits (each source's first {int(FIT_FRAC * 100)} % of clips; amendment 1's timing flows)"]
    for s in SOURCES:
        data = {e: _split(_load(out, e, s), s, False) for e in ENGINES}
        target = _combined_shape(data)
        hp, lp, tilt, rms = _fit_shape(target)
        # the shape rule: the combined shape per group of each source parameter; > 3 dB between groups in a band
        # 300 Hz-6.3 kHz makes the shape a function of that parameter
        spread = {}
        allrows = [(e, r) for e in ENGINES for r in data[e]]
        for nm, idx in _groups(s, [r for _, r in allrows]).items():
            shapes = []
            for m in idx:
                sub = {e: [r for (ee, r), mm in zip(allrows, m) if mm and ee == e] for e in ENGINES}
                if min(len(v) for v in sub.values()) >= 5:
                    shapes.append(_combined_shape(sub))
            spread[nm] = float(np.nanmax(np.ptp(np.array(shapes)[:, CHECK_BANDS], 0))) if len(shapes) >= 2 else float("nan")
        # timing: floor and k per clip, then linear in the source's terms
        fk, X = [], []
        for _, r in allrows:
            fk.append(_fit_timing_clip(model_flow(s, r), np.asarray(r["timing"], float)))
            X.append(np.r_[1.0, _terms(s, r)])
        fk, X = np.array(fk), np.array(X)
        cf, *_ = np.linalg.lstsq(X, fk[:, 0], rcond=None)
        ck, *_ = np.linalg.lstsq(X, fk[:, 1], rcond=None)
        law = level_law(s, data, offsets)
        # interactions (caveat: not fitted; their sizes reported): the law refitted with each pairwise product added
        inter = {}
        names, S = _source_terms(s, [r for _, r in allrows])
        lv = np.array([r["level"] + offsets[e]["offset_db"] for e, r in allrows])
        base = np.column_stack([np.ones(len(allrows)), np.log2([r["f0"] / 200.0 for _, r in allrows]),
                                np.log2([r["length"] / 17.5 for _, r in allrows]), S, [0.5 if e == "kl" else -0.5 for e, _ in allrows]])
        for a_ in range(S.shape[1]):
            for b_ in range(a_ + 1, S.shape[1]):
                Xi = np.column_stack([base, S[:, a_] * S[:, b_]])
                ci, *_ = np.linalg.lstsq(Xi, lv, rcond=None)
                r_ = lv - Xi @ ci
                sd_i = np.sqrt(r_ @ r_ / (len(lv) - Xi.shape[1]))
                se = sd_i * np.sqrt(np.linalg.pinv(Xi.T @ Xi)[-1, -1])
                inter[f"{names[a_]} x {names[b_]}"] = [float(ci[-1]), float(ci[-1] - 1.96 * se), float(ci[-1] + 1.96 * se)]
        res[s] = {"shape": [hp, lp, tilt], "shape_rms_db": rms, "target_shape_db": target.tolist(), "shape_group_spread_db": spread,
                  "floor": cf.tolist(), "k": ck.tolist(), "level": law, "interactions": inter, "n": {e: len(data[e]) for e in ENGINES}}
        tn = ["1"] + _source_terms(s, [r for _, r in allrows])[0]
        lines += ["", f"{s} (n KL {len(data['kl'])}, tube {len(data['tube'])})",
                  f"  shape: high-pass {hp:.0f} Hz, low-pass {lp:.0f} Hz, tilt {tilt:+.1f} dB/oct; rms {rms:.2f} dB",
                  "    centre Hz " + " ".join(f"{c:6.0f}" for c in CENTRES),
                  "    target    " + " ".join(f"{x:+6.1f}" for x in target),
                  "    model     " + " ".join(f"{x:+6.1f}" for x in d198.model_shape_db(hp, lp, tilt)),
                  "  shape spread between parameter groups, max over 300 Hz-6.3 kHz (rule: > 3 dB makes it a function): "
                  + ", ".join(f"{k} {v:.1f} dB" for k, v in spread.items()),
                  "  timing floor = " + " ".join(f"{c:+.3f}·{t}" for c, t in zip(cf, tn)),
                  "  timing k     = " + " ".join(f"{c:+.3f}·{t}" for c, t in zip(ck, tn)),
                  f"    per-clip floor median {np.median(fk[:, 0]):.2f}, k median {np.median(fk[:, 1]):.2f}",
                  f"  level law (n {law['n']}), residual SD {law['sd']:.2f} dB:"]
        lines += [f"    {nm:20s} {v['coef']:+7.2f}  [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]" for nm, v in law["terms"].items()]
        lines += [f"    interaction {nm:24s} {v[0]:+7.2f}  [{v[1]:+.2f}, {v[2]:+.2f}]" for nm, v in inter.items()]
    text = "\n".join(lines)
    print(text)
    (out / "fit.txt").write_text(text + "\n", encoding="utf-8")
    (out / "fit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def _circ(a: float, b: float) -> float:
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def check_model(out: Path) -> dict:
    """Amendment 1's model checks on each source's held-out reference clips."""
    offsets = json.loads((out / "gains.json").read_text(encoding="utf-8"))
    fits = json.loads((out / "fit.json").read_text(encoding="utf-8"))
    res, lines = {}, ["D-199 part 2 held-out check, the model on each source's held-out reference clips (amendment 1)"]
    for s in SOURCES:
        f = fits[s]
        data = {e: _split(_load(out, e, s), s, True) for e in ENGINES}
        sh = _combined_shape(data)
        d_sh = np.abs(sh - d198.model_shape_db(*f["shape"]))
        c1 = bool(np.nanmax(d_sh[CHECK_BANDS]) <= 3.0)
        rs, dp = [], []
        for e in ENGINES:
            for r in data[e]:
                x = np.r_[1.0, _terms(s, r)]
                fl = float(np.clip(np.dot(f["floor"], x), 0.0, 0.99))
                k = float(max(np.dot(f["k"], x), 0.1))
                m = timing_profile(model_flow(s, r), fl, k)
                t = np.asarray(r["timing"], float)
                rs.append(float(np.corrcoef(m, t)[0, 1]))
                dp.append(_circ(_peak_phase(m), _peak_phase(t)))
        c2 = bool(np.median(rs) >= 0.9 and np.median(dp) <= 0.05)
        resid = np.array([r["level"] + offsets[e]["offset_db"] - _law_predict(f["level"], s, r) for e in ENGINES for r in data[e]])
        sd_t = f["level"]["sd"]
        c3 = bool(abs(np.median(resid)) <= 3.0 and abs(resid.std(ddof=1) - sd_t) <= 0.3 * sd_t)
        res[s] = {"shape": c1, "timing": c2, "level_law": c3, "shape_max_db": float(np.nanmax(d_sh[CHECK_BANDS])),
                  "timing_r_median": float(np.median(rs)), "peak_dist_median": float(np.median(dp)),
                  "level_median": float(np.median(resid)), "level_sd": float(resid.std(ddof=1)), "sd_fit": sd_t}
        lines += ["", f"{s} (held out: KL {len(data['kl'])}, tube {len(data['tube'])})",
                  "    centre Hz " + " ".join(f"{c:6.0f}" for c in CENTRES),
                  "    held out  " + " ".join(f"{x:+6.1f}" for x in sh),
                  "    model     " + " ".join(f"{x:+6.1f}" for x in d198.model_shape_db(*f["shape"])),
                  f"  1. shape within 3 dB per band 300 Hz-6.3 kHz: max {res[s]['shape_max_db']:.2f} dB: {'PASS' if c1 else 'FAIL'}",
                  f"  2. timing per clip: median r {res[s]['timing_r_median']:.3f} (bar 0.9), median peak distance "
                  f"{res[s]['peak_dist_median']:.3f} (bar 0.05): {'PASS' if c2 else 'FAIL'}",
                  f"  3b. level law: median residual {res[s]['level_median']:+.2f} dB (bar 3), SD {res[s]['level_sd']:.2f} against "
                  f"{sd_t:.2f} (bar 30 %): {'PASS' if c3 else 'FAIL'}"]
    text = "\n".join(lines)
    print(text)
    (out / "check_model.txt").write_text(text + "\n", encoding="utf-8")
    (out / "check_model.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res

if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if cmd == "part1":
        part1(out)
    elif cmd == "part1-report":
        part1_report(out)
    elif cmd == "fit":
        fit(out)
    elif cmd == "check-model":
        check_model(out)
    else:
        raise SystemExit(f"unknown command {cmd}")
