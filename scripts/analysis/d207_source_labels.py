r"""D-207: how should a recovered source be read: which source basis gives an honest residue estimate (beta), and which
label treatment brings the recovered levels closest to the true source? See decisions.md D-207.

    python d207_source_labels.py bcscan OUT   (CPU: the body-cover scan of both parameter sets; 30 settings each)
    python d207_source_labels.py clips OUT    (CPU: cascade and tube clips, then body-cover clips, with their truths)
    python d207_source_labels.py track OUT    (GPU in short bursts: the stores' tracker on every clip)
    python d207_source_labels.py fit OUT      (CPU: the stores' source, the bases' fits and weights per frame)
    python d207_source_labels.py real OUT     (CPU: the same on D-202's real recordings, with the shuffle null)
    python d207_source_labels.py report OUT   (the rule -> OUT/d207.txt, d207.json)

Body-cover steps import the synth repo's unmerged branch `d180-bodycover` from its worktree (BC_WORKTREE), in their
own processes only.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SEED = int(os.environ.get("D207_SEED", 5207))  # registered: 5207 (smoke tests set another through the environment)
F0S = (110, 140, 180, 220, 250, 280, 320, 360, 420, 500)  # D-205's grid
N_VOWELS = int(os.environ.get("D207_N_VOWELS", 20))
FAMILIES = ("lf", "chi")
ENGINES = ("K", "U", "C")  # cascade, tube uncoupled, tube coupled
CONDS = ("clean", "variation")
L_RANGE = (13.0, 18.0)
RD_RANGE = (0.4, 2.5)
RA_RANGE = (0.5, 3.0)
DUR = 0.6
FS, HOP = 16000, 160
EDGE = 5  # frames dropped at each end (50 ms)
TRACKER = "runs/teacher_v2_d16k/ckpt_last.pt"  # the stores' tracker (index "teacher", sha256 bd90516ef923d592)
F_MAX = 4000.0
N_H = 40
RESIDUAL_MAX = 0.01  # D-193: coupled renders oscillating at Nyquist are dropped with their pair
F0_TOL = 0.05
RA_FACTORS = tuple(sorted(set(np.round([2.0 ** (j / 3) for j in range(-3, 5)] + [3.0], 6))))  # nine, 1.0 among them
BASES = ("S0", "S1", "S2")
TREATS = ("T0", "T1", "T2", "T3")
N_BOOT = 2000
BETA_MIN_GAIN, NULL_POINTS, PRES_MAX = 0.03, 0.02, 0.5  # amendment 1: no absolute null cap
NULL_BETA = 0.1
NULL_GAP, NULL_SEP = 100, 0.15  # D-161's shuffle: 1 s, F1 or F2 15 % different
SPREAD_MIN_FRAMES = 20
REAL_MAX_FRAMES = 150

# body-cover (D-183's glottis; Titze & Story 2002's two parameter sets)
BC_WORKTREE = os.environ.get("BC_WORKTREE", "C:/github/voice-analyser-synth-bodycover")
BC_SETS = {"M": dict(L0=1.6, T0=0.30, D_MUC=0.2, D_LIG=0.2, D_MUS=0.4),
           "F": dict(L0=1.0, T0=0.20, D_MUC=0.15, D_LIG=0.15, D_MUS=0.3)}
BC_SCAN_L = {"M": 17.46, "F": 14.5}
BC_LENGTHS = {"M": (16.5, 17.5), "F": (14.0, 15.0)}
BC_VOWELS = ("A", "i", "u")
BC_A_CT = (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9)
BC_A_TA = (0.05, 0.2, 0.5, 0.8, 0.95)
BC_A_LC = (0.458, 0.49)
BC_P = (0.4, 0.5, 0.6, 0.8, 1.0, 1.4, 2.0)
BC_N = int(os.environ.get("D207_BC_N", 30))
BC_DUR, BC_START = 1.0, 0.3
WORKERS = int(os.environ.get("D207_WORKERS", "12"))


# ---------------------------------------------------------------- body-cover (worktree processes only)

def _bc_init():
    sys.path.insert(0, BC_WORKTREE)
    sys.path.insert(0, str(HERE))
    import voice_analyser_synth
    assert "bodycover" in voice_analyser_synth.__file__, voice_analyser_synth.__file__


def _bc_render(set_name, a_ct, a_ta, a_lc, p_kpa, vowel, length_cm, dur):
    import d180_bodycover as d0
    from voice_analyser_synth.synth import bodycover as bc
    from voice_analyser_synth.synth import branches, kl, tube
    for k, v in BC_SETS[set_name].items():
        setattr(bc, k, v)
    shape = tube.build_shape(*tube.STORY_VOWELS[vowel], length_cm, area_scale=(length_cm / tube.STORY_LENGTH_CM) ** 2)
    sub = branches.subglottal(length_cm, kl.section_length())
    n = int(dur * kl.FS)
    r = bc.render([shape] * (n // kl.HOP + 2), bc.rules(a_ct, a_ta, a_lc), d0.lung(p_kpa, n), n, subglottal=sub)
    fs_in = kl.FS * kl.OVERSAMPLE
    ok, _ = d0.oscillates(r["area"], fs_in)
    z = d0.cycles(r["area"], fs_in, BC_START)
    f0 = float(fs_in / np.median(np.diff(z))) if len(z) > 3 else np.nan
    return r, ok, f0


def _bc_scan_one(s):
    set_name, a_ct, a_ta, a_lc, p = s
    _, ok, f0 = _bc_render(set_name, a_ct, a_ta, a_lc, p, "A", BC_SCAN_L[set_name], 1.0)
    return dict(set=set_name, a_ct=a_ct, a_ta=a_ta, a_lc=a_lc, p_kpa=p, oscillates=ok, f0=f0)


def cmd_bcscan(out: Path):
    p = out / "bc_settings.json"
    if p.exists():
        return
    jobs = [(s, c, t, l, pp) for s in BC_SETS for c in BC_A_CT for t in BC_A_TA for l in BC_A_LC for pp in BC_P]
    with ProcessPoolExecutor(WORKERS, initializer=_bc_init) as ex:
        rows = list(ex.map(_bc_scan_one, jobs, chunksize=4))
    picks = {}
    for s in BC_SETS:
        osc = sorted([r for r in rows if r["set"] == s and r["oscillates"] and np.isfinite(r["f0"])], key=lambda r: r["f0"])
        f = np.array([r["f0"] for r in osc])
        chosen = []
        for q in np.linspace(0, 1, BC_N):  # nearest to evenly spaced f0 quantiles, each setting once
            target = np.quantile(f, q)
            for i in np.argsort(np.abs(f - target)):
                if int(i) not in chosen:
                    chosen.append(int(i))
                    break
        picks[s] = [osc[i] for i in sorted(chosen)]
    p.write_text(json.dumps({"scan": rows, "picks": picks}, indent=1), encoding="utf-8")
    for s in BC_SETS:
        n_osc = sum(r["oscillates"] for r in rows if r["set"] == s)
        f = [r["f0"] for r in picks[s]]
        print(f"bcscan {s}: {n_osc}/{len(jobs) // 2} oscillate; picks f0 {min(f):.0f}-{max(f):.0f} Hz", flush=True)


def _bc_clip(args):
    set_name, si, setting, li, vowel, out = args
    name = f"bc{set_name}_{si:02d}_{li}_{vowel}"
    dst = out / "clips" / f"{name}.npz"
    if dst.exists() or (out / "clips" / f"{name}.dropped").exists():
        return
    L = BC_LENGTHS[set_name][li]
    r, ok, f0 = _bc_render(set_name, setting["a_ct"], setting["a_ta"], setting["a_lc"], setting["p_kpa"], vowel, L, BC_DUR)
    if not ok or not np.isfinite(f0):
        (out / "clips" / f"{name}.dropped").write_text("no oscillation\n", encoding="utf-8")
        return
    ug = np.asarray(r["ug"], float)
    np.savez(dst, audio=np.asarray(r["audio"], float), truth=np.diff(ug, prepend=ug[0]), f0=f0, L=L, engine="B",
             family=f"bc{set_name}", cond="natural", unit=f"bc{set_name}_{si}_{vowel}_{li}", start=BC_START,
             a_ct=setting["a_ct"], a_ta=setting["a_ta"], a_lc=setting["a_lc"], p_kpa=setting["p_kpa"])


# ---------------------------------------------------------------- cascade and tube

def _draw(fi, vi):
    """The vowel (shared by engines, families and conditions) and both families' source draws."""
    from voice_analyser_synth.synth import glottal, tube
    import d202_resynth_source as d2
    g = np.random.default_rng([SEED, fi, vi])
    L = float(g.uniform(*L_RANGE))
    for _ in range(100):
        q1, q2 = g.uniform(*tube.Q1_RANGE), g.uniform(*tube.Q2_RANGE)
        if tube.vowel_areas(q1, q2).min() >= 0.1:
            break
    gs = np.random.default_rng([SEED, fi, vi, 7])
    for _ in range(50):
        rd = float(np.exp(gs.uniform(*np.log(RD_RANGE))))
        ra = float(np.exp(gs.uniform(*np.log(RA_RANGE))))
        if glottal.lf_offline_valid([rd], ra, 1.0, 1.0):
            break
    else:
        ra = 1.0
    ti, bi = int(gs.integers(len(d2.TENSION))), int(gs.integers(len(d2.BREATH)))
    return dict(L=L, q1=float(q1), q2=float(q2), rd=rd, ra=ra, ti=ti, bi=bi)


def _traj(f0, c, rd, ra=None, coefs=None, te=None, pf=None, pb=None):
    from voice_analyser_synth.synth.voice import Trajectories
    e = np.zeros((c, 0))
    return Trajectories(np.full(c, float(f0)), np.full(c, float(rd)), np.ones(c), np.zeros(c), np.zeros(c),
                        e if pf is None else pf, e if pb is None else pb, e, e, ra_factor=ra, source_coefs=coefs,
                        source_te=te)


def _kt_clips(args):
    """One (f0, vowel, family, condition): the cascade, the tube uncoupled and coupled; each with its truth."""
    fi, vi, fam, cond, out, grid_d = args
    names = {e: f"{e}_{fam}_{cond}_{fi}_{vi:02d}" for e in ENGINES}
    if all((out / "clips" / f"{n}.npz").exists() or (out / "clips" / f"{n}.dropped").exists() for n in names.values()):
        return
    import d059_realness as d9
    import d202_resynth_source as d2
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth import tube
    from voice_analyser_synth.synth.chimera_source import CM_H2O, ChimeraSource
    from voice_analyser_synth.synth.kl_set import chimera_body_scale
    from voice_analyser_synth.synth.voice import CTRL, synthesize
    cfg2 = d9.synth_config()
    dr = _draw(fi, vi)
    f0, L = float(F0S[fi]), dr["L"]
    shape = tube.build_shape(dr["q1"], dr["q2"], L, area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
    pf, pb = tube.poles(shape)
    keep = np.isfinite(pf) & (pf < 7600)
    pf, pb = pf[keep], pb[keep]
    c = int(DUR * FS / CTRL) + 1
    ci = CONDS.index(cond)
    gs = np.random.default_rng([SEED, fi, vi, FAMILIES.index(fam), ci, 1])
    var = cond == "variation"
    jit = float(gs.uniform(*cfg2.jitter)) if var else 0.0
    shim = float(gs.uniform(*cfg2.shimmer_db)) if var else 0.0
    hnr = float(gs.uniform(*cfg2.hnr_db)) if var else None
    seed2 = [SEED, fi, vi, FAMILIES.index(fam), ci, 2]
    li = int(np.argmin(np.abs(d2.L_BINS - L)))
    meta = dict(f0=f0, L=L, q1=dr["q1"], q2=dr["q2"], family=fam, cond=cond, unit=f"v{fi}_{vi}", start=0.0,
                rd=dr["rd"] if fam == "lf" else np.nan, ra=dr["ra"] if fam == "lf" else np.nan,
                tension=float(d2.TENSION[dr["ti"]]) if fam == "chi" else np.nan,
                breath=float(d2.BREATH[dr["bi"]]) if fam == "chi" else np.nan, jitter=jit, shimmer=shim,
                hnr=np.nan if hnr is None else hnr)
    # the cascade: the shape's own poles; the truth is the pole-free render with the same draws (D-205's)
    if fam == "lf":
        kw_src = dict(rd=dr["rd"], ra=dr["ra"])
    else:
        kw_src = dict(rd=1.0, coefs=np.repeat(grid_d["coefs"][li, dr["ti"], dr["bi"]][None], c, 0),
                      te=np.full(c, grid_d["oq"][li, dr["ti"], dr["bi"]]))
    kw = dict(jitter=jit, shimmer_db=shim, hnr_db=hnr, asp_tilt_db_oct=cfg2.asp_tilt_db_oct)
    comps = synthesize(_traj(f0, c, pf=np.tile(pf, (c, 1)), pb=np.tile(pb, (c, 1)), **kw_src), np.random.default_rng(seed2), **kw)
    src = synthesize(_traj(f0, c, **kw_src), np.random.default_rng(seed2), **kw)["voiced"]
    n = int(DUR * FS)
    out_k = dict(audio=comps["total"][:n], truth=src[:n])
    # the tube: D-202's nominal glottis for the length; LF's area pulse off the line in Ra, or CHIMERA's area track
    g = d2.nominal_glottis(L)
    resp = isrc.tract_responses(shape, FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
    tubes = {}
    for e, coupled in (("U", False), ("C", True)):
        seen = {}
        orig_render, orig_area = isrc.render, isrc.glottal_area_track

        def render_wrap(*a, **k):
            r = orig_render(*a, **k)
            seen["flow"] = np.asarray(r["flow"], float)
            return r

        def area_wrap(*a, **k):
            s = orig_area(*a, **k)
            seen["shimmer"] = np.asarray(s["shimmer"], float)
            return s
        chim = None
        if fam == "chi":
            cs = ChimeraSource.from_voice(g.pressure / CM_H2O, breathiness=float(d2.BREATH[dr["bi"]]),
                                          tension=float(d2.TENSION[dr["ti"]]), body_scale=chimera_body_scale(L))
            chim = {"src": cs if var else cs.steady(), "seed": int(np.random.default_rng(seed2 + [3]).integers(2**31 - 1))}
        isrc.render, isrc.glottal_area_track = render_wrap, area_wrap
        try:
            co = isrc.synthesize(_traj(f0, c, dr["rd"] if fam == "lf" else 1.0), [resp], np.zeros(c, np.int64), np.zeros(c), g,
                                 None, np.random.default_rng(seed2), jitter=jit, shimmer_db=shim, hnr_db=hnr,
                                 coupled=coupled, closure=1.0, ret=False, asp_tilt_db_oct=cfg2.asp_tilt_db_oct,
                                 chimera=chim, lf_factors=(dr["ra"], 1.0, 1.0) if fam == "lf" else None)
        finally:
            isrc.render, isrc.glottal_area_track = orig_render, orig_area
        flow = seen["flow"]
        sh = seen["shimmer"][: len(flow)] if fam == "lf" else np.ones(len(flow))
        tubes[e] = dict(audio=np.asarray(co["total"], float)[:n], truth=(np.diff(flow, prepend=flow[0]) * sh)[:n])
    resid = float(isrc.residual_oscillation(tubes["C"]["audio"], tubes["U"]["audio"]))
    for e, d in (("K", out_k), ("U", tubes["U"]), ("C", tubes["C"])):
        if e != "K" and resid > RESIDUAL_MAX:
            (out / "clips" / f"{names[e]}.dropped").write_text(f"residual {resid:.4f}\n", encoding="utf-8")
            continue
        np.savez(out / "clips" / f"{names[e]}.npz", audio=d["audio"], truth=d["truth"], engine=e, residual=resid, **meta)


def cmd_clips(out: Path):
    (out / "clips").mkdir(parents=True, exist_ok=True)
    grid_d = dict(np.load("cache/d202/chimera_grid.npz"))
    jobs = [(fi, vi, fam, cond, out, grid_d) for fi in range(len(F0S)) for vi in range(N_VOWELS) for fam in FAMILIES
            for cond in CONDS]
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_kt_clips, jobs, chunksize=2))
    st = json.loads((out / "bc_settings.json").read_text(encoding="utf-8"))
    bjobs = [(s, si, st["picks"][s][si], li, v, out) for s in BC_SETS for si in range(len(st["picks"][s]))
             for li in range(2) for v in BC_VOWELS]
    with ProcessPoolExecutor(WORKERS, initializer=_bc_init) as ex:
        list(ex.map(_bc_clip, bjobs, chunksize=2))
    n_ok = len(list((out / "clips").glob("*.npz")))
    drops = sorted(p.stem for p in (out / "clips").glob("*.dropped"))
    print(f"clips: {n_ok} kept, {len(drops)} dropped", flush=True)


# ---------------------------------------------------------------- the stores' tracker

def cmd_track(out: Path):
    import torch
    from vocal_analysis.device import setup_device
    from vocal_analysis.models.infer import analyse, load_teacher
    from vocal_analysis.resynth.corpus import ANALYSIS_KEYS
    ad = out / "analysis"
    ad.mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted((out / "clips").glob("*.npz")) if not (ad / p.name).exists()]
    if not todo:
        return
    dev = setup_device()
    model, _ = load_teacher(TRACKER, dev)
    for k, p in enumerate(todo, 1):
        x = np.load(p)["audio"]
        n = len(x) // HOP + 1
        xp = np.pad(x, (0, FS - len(x) % FS if len(x) % FS else 0)).astype(np.float32)  # whole seconds (MIOpen)
        res = analyse(model, xp, dev)
        np.savez(ad / p.name, **{key: np.asarray(res[key])[:n] for key in ANALYSIS_KEYS})
        if k % 250 == 0:
            print(f"track {k}/{len(todo)}", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- bases, weights, fits

_TABLES: dict = {}


def tables(grid_d):
    """Candidate shapes (dB, re H1, 40 harmonics): S0 = LF over _RD_FIT; S1 = S0 plus the other Ra factors;
    CHIMERA per length bin."""
    if "s1" not in _TABLES:
        from voice_analyser_synth.resynth.render import _RD_FIT
        from voice_analyser_synth.synth.glottal import source_h_db
        s0 = source_h_db(_RD_FIT, N_H)
        rest = [source_h_db(_RD_FIT, N_H, ra_factor=f) for f in RA_FACTORS if abs(f - 1.0) > 1e-9]
        s1 = np.concatenate([s0] + rest)
        chi = 20 * np.log10(np.abs(grid_d["coefs"][:, :, :, :N_H]) + 1e-300).reshape(len(grid_d["L"]), -1, N_H)
        _TABLES.update(s0=s0 - s0[:, :1], s1=s1 - s1[:, :1], chi=chi - chi[:, :, :1], L=np.asarray(grid_d["L"], float))
    return _TABLES


def tract_db(fk, formants_row, f0):
    """The tracked tract's response (dB) at the harmonic frequencies, as `source_qc`."""
    from voice_analyser_synth.backend.corrections import upper_poles
    from voice_analyser_synth.synth import filters
    from voice_analyser_synth.synth.tract import bandwidth_prior
    fr = np.asarray(formants_row, float)[None, :]
    fn = np.concatenate([fr, upper_poles(fr, FS)], 1)[0]
    fn = fn[np.isfinite(fn)]
    return 20 * np.log10(np.abs(filters.response(fk, fn[None, :], bandwidth_prior(fn, f0)[None, :], FS)))


def _best(d, cands, A):
    """Least squares of d - candidate on A's columns, every candidate; (err, coefs) of the best."""
    D = d[None, :] - cands
    P = np.linalg.pinv(A)
    coef = D @ P.T
    err = np.mean((D - coef @ A.T) ** 2, axis=1)
    i = int(np.argmin(err))
    return float(err[i]), coef[i], i


def fit_frame(d, ok, g, k, L_app, tb, with_tract=True):
    """d: levels re H1 (40), ok: harmonics used; g: tract dB at the harmonics (40). Returns per basis (err, beta) and
    S2's pick (1 = CHIMERA)."""
    kk = k[ok]
    cols = [np.ones(ok.sum()), np.log2(kk)] + ([g[ok]] if with_tract else [])
    A = np.stack(cols, 1)
    li = int(np.argmin(np.abs(tb["L"] - (L_app if np.isfinite(L_app) else 15.0))))
    e0, c0, _ = _best(d[ok], tb["s0"][:, ok], A)
    e1, c1, _ = _best(d[ok], tb["s1"][:, ok], A)
    ec, cc, _ = _best(d[ok], tb["chi"][li][:, ok], A)
    pick = int(ec < e1)  # equal parameter counts: BIC picks the lower error
    b = (lambda c: float(c[2]) if with_tract else np.nan)
    return {"err": np.array([e0, e1, min(e1, ec)]), "beta": np.array([b(c0), b(c1), b(cc) if pick else b(c1)]), "pick": pick}


def hnr_weights(x, frames, f0s, k):
    """w_N per frame and harmonic: harmonic power against the mean inter-harmonic power within half a harmonic either side."""
    n = 2048
    win = np.hanning(n)
    fr = np.fft.rfftfreq(n, 1 / FS)
    xp = np.pad(np.asarray(x, float), (n // 2, n // 2))
    out = np.full((len(frames), len(k)), np.nan)
    for j, (i, f) in enumerate(zip(frames, f0s)):
        s = np.abs(np.fft.rfft(xp[i * HOP:i * HOP + n] * win)) ** 2
        frac = (fr / f) % 1.0
        inter = (frac > 0.25) & (frac < 0.75)
        for m, kk in enumerate(k):
            fk = kk * f
            if fk >= F_MAX:
                break
            ph = s[int(round(fk / fr[1]))]
            band = inter & (np.abs(fr - fk) <= f)
            pn = s[band].mean() if band.any() else np.nan
            out[j, m] = 10 * np.log10(ph / pn) if pn > 0 and ph > 0 else np.nan
    return np.clip((out - 3.0) / 12.0, 0.1, 1.0)


def formant_weights(fk, formants_row, f0):
    from voice_analyser_synth.synth.tract import bandwidth_prior
    F = np.asarray(formants_row[:4], float)
    F = F[np.isfinite(F)]
    if len(F) == 0:
        return np.ones(len(fk))
    B = bandwidth_prior(F, f0)
    z = np.exp(-0.5 * ((fk[:, None] - F[None, :]) / B[None, :]) ** 2).max(1)
    return 1.0 - 0.75 * z


def read_frames(x, frames, f0s, tracks, L_app, tb, with_null=None):
    """Per frame: levels re H1 (40), ok, tract dB (40), weights (40), each basis' beta and error, S2's pick; and the
    span fit (S2 without tract). with_null: donor tracks per frame (None: none)."""
    from voice_analyser_synth.backend.harmonics import harmonic_amplitudes
    k = np.arange(1, N_H + 1)
    h = harmonic_amplitudes(x, FS, frames * HOP / FS, f0s, k_max=N_H)
    wn = hnr_weights(x, frames, f0s, k)
    nF = len(frames)
    res = {key: np.full((nF, N_H), np.nan) for key in ("d", "g", "w")}
    res["ok"] = np.zeros((nF, N_H), bool)
    for key in ("beta", "err", "beta_null"):
        res[key] = np.full((nF, 3), np.nan)
    res["pick"] = np.full(nF, -1)
    res["span"] = np.full(nF, np.nan)
    for j in range(nF):
        f0 = f0s[j]
        d = h[j] - h[j, 0]
        ok = np.isfinite(d) & (k * f0 < F_MAX) & (k >= 2) & np.isfinite(h[j, 0])
        if ok.sum() < 3 or not np.all(np.isfinite(tracks[j, :4])):
            continue
        fk = k * f0
        g = np.full(N_H, np.nan)
        g[ok] = tract_db(fk[ok], tracks[j], f0)
        r = fit_frame(d, ok, g, k, L_app, tb)
        rs = fit_frame(d, ok, g, k, L_app, tb, with_tract=False)
        w = np.full(N_H, np.nan)
        w[ok] = formant_weights(fk[ok], tracks[j], f0) * np.nan_to_num(wn[j, ok], nan=1.0)
        res["d"][j], res["ok"][j], res["g"][j], res["w"][j] = d, ok, g, w
        res["beta"][j], res["err"][j], res["pick"][j] = r["beta"], r["err"], r["pick"]
        res["span"][j] = float(np.sqrt(rs["err"][2]))
        if with_null is not None and np.all(np.isfinite(with_null[j, :4])):
            gn = np.full(N_H, np.nan)
            gn[ok] = tract_db(fk[ok], with_null[j], f0)
            res["beta_null"][j] = fit_frame(d, ok, gn, k, L_app, tb)["beta"]
    return res


def _fit_one(args):
    p, out, grid_d = args
    dst = out / "fits" / p.name
    if dst.exists():
        return
    import d202_resynth_source as d2
    from voice_analyser_synth.resynth.render import ResynthConfig, source_from_audio
    tb = tables(grid_d)
    z = dict(np.load(p))
    with np.load(out / "analysis" / p.name) as zz:
        an = {key: zz[key] for key in zz.files}
    x, truth, f0_true = z["audio"], z["truth"], float(z["f0"])
    n = len(x) // HOP + 1
    an = {key: np.asarray(v)[:n] for key, v in an.items()}
    s = source_from_audio(x, an, ResynthConfig())
    first = max(EDGE, int(float(z["start"]) * FS / HOP))
    fr = np.arange(first, n - EDGE)
    f0t = s["f0"][fr]
    keep = s["voiced"][fr] & np.isfinite(f0t) & (np.abs(f0t / f0_true - 1) <= F0_TOL)
    fr, f0t = fr[keep], f0t[keep]
    if len(fr) < 3:
        np.savez(dst, n_frames=0)
        return
    tr = s["tracks"][fr]
    Lapp = d2.apparent_length(np.nanmedian(tr[:, :4], 0))
    rec = read_frames(s["source"], fr, f0t, tr, Lapp, tb)
    tru = read_frames(truth, fr, np.full(len(fr), f0_true), tr, Lapp, tb)
    meta = {key: z[key] for key in z if key not in ("audio", "truth")}
    np.savez(dst, n_frames=len(fr), frames=fr, L_app=Lapp, **{f"rec_{key}": v for key, v in rec.items()},
             **{f"true_{key}": v for key, v in tru.items()}, **meta)


def cmd_fit(out: Path):
    (out / "fits").mkdir(parents=True, exist_ok=True)
    grid_d = dict(np.load("cache/d202/chimera_grid.npz"))
    jobs = [(p, out, grid_d) for p in sorted((out / "clips").glob("*.npz"))]
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, _ in enumerate(ex.map(_fit_one, jobs, chunksize=4), 1):
            if k % 500 == 0:
                print(f"fit {k}/{len(jobs)}", flush=True)


# ---------------------------------------------------------------- real voices

def _null_donors(rec, pos, f12, rng):
    """D-161's shuffle (`d161_residue._null`): another voiced frame of the same speaker, in another recording or at
    least NULL_GAP frames away, F1 or F2 more than NULL_SEP different; -1 if none in 20 draws."""
    n = len(rec)
    cand = np.flatnonzero(np.all(np.isfinite(f12), 1))
    donor = np.full(n, -1)
    if len(cand) < 2:
        return donor
    for i in cand:
        for _ in range(20):
            j = cand[rng.integers(len(cand))]
            if (rec[j] != rec[i] or abs(pos[j] - pos[i]) >= NULL_GAP) and np.any(np.abs(f12[j] / f12[i] - 1) > NULL_SEP):
                donor[i] = j
                break
    return donor


def _real_speaker(args):
    material, speaker, fis, out, grid_d, si = args
    dst = out / "real" / f"{material}_{si:04d}.npz"
    if dst.exists():
        return
    import d202_resynth_source as d2
    import d204_piriform as d4
    from voice_analyser_synth.resynth.audio import _analysis_name, load_audio
    from voice_analyser_synth.resynth.render import source_from_audio
    tb = tables(grid_d)
    ix, cfg, root, adir = d2._store(material)
    per = []
    for fi in fis:
        path = ix["files"][fi]
        x = load_audio(root / path)
        with np.load(adir / _analysis_name(path)) as zz:
            an = {k: zz[k] for k in zz.files}
        n = min(len(x) // HOP + 1, len(an["f0"]))
        an = {k: np.asarray(v)[:n] for k, v in an.items()}
        s = source_from_audio(x[: (n - 1) * HOP + 1] if len(x) > (n - 1) * HOP + 1 else x, an, cfg)
        f0 = s["f0"]
        v = s["voiced"] & s["sonorant"] & np.isfinite(f0) & (f0 > 0) & np.all(np.isfinite(s["tracks"][:, :4]), 1)
        fr = np.flatnonzero(v)
        if len(fr) > REAL_MAX_FRAMES:
            fr = fr[np.linspace(0, len(fr) - 1, REAL_MAX_FRAMES).round().astype(int)]
        if len(fr) == 0:
            continue
        lab = d4.frame_labels(material, path, n, Path("cache/d204/align"))
        per.append(dict(fi=fi, src=s["source"], fr=fr, f0=f0[fr], tr=s["tracks"][fr], lab=lab[fr]))
    if not per:
        np.savez(dst, n_frames=0)
        return
    rec = np.concatenate([np.full(len(p["fr"]), p["fi"]) for p in per])
    pos = np.concatenate([p["fr"] for p in per])
    tr_all = np.concatenate([p["tr"] for p in per])
    donors = _null_donors(rec, pos, tr_all[:, :2], np.random.default_rng([SEED, 9, si, len(material)]))
    Lapp = d2.apparent_length(np.nanmedian(tr_all[:, :4], 0))
    parts, o = [], 0
    for p in per:
        m = len(p["fr"])
        dn = donors[o:o + m]
        nt = np.where((dn >= 0)[:, None], tr_all[np.maximum(dn, 0)], np.nan)
        parts.append(read_frames(p["src"], p["fr"], p["f0"], p["tr"], Lapp, tb, with_null=nt))
        o += m
    res = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    np.savez(dst, n_frames=len(rec), material=material, speaker_index=si, rec=rec, pos=pos,
             f0=np.concatenate([p["f0"] for p in per]), vowel=np.concatenate([p["lab"] for p in per]), L_app=Lapp, **res)


def cmd_real(out: Path):
    import d202_resynth_source as d2
    import d204_piriform as d4
    (out / "real").mkdir(parents=True, exist_ok=True)
    grid_d = dict(np.load("cache/d202/chimera_grid.npz"))
    jobs = []
    for m in d2.MATERIALS:
        ix, *_ = d2._store(m)
        by = {}
        for fi in d2.picks(m):
            by.setdefault(d4.speaker_of(m, ix["files"][fi]), []).append(fi)
        for si, spk in enumerate(sorted(by)):
            jobs.append((m, spk, by[spk], out, grid_d, si))
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_real_speaker, jobs, chunksize=1))
    print(f"real: {len(jobs)} speakers", flush=True)


# ---------------------------------------------------------------- measures and the rule

def _label_err(d, ok, d_true, ok_true, beta, g, w, treat):
    """Per frame: (weighted) RMS of treated minus true levels, each frame's (weighted) mean removed; median over frames."""
    errs = []
    for j in range(len(d)):
        m = ok[j] & ok_true[j]
        if m.sum() < 3 or not np.isfinite(beta[j]) and treat in ("T2", "T3"):
            continue
        lv = d[j, m] - (beta[j] * g[j, m] if treat in ("T2", "T3") else 0.0)
        e = lv - d_true[j, m]
        ww = w[j, m] if treat in ("T1", "T3") else np.ones(m.sum())
        ww = np.nan_to_num(ww, nan=1.0)
        e = e - np.sum(ww * e) / np.sum(ww)
        errs.append(float(np.sqrt(np.sum(ww * e ** 2) / np.sum(ww))))
    return float(np.median(errs)) if errs else np.nan


def clip_measures(z):
    """Per clip: false |beta| per basis, label error and preservation per basis x treatment, span error, picks."""
    out = {"false_beta": [float(np.nanmedian(np.abs(z["true_beta"][:, b]))) for b in range(3)],
           "span": float(np.nanmedian(z["true_span"])),
           "pick_true": float(np.mean(z["true_pick"][z["true_pick"] >= 0] == 1)) if np.any(z["true_pick"] >= 0) else np.nan,
           "pick_rec": float(np.mean(z["rec_pick"][z["rec_pick"] >= 0] == 1)) if np.any(z["rec_pick"] >= 0) else np.nan,
           "rec_beta": [float(np.nanmedian(z["rec_beta"][:, b])) for b in range(3)],
           "w_mean": float(np.nanmean(np.where(z["rec_ok"], z["rec_w"], np.nan))),
           "w_low": float(np.nanmean(np.where(z["rec_ok"], z["rec_w"] < 0.5, np.nan)))}
    le, pc = np.full((3, 4), np.nan), np.full((3, 4), np.nan)
    for b in range(3):
        for t, tr in enumerate(TREATS):
            le[b, t] = _label_err(z["rec_d"], z["rec_ok"], z["true_d"], z["true_ok"], z["rec_beta"][:, b], z["rec_g"],
                                  z["rec_w"], tr)
            pc[b, t] = _label_err(z["true_d"], z["true_ok"], z["true_d"], z["true_ok"], z["true_beta"][:, b], z["true_g"],
                                  z["true_w"], tr)
    # T1's down-weighted harmonics alone (T0's error there), reported
    low = z["rec_ok"] & z["true_ok"] & (np.nan_to_num(z["rec_w"], nan=1.0) < 0.5)
    e_low = []
    for j in range(len(low)):
        m = z["rec_ok"][j] & z["true_ok"][j]
        if m.sum() >= 3 and low[j].any():
            e = z["rec_d"][j, m] - z["true_d"][j, m]
            e = e - e.mean()
            e_low.append(float(np.sqrt(np.mean(e[low[j][m]] ** 2))))
    out.update(label_err=le.tolist(), pres=pc.tolist(), err_low=float(np.median(e_low)) if e_low else np.nan)
    return out


def _clip_rows(out: Path):
    cache = out / "clip_rows.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    rows = []
    for p in sorted((out / "fits").glob("*.npz")):
        z = dict(np.load(p))
        if int(z["n_frames"]) == 0:
            rows.append({"name": p.stem, "n_frames": 0})
            continue
        r = {"name": p.stem, "n_frames": int(z["n_frames"]), "engine": str(z["engine"]), "family": str(z["family"]),
             "cond": str(z["cond"]), "unit": str(z["unit"]), "f0": float(z["f0"]), "L": float(z["L"]),
             "L_app": float(z["L_app"])}
        r.update(clip_measures(z))
        rows.append(r)
    cache.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def _boot_paired(rows, fa, fb, rng, n=N_BOOT):
    """Median of fa minus median of fb over rows, bootstrap over units: (point, lo, hi)."""
    units = sorted({r["unit"] for r in rows})
    by = {u: [r for r in rows if r["unit"] == u] for u in units}
    a = np.array([fa(r) for r in rows])
    b = np.array([fb(r) for r in rows])
    point = float(np.nanmedian(a) - np.nanmedian(b))
    ia = {u: [i for i, r in enumerate(rows) if r["unit"] == u] for u in units}
    bs = []
    for _ in range(n):
        pick = rng.integers(len(units), size=len(units))
        idx = np.concatenate([ia[units[i]] for i in pick])
        bs.append(np.nanmedian(a[idx]) - np.nanmedian(b[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    del by
    return point, float(lo), float(hi)


def _band(r):
    if r["engine"] == "B":
        return r["family"]
    return "110-180" if r["f0"] <= 180 else "220-280" if r["f0"] <= 280 else "320-500"


def _real(out: Path):
    parts = []
    for p in sorted((out / "real").glob("*.npz")):
        z = dict(np.load(p))
        if int(z["n_frames"]) > 0:
            parts.append(z)
    return parts


def real_null(parts):
    """Null rate per basis (pooled; and per material), frames with a donor."""
    res = {}
    for mat in ("all", "vocalset", "zeroth"):
        bn = [z["beta_null"] for z in parts if mat == "all" or str(z["material"]) == mat]
        bn = np.concatenate(bn) if bn else np.zeros((0, 3))
        has = np.all(np.isfinite(bn), 1)
        res[mat] = {"n": int(has.sum()), "rate": [float(np.mean(np.abs(bn[has, b]) >= NULL_BETA)) for b in range(3)]}
    return res


def _spread(z, b, treat):
    """Per speaker: across-vowel-group spread of the treated shape at harmonics 2-8 (frames below 500 Hz)."""
    k = slice(1, 8)
    ok = np.all(z["ok"][:, k], 1) & (z["f0"] < 500) & np.isin(z["vowel"], (1, 2, 3))
    if treat in ("T2", "T3"):
        ok &= np.isfinite(z["beta"][:, b])
    lv = z["d"][:, k] - (z["beta"][:, b, None] * z["g"][:, k] if treat in ("T2", "T3") else 0.0)
    w = np.nan_to_num(z["w"][:, k], nan=1.0) if treat in ("T1", "T3") else np.ones_like(lv)
    lv = lv - (np.sum(w * lv, 1) / np.sum(w, 1))[:, None]
    groups = []
    for v in (1, 2, 3):
        m = ok & (z["vowel"] == v)
        if m.sum() >= SPREAD_MIN_FRAMES:
            groups.append(np.sum(w[m] * lv[m], 0) / np.sum(w[m], 0))
    if len(groups) < 2:
        return np.nan
    return float(np.mean(np.std(np.array(groups), 0, ddof=1)))


def real_spread(parts, b, rng):
    """Per treatment and material: speakers' median spread difference against T0, speaker bootstrap interval."""
    res = {}
    for mat in ("vocalset", "zeroth"):
        zs = [z for z in parts if str(z["material"]) == mat]
        s = np.array([[_spread(z, b, t) for t in TREATS] for z in zs])
        s = s[np.all(np.isfinite(s), 1)] if len(s) else np.zeros((0, 4))
        res[mat] = {"n_speakers": int(len(s)), "median": np.median(s, 0).tolist() if len(s) else [np.nan] * 4}
        for t in range(1, 4):
            dd = s[:, t] - s[:, 0] if len(s) else np.zeros(0)
            if len(dd) < 3:
                res[mat][TREATS[t]] = [np.nan, np.nan, np.nan, False]
                continue
            bs = [np.median(dd[rng.integers(len(dd), size=len(dd))]) for _ in range(N_BOOT)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[mat][TREATS[t]] = [float(np.median(dd)), float(lo), float(hi), bool(np.median(dd) > 0 and lo > 0)]
    return res


def cmd_report(out: Path):
    rng = np.random.default_rng([SEED, 99])
    rows = [r for r in _clip_rows(out) if r["n_frames"] > 0]
    n_all = len(list((out / "clips").glob("*.npz"))) + len(list((out / "clips").glob("*.dropped")))
    parts = _real(out)
    # amendment 1: the threshold is the 95th percentile of S2's fit error (tract term included) on the real recovered
    # sources, per recording (median over its frames); the registered cascade percentile is reported beside it
    per_rec = []
    for z in parts:
        e = np.sqrt(z["err"][:, 2])
        for rc in np.unique(z["rec"]):
            m = (z["rec"] == rc) & np.isfinite(e)
            if m.sum() >= 5:
                per_rec.append(float(np.median(e[m])))
    thr = float(np.percentile(per_rec, 95))
    cal = [r["span"] for r in rows if r["engine"] == "K" and r["cond"] == "variation" and np.isfinite(r["span"])]
    thr_reg = float(np.percentile(cal, 95))
    for r in rows:
        r["in_span"] = bool(np.isfinite(r["span"]) and r["span"] <= thr)
    ins = [r for r in rows if r["in_span"]]
    L = [f"D-207 (seed {SEED}): {len(rows)} clips with frames of {n_all} rendered or dropped; span threshold "
         f"{thr:.2f} dB (amendment 1: real recordings' S2 fit error, 95th percentile of {len(per_rec)}); {len(ins)} in span. "
         f"The registered threshold (cascade with variation, 95th percentile) would be {thr_reg:.2f} dB, keeping "
         f"{sum(np.isfinite(r['span']) and r['span'] <= thr_reg for r in rows)}"]
    L.append("\nOut of span, by engine x family:")
    for e in ("K", "U", "C", "B"):
        for fam in sorted({r["family"] for r in rows if r["engine"] == e}):
            rs = [r for r in rows if r["engine"] == e and r["family"] == fam]
            L.append(f"  {e} {fam}: {sum(not r['in_span'] for r in rs)}/{len(rs)} out; median span error "
                     f"{np.nanmedian([r['span'] for r in rs]):.2f} dB")
    nul = real_null(parts)
    # rule 1
    fb = {b: np.nanmedian([r["false_beta"][i] for r in ins]) for i, b in enumerate(BASES)}
    L.append("\nRule 1 (basis): median false |beta| on the zero-residue control, clips in span")
    L.append("  " + ", ".join(f"{b} {fb[b]:.3f}" for b in BASES))
    L.append(f"  real-voice null rate (|beta| >= {NULL_BETA} against another frame's tract), pooled: " +
             ", ".join(f"{b} {100 * nul['all']['rate'][i]:.1f} %" for i, b in enumerate(BASES)) +
             f" (n {nul['all']['n']}); VocalSet " + ", ".join(f"{100 * x:.1f}" for x in nul["vocalset"]["rate"]) +
             "; Zeroth " + ", ".join(f"{100 * x:.1f}" for x in nul["zeroth"]["rate"]))
    chosen = "S0"
    res = {"threshold": thr, "n_in_span": len(ins), "n_rows": len(rows), "null": nul, "false_beta": fb}
    for i, b in ((2, "S2"), (1, "S1")):
        pt, lo, hi = _boot_paired(ins, lambda r: r["false_beta"][0], lambda r, i=i: r["false_beta"][i], rng)
        nr0, nri = nul["all"]["rate"][0], nul["all"]["rate"][i]
        ok = pt >= BETA_MIN_GAIN and lo > 0 and nri - nr0 <= NULL_POINTS
        L.append(f"  {b} vs S0: S0 - {b} = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]; null {100 * nri:.1f} % vs {100 * nr0:.1f} %"
                 f" -> {'passes' if ok else 'fails'}")
        res[f"rule1_{b}"] = [pt, lo, hi, nri, ok]
        if ok:
            chosen = b
            break
    bi = BASES.index(chosen)
    L.append(f"  -> basis {chosen}")
    # rule 2
    pool = [r for r in ins if (r["engine"] in ("K", "C") and r["cond"] == "variation") or r["engine"] == "B"]
    le = {t: float(np.nanmedian([r["label_err"][bi][ti] for r in pool])) for ti, t in enumerate(TREATS)}
    pc = {t: float(np.nanmedian([r["pres"][bi][ti] for r in pool])) for ti, t in enumerate(TREATS)}
    spread = real_spread(parts, bi, rng)
    L.append(f"\nRule 2 (treatment, basis {chosen}): pooled cascade + coupled tube with variation + body-cover, "
             f"{len(pool)} clips in span")
    for ti, t in enumerate(TREATS):
        rise = [spread[m][t][3] if t != "T0" else False for m in ("vocalset", "zeroth")]
        L.append(f"  {t}: label error {le[t]:.2f} dB, preservation cost {pc[t]:.2f} dB; real spread "
                 f"VocalSet {spread['vocalset']['median'][ti]:.2f}, Zeroth {spread['zeroth']['median'][ti]:.2f} dB"
                 + ("" if t == "T0" else " (vs T0: " + "; ".join(
                     f"{m} {spread[m][t][0]:+.2f} [{spread[m][t][1]:+.2f}, {spread[m][t][2]:+.2f}]" for m in ("vocalset", "zeroth"))
                     + (", rises" if any(rise) else "") + ")"))
    eligible = []
    for ti, t in enumerate(TREATS[1:], 1):
        if pc[t] > PRES_MAX or any(spread[m][t][3] for m in ("vocalset", "zeroth")):
            continue
        pt, lo, hi = _boot_paired(pool, lambda r, ti=ti: r["label_err"][bi][ti], lambda r: r["label_err"][bi][0], rng)
        L.append(f"  {t} - T0 = {pt:+.2f} [{lo:+.2f}, {hi:+.2f}] dB")
        if hi < 0:
            eligible.append((le[t], ti))
    if not eligible:
        pick = "T0"
        L.append("  -> no treatment beats T0 (rule 3): the labels stay as they are")
    else:
        best = min(eligible)[1]
        pick = TREATS[best]
        for ti in range(1, best):  # ties go to the less destructive
            if ti not in [e[1] for e in eligible]:
                continue
            pt, lo, hi = _boot_paired(pool, lambda r, ti=ti: r["label_err"][bi][ti], lambda r: r["label_err"][bi][best], rng)
            L.append(f"  {TREATS[ti]} - {TREATS[best]} = {pt:+.2f} [{lo:+.2f}, {hi:+.2f}] dB")
            if lo <= 0 <= hi:
                pick = TREATS[ti]
                break
        L.append(f"  -> treatment {pick}")
    res.update(basis=chosen, treatment=pick, label_err=le, pres=pc, spread=spread)
    # reported
    L.append("\nReported: by engine, family and condition (clips in span; basis " + chosen + "): label error T0/T1/T2/T3, "
             "false |beta| S0/S1/S2, S2 picks CHIMERA (truth / recovered), T1 weights below 0.5 and T0's error there")
    groups = sorted({(r["engine"], r["family"], r["cond"]) for r in rows})
    tab = {}
    for g in groups:
        rs = [r for r in ins if (r["engine"], r["family"], r["cond"]) == g]
        if not rs:
            continue
        m = lambda f: float(np.nanmedian([f(r) for r in rs]))
        line = (f"  {g[0]} {g[1]:<4} {g[2]:<9} n {len(rs):3d}: " + "/".join(f"{m(lambda r, t=t: r['label_err'][bi][t]):.2f}" for t in range(4))
                + "; " + "/".join(f"{m(lambda r, b=b: r['false_beta'][b]):.3f}" for b in range(3))
                + f"; {m(lambda r: r['pick_true']):.2f}/{m(lambda r: r['pick_rec']):.2f}; {m(lambda r: r['w_low']):.2f}, "
                f"{m(lambda r: r['err_low']):.1f} dB")
        L.append(line)
        tab["|".join(g)] = line
    L.append("\nReported: by f0 band (cascade and tube with variation, body-cover by set), label error T0/T1/T2/T3, false |beta| S0/S1/S2")
    for band in ("110-180", "220-280", "320-500", "bcM", "bcF"):
        rs = [r for r in ins if _band(r) == band and (r["engine"] == "B" or r["cond"] == "variation")]
        if rs:
            m = lambda f: float(np.nanmedian([f(r) for r in rs]))
            L.append(f"  {band:<8} n {len(rs):4d}: " + "/".join(f"{m(lambda r, t=t: r['label_err'][bi][t]):.2f}" for t in range(4))
                     + "; " + "/".join(f"{m(lambda r, b=b: r['false_beta'][b]):.3f}" for b in range(3)))
    oos = [r for r in rows if not r["in_span"]]
    if oos:
        m = lambda f: float(np.nanmedian([f(r) for r in oos]))
        L.append(f"\nReported: out-of-span clips ({len(oos)}): label error " + "/".join(
            f"{m(lambda r, t=t: r['label_err'][bi][t]):.2f}" for t in range(4)) + "; false |beta| " + "/".join(
            f"{m(lambda r, b=b: r['false_beta'][b]):.3f}" for b in range(3)))
    L.append("\nReported: real voices, median |beta| per basis (S0/S1/S2), S2 picks CHIMERA, by material and f0 band")
    for mat in ("vocalset", "zeroth"):
        zs = [z for z in parts if str(z["material"]) == mat]
        if not zs:
            continue
        beta = np.concatenate([z["beta"] for z in zs])
        f0 = np.concatenate([z["f0"] for z in zs])
        pk = np.concatenate([z["pick"] for z in zs])
        for lo, hi in ((0, 250), (250, 350), (350, 2000)):
            m = (f0 >= lo) & (f0 < hi) & np.all(np.isfinite(beta), 1)
            if m.sum() >= 20:
                L.append(f"  {mat} {lo}-{hi} Hz (n {m.sum()}): " + "/".join(f"{np.median(np.abs(beta[m, b])):.3f}" for b in range(3))
                         + f"; CHIMERA {np.mean(pk[m] == 1):.2f}")
    res["tables"] = tab
    txt = "\n".join(L) + "\n"
    (out / "d207.txt").write_text(txt, encoding="utf-8")
    (out / "d207.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(txt)


def main():
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    {"bcscan": cmd_bcscan, "clips": cmd_clips, "track": cmd_track, "fit": cmd_fit, "real": cmd_real,
     "report": cmd_report}[cmd](out)


if __name__ == "__main__":
    main()
