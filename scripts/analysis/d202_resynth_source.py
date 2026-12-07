r"""D-202: how much of resynthesis's realness is the real source, and how much the real contours? See decisions.md D-202.

    python d202_resynth_source.py grid OUT      (CPU: CHIMERA's steady combs over tension x breathiness, per length bin)
    python d202_resynth_source.py render OUT    (CPU: 200 recordings from each validation store; arms real, A, B, C, C_f0,
                                                 C_F; the per-clip source fits in OUT/fits.csv)
    python d202_resynth_source.py features OUT  (GPU in short bursts: Parakeet's and teacher v3's rows, D-196's rules)
    python d202_resynth_source.py score OUT     (GPU in short bursts, then CPU: D_p2, D_p, D_h2, D_h; the rules)

Arms (one recording's variant 0, the store's own perturbation; every arm cut, scaled and cross-faded alike):
    A     the store's pipeline (the recovered source through the perturbed tracks)
    B     a parametric source fitted per clip (LF on Fant's line or CHIMERA's steady pulse) on the tracker's f0
    C     B's source on a drawn f0 contour, through drawn formant tracks
    C_f0  drawn f0, real tracks;  C_F  real f0, drawn tracks  (reported halves of B - C)
    real  the recording itself, cut at the same points (ceiling, reported)
"""
from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SEED = int(os.environ.get("D202_SEED", 5202))  # registered: 5202 (smoke tests set another through the environment)
N_REC = int(os.environ.get("D202_N", 200))  # recordings per material
MATERIALS = {  # name: (store, audio root, analysis dir)
    "vocalset": ("data/resynth/vocalset_val_d16k", "data/vocalset", "data/resynth/analysis/vocalset/bd90516ef923d592"),
    "zeroth": ("data/resynth/zeroth_korean_val_d16k", "C:/github/datasets/zeroth_korean",
               "data/resynth/analysis/zeroth_korean/bd90516ef923d592"),
}
ARMS = ("real", "A", "B", "C", "C_f0", "C_F")
RD_GRID = np.round(np.arange(0.3, 2.7001, 0.05), 2)
TENSION = np.round(np.arange(0.1, 0.9001, 0.05), 2)
BREATH = np.round(np.arange(0.0, 0.6001, 0.05), 2)
L_BINS = np.arange(10.0, 20.01, 1.0)  # CHIMERA's grid per tract-length bin (cm)
FIT_F_MAX = 4000.0
FIT_MAX_FRAMES = 150
C_SOUND = 35000.0
CHANNEL_SEED = 5059  # D_h's channel draw, default_rng([5059, clip id]), as every set D-196 scored
P_CAP, H_CAP = 60, 60  # D-196 stage 1's per-file caps (Parakeet frames, teacher frames)
EDGE_S = 0.1  # B - C reported on Parakeet frames at least this far from a sonorant stretch's edge


# ---------------------------------------------------------------- CHIMERA's grid

def nominal_glottis(length_cm: float):
    """The middle of `coupling.sample_glottis`'s ranges for this tract length (the fit's glottis; no draw)."""
    from voice_analyser_synth.synth import coupling
    s = length_cm / coupling.REF_L_CM
    return coupling.Glottis(peak_area_cm2=float(np.sqrt(0.05 * 0.22)) * s * s, gap_offset=-0.1, length_cm=1.4 * s,
                            depth_cm=0.3 * s, pressure=7750.0, sub_scale=1.0 / s)


def _grid_one(args):
    li, ti, bi = args
    from voice_analyser_synth.synth import source_comb
    from voice_analyser_synth.synth.chimera_source import CM_H2O, ChimeraSource
    from voice_analyser_synth.synth.kl_set import chimera_body_scale
    L = float(L_BINS[li])
    g = nominal_glottis(L)
    src = ChimeraSource.from_voice(g.pressure / CM_H2O, breathiness=float(BREATH[bi]), tension=float(TENSION[ti]),
                                   body_scale=chimera_body_scale(L))
    area, oq = source_comb._chimera_area(src)
    return li, ti, bi, source_comb.comb_complex(area, g.pressure, g.depth_cm, g.length_cm, source_comb.CASCADE_K), oq


def grid(out: Path):
    """CHIMERA's steady comb (level 1, D-195's rule) at every (length bin, tension, breathiness): OUT/chimera_grid.npz."""
    p = out / "chimera_grid.npz"
    if p.exists():
        return
    from voice_analyser_synth.synth import source_comb
    from voice_analyser_synth.synth.kl_set import chimera_body_scale
    K = source_comb.CASCADE_K
    coefs = np.zeros((len(L_BINS), len(TENSION), len(BREATH), K), np.complex128)
    oq = np.zeros((len(L_BINS), len(TENSION), len(BREATH)))
    jobs = [(li, ti, bi) for li in range(len(L_BINS)) for ti in range(len(TENSION)) for bi in range(len(BREATH))]
    with ProcessPoolExecutor(int(os.environ.get("D202_WORKERS", "16"))) as ex:
        for n, (li, ti, bi, c, o) in enumerate(ex.map(_grid_one, jobs, chunksize=4), 1):
            coefs[li, ti, bi], oq[li, ti, bi] = c, o
            if n % 500 == 0:
                print(f"grid {n}/{len(jobs)}", flush=True)
    np.savez(p, coefs=coefs, oq=oq, L=L_BINS, tension=TENSION, breath=BREATH,
             body_scale=np.array([chimera_body_scale(float(L)) for L in L_BINS]))


# ---------------------------------------------------------------- per recording

def _store(material: str):
    from voice_analyser_synth.resynth.render import ResynthConfig
    from voice_analyser_synth.resynth.tracks import PerturbConfig
    store, root, adir = MATERIALS[material]
    ix = json.loads((Path(store) / "index.json").read_text(encoding="utf-8"))
    rc = dict(ix["resynth_config"])
    pc = {k: tuple(v) if isinstance(v, list) else v for k, v in rc.pop("perturb").items()}
    cfg = ResynthConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in rc.items()}, perturb=PerturbConfig(**pc))
    return ix, cfg, Path(root), Path(adir)


def picks(material: str) -> list[int]:
    ix, *_ = _store(material)
    mi = list(MATERIALS).index(material)
    return sorted(int(i) for i in np.random.default_rng([SEED, mi]).choice(len(ix["files"]), N_REC, replace=False))


def apparent_length(F: np.ndarray) -> float:
    """Tract length (cm) from median F1-F4 by the uniform tube's spacing: F_k = (k - 1/2) c / (2 L), least squares
    through the origin. Clipped to 10-20 cm."""
    k = np.arange(1, 5) - 0.5
    ok = np.isfinite(F[:4])
    if ok.sum() < 2:
        return np.nan
    df = float(np.sum(F[:4][ok] * k[ok]) / np.sum(k[ok] ** 2))
    return float(np.clip(C_SOUND / (2 * df), 10.0, 20.0))


def fit_source(source, f0, frames, grid_d, L):
    """Per-clip fit of the recovered source's harmonic levels (re H1, harmonics 2.. below 4 kHz, voiced frames) by
    least squares in dB: LF's table over RD_GRID, CHIMERA's steady comb over the grid at the clip's length bin.
    Returns the fit's dict (both families' best and RMS errors, the winner)."""
    from voice_analyser_synth.backend.harmonics import harmonic_amplitudes
    from voice_analyser_synth.synth.glottal import source_h_db
    from voice_analyser_synth.resynth.inverse import FS, HOP
    if len(frames) > FIT_MAX_FRAMES:
        frames = frames[np.linspace(0, len(frames) - 1, FIT_MAX_FRAMES).round().astype(int)]
    out = {"n_fit_frames": 0, "lf_rd": np.nan, "lf_err": np.nan, "chi_tension": np.nan, "chi_breath": np.nan,
           "chi_err": np.nan, "winner": "none"}
    if len(frames) == 0:
        return out
    h = harmonic_amplitudes(source, FS, frames * HOP / FS, f0[frames], k_max=40)
    d = h - h[:, :1]
    k = np.arange(1, 41)
    use = np.isfinite(d) & (f0[frames][:, None] * k[None, :] < FIT_F_MAX) & (k[None, :] >= 2) & np.isfinite(h[:, :1])
    n_k = use.sum(0)
    if n_k.sum() < 3:
        return out
    dd = np.where(use, d, 0.0)
    mean_k = dd.sum(0) / np.maximum(n_k, 1)
    ss_k = (np.where(use, d, 0.0) ** 2).sum(0)

    def mse(rel):  # (M, 40) candidates re H1 -> mean squared error over every (frame, harmonic) used
        return (ss_k[None] - 2 * rel * (mean_k * n_k)[None] + rel ** 2 * n_k[None]).sum(1) / n_k.sum()

    lf = source_h_db(RD_GRID, 40)
    e_lf = mse(lf - lf[:, :1])
    li = int(np.argmin(np.abs(L_BINS - L))) if np.isfinite(L) else int(np.argmin(np.abs(L_BINS - 15.0)))
    cdb = 20 * np.log10(np.abs(grid_d["coefs"][li, :, :, :40]) + 1e-300).reshape(-1, 40)
    e_ch = mse(cdb - cdb[:, :1])
    i_lf, i_ch = int(np.argmin(e_lf)), int(np.argmin(e_ch))
    ti, bi = divmod(i_ch, len(BREATH))
    out.update(n_fit_frames=int(len(frames)), lf_rd=float(RD_GRID[i_lf]), lf_err=float(np.sqrt(max(e_lf[i_lf], 0))),
               chi_tension=float(TENSION[ti]), chi_breath=float(BREATH[bi]), chi_err=float(np.sqrt(max(e_ch[i_ch], 0))),
               length_bin=float(L_BINS[li]), body_scale=float(grid_d["body_scale"][li]))
    out["winner"] = "lf" if out["lf_err"] <= out["chi_err"] else "chimera"
    return out


def _band_energies(x, f0, frames, lo=1000.0, hi=5000.0):
    """Harmonic and inter-harmonic power in lo-hi Hz over the given 10 ms frames (2048-point Hann; a bin is harmonic
    within a quarter of f0 of a harmonic). Frames with f0 below 70 Hz are skipped."""
    from voice_analyser_synth.resynth.inverse import HOP
    n = 2048
    win = np.hanning(n)
    fr = np.fft.rfftfreq(n, 1 / 16000)
    band = (fr >= lo) & (fr <= hi)
    eh = en = 0.0
    xp = np.pad(x, (n // 2, n // 2))
    for i in frames[:: max(1, len(frames) // 60)]:
        f = f0[i]
        if not (np.isfinite(f) and f >= 70):
            continue
        c = i * HOP
        s = np.abs(np.fft.rfft(xp[c:c + n] * win)) ** 2
        frac = (fr / f) % 1.0
        harm = (frac < 0.25) | (frac > 0.75)
        eh += s[band & harm].sum()
        en += s[band & ~harm].sum()
    return eh, en


def _ctrl(frames_vals: np.ndarray, n_ctrl: int) -> np.ndarray:
    """10 ms frame values (frame i at i * 10 ms) to 1 ms control points."""
    return np.interp(np.arange(n_ctrl) / 10.0, np.arange(len(frames_vals)), frames_vals)


def synth_source(fit, f0_ctrl, voiced_fr, L, rngs, grid_d):
    """B's source for one clip: the winning pulse on f0_ctrl (1 ms control points), voiced where voiced_fr, the cascade's
    harmonic path with no poles; drawn jitter and shimmer; the fitted aspiration (D-200's LF model, or D-196's CHIMERA
    preset at D-200's anchor) as a separate component. Returns (voiced, aspiration) per sample."""
    from voice_analyser_synth.synth import sampler, source_comb
    from voice_analyser_synth.synth.voice import Trajectories, synthesize
    n_ctrl = len(f0_ctrl)
    va = np.clip(_ctrl(voiced_fr.astype(float), n_ctrl), 0, 1)
    va = np.convolve(va, np.ones(5) / 5, "same")
    empty = np.zeros((n_ctrl, 0))
    chim = fit["winner"] == "chimera"
    rd = 1.0 if chim or not np.isfinite(fit["lf_rd"]) else fit["lf_rd"]
    coefs = te = None
    Lb = float(L) if np.isfinite(L) else 15.0
    if chim:
        li = int(np.argmin(np.abs(L_BINS - Lb)))
        ti, bi = int(np.argmin(np.abs(TENSION - fit["chi_tension"]))), int(np.argmin(np.abs(BREATH - fit["chi_breath"])))
        coefs = np.repeat(grid_d["coefs"][li, ti, bi][None], n_ctrl, 0)
        te = np.full(n_ctrl, grid_d["oq"][li, ti, bi])
    traj = Trajectories(f0=np.clip(f0_ctrl, 50.0, 1600.0), rd=np.full(n_ctrl, rd), voice_amp=va, whisper_amp=np.zeros(n_ctrl),
                        fric_amp=np.zeros(n_ctrl), poles_f=empty, poles_b=empty, zeros_f=empty, zeros_b=empty,
                        source_coefs=coefs, source_te=te)
    if chim:
        P = sampler.ASP_FIT_D196["chimera"]
        gp = source_comb.chimera_flow_period(fit["chi_tension"], fit["chi_breath"], fit["body_scale"], nominal_glottis(Lb))
        extra = {"x": (fit["chi_tension"] - 0.5, fit["chi_breath"] - 0.25), "g_period": gp, "source": "chimera"}
    else:
        P = sampler.ASP_FIT_D200
        extra = {"ra_factor": None}
    (hp, lp, tl), (fl, kk), (la, lb, lc, _) = P["asp_fit_shape"], P["asp_fit_timing"], P["asp_fit_level"]
    fa = {"hp_hz": hp, "lp_hz": lp, "tilt_db_oct": tl, "floor": fl, "k": kk, "a": la, "b": lb, "c": lc, "e": 0.0,
          "length_cm": Lb, "timing_slopes": tuple(P["asp_fit_timing_slopes"]),
          "level_slopes": tuple(P["asp_fit_level_slopes"]), **extra}
    comps = synthesize(traj, rngs["synth"], jitter=rngs["jitter"], shimmer_db=rngs["shimmer"], hnr_db=20.0,
                       fitted_aspiration=fa)
    return comps["voiced"], comps.get("aspiration", np.zeros_like(comps["voiced"]))


def match_source(rec, voiced, asp, f0_fr, vframes, ramp, g_fixed=None):
    """Aspiration scaled so the source's 1-5 kHz inter-harmonic to harmonic ratio matches the recovered source's (or by
    g_fixed: C keeps B's gain, amendment 1); then the level per 10 ms frame matched to the recovered source's (median
    of 5 frames); voiced frames only (the recovered source elsewhere, through ramp). Returns (source, asp gain (linear),
    recovered noise-to-voice dB)."""
    from voice_analyser_synth.resynth.inverse import HOP
    n = len(rec)
    voiced, asp = voiced[:n], asp[:n]
    eh_r, en_r = _band_energies(rec, f0_fr, vframes)
    R = en_r / eh_r if eh_r > 0 else np.nan
    if g_fixed is None:
        eh_v, en_v = _band_energies(voiced, f0_fr, vframes)
        eh_a, en_a = _band_energies(asp, f0_fr, vframes)
        g2 = (R * eh_v - en_v) / (en_a - R * eh_a) if np.isfinite(R) and (en_a - R * eh_a) > 0 else 0.0
        g = float(np.sqrt(max(g2, 0.0)))
    else:
        g = float(g_fixed)
    x = voiced + g * asp
    nf = n // HOP
    rr = np.sqrt(np.array([np.mean(rec[i * HOP:(i + 1) * HOP] ** 2) for i in range(nf)]) + 1e-30)
    rx = np.sqrt(np.array([np.mean(x[i * HOP:(i + 1) * HOP] ** 2) for i in range(nf)]) + 1e-30)
    gain = np.where(np.isin(np.arange(nf), vframes) & (rx > 1e-12), rr / rx, np.nan)
    if np.isfinite(gain).any():
        fill = np.interp(np.arange(nf), np.flatnonzero(np.isfinite(gain)), gain[np.isfinite(gain)])
    else:
        fill = np.ones(nf)
    from scipy.ndimage import median_filter
    fill = median_filter(fill, 5, mode="nearest")
    gs = np.interp(np.arange(n) / HOP - 0.5, np.arange(nf), fill)
    out = ramp[:n] * (x * gs) + (1 - ramp[:n]) * rec
    return out, g, (10 * np.log10(R) if np.isfinite(R) and R > 0 else np.nan)


def drawn_contours(rng, n_frames, centre, L, Freal, cfg2, frames_fit):
    """C's draws for one clip: a train_v2 f0 contour at the clip's median f0 (1 ms control points), and train_v2's
    cascade targets at its target rate with raised-cosine transitions (10 ms frames, F1-F8 and bandwidths), scaled by
    one factor so their F1-F4 geometric mean over the clip's fit frames matches the real tracks'."""
    from voice_analyser_synth.synth import sampler, tract
    n_ms = n_frames * 10 + 1
    kind = sampler._choice(rng, cfg2.contour_probs_high if centre >= 300 else cfg2.contour_probs_low)
    lf, _ = sampler._f0_contour(rng, cfg2, n_ms, centre, kind)
    f0_ctrl = np.clip(2.0 ** lf, *cfg2.f0_limits_hz)
    tt, pos = [0.0], 0.0
    while pos < n_ms:
        pos += rng.uniform(*cfg2.target_every_s) * 1000
        tt.append(pos)
    Lc = float(L) if np.isfinite(L) else 15.0
    T = np.array([tract.sample_formants(rng, Lc, cfg2.p_uniform_formants, cfg2.p_cluster) for _ in tt])
    Bt = np.stack([tract.sample_bandwidths(rng, T[i], centre, cfg2.bw_factor) for i in range(len(tt))])
    widths = rng.uniform(*cfg2.transition_s, len(tt) - 1) * 1000
    P = T.shape[1]
    lF = np.stack([sampler._raised_cosine_steps(n_ms, np.array(tt[1:]), np.log(T[:, k]), widths) for k in range(P)], 1)
    lB = np.stack([sampler._raised_cosine_steps(n_ms, np.array(tt[1:]), np.log(Bt[:, k]), widths) for k in range(P)], 1)
    Fd, Bd = np.exp(lF[::10][:n_frames]), np.exp(lB[::10][:n_frames])
    ok = frames_fit[np.all(np.isfinite(Freal[frames_fit, :4]), 1)] if len(frames_fit) else frames_fit
    scale = float(np.exp(np.mean(np.log(Freal[ok, :4])) - np.mean(np.log(Fd[ok, :4])))) if len(ok) else 1.0
    Fd = Fd * scale
    Fd = np.where(Fd < tract.F_MAX_HZ, Fd, np.nan)
    Bd = np.where(np.isfinite(Fd), Bd, np.nan)
    return f0_ctrl, Fd, Bd, {"c_kind": kind, "c_targets": len(tt), "c_scale": scale}


def _render_arm(audio, src, p, cfg):
    """`render_variant` with this source and these tracks (its perturbation replaced by p, already drawn)."""
    import voice_analyser_synth.resynth.render as R
    orig = R.perturb
    R.perturb = lambda *a, **k: p
    try:
        return R.render_variant(audio, src, np.random.default_rng(0), cfg)[0]
    finally:
        R.perturb = orig


def _sex(material: str, path: str, zsex: dict) -> str:
    if material == "vocalset":
        return "f" if path.split("/")[1].startswith("female") else "m"
    s = zsex.get(path.split("/")[2], "?")
    return {"F": "f", "M": "m", "f": "f", "m": "m"}.get(s, "?")


def _one(args):
    material, file_idx, out, zsex = args
    mi = list(MATERIALS).index(material)
    done = out / "fits" / f"{material}_{file_idx:04d}.json"
    if done.exists():
        return
    import d059_realness as d9
    from voice_analyser_synth.resynth.audio import _analysis_name, load_audio
    from voice_analyser_synth.resynth.inverse import FS, HOP
    from voice_analyser_synth.resynth.render import _iaif_phrases, _ramp_mask, cut_points, source_from_audio
    from voice_analyser_synth.resynth.tracks import perturb
    ix, cfg, root, adir = _store(material)
    path = ix["files"][file_idx]
    grid_d = dict(np.load(out / "chimera_grid.npz"))
    cfg2 = d9.synth_config()
    audio = load_audio(root / path)
    with np.load(adir / _analysis_name(path)) as z:
        analysis = {k: z[k] for k in z.files}
    src = source_from_audio(audio, analysis, cfg)
    p = perturb(src["tracks"], src["f0"], src["voiced"], np.random.default_rng([ix["seed"], file_idx, 0]), cfg.perturb)
    n_frames = len(src["f0"])
    cuts = cut_points(audio, n_frames, cfg.clip_s)
    f0 = src["f0"]
    vs = src["voiced"] & src["sonorant"]
    iaif = _iaif_phrases(f0, src["voiced"], cfg) if cfg.method == "auto" else np.full(n_frames, cfg.method == "iaif")
    rec = src["source"]
    srcs = {"B": np.array(rec, float), "C_f0": np.array(rec, float)}
    Fd_all, Bd_all = np.array(p["formants"], float), np.array(p["bandwidths"], float)
    rows = []
    for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        fr = np.arange(a, b)
        fit_frames = fr[vs[a:b] & np.isfinite(f0[a:b]) & (f0[a:b] > 0)]
        Fmed = np.array([np.nanmedian(src["tracks"][fit_frames, j]) if len(fit_frames) else np.nan for j in range(4)])
        L = apparent_length(Fmed)
        fit = fit_source(rec, f0, fit_frames, grid_d, L)
        if fit["winner"] == "none":  # nothing to fit: LF at Rd 1 (counted)
            fit.update(lf_rd=1.0, length_bin=np.nan, body_scale=np.nan)
        g = np.random.default_rng([SEED, mi, file_idx, k, 1])
        rngs = {"jitter": float(g.uniform(*cfg2.jitter)), "shimmer": float(g.uniform(*cfg2.shimmer_db))}
        centre = float(np.median(f0[fit_frames])) if len(fit_frames) else float(np.nanmedian(np.where(f0 > 0, f0, np.nan)[a:b]))
        if not np.isfinite(centre):
            centre = 150.0
        f0c_draw, Fd, Bd, cinfo = drawn_contours(np.random.default_rng([SEED, mi, file_idx, k, 3]), b - a, centre, L,
                                                 np.array(p["formants"][a:b], float), cfg2, fit_frames - a)
        Fd_all[a:b], Bd_all[a:b] = Fd[:, :Fd_all.shape[1]], Bd[:, :Fd_all.shape[1]]
        s0, s1 = a * HOP, min(b * HOP, len(rec))
        vfr = np.flatnonzero(src["voiced"][a:b])
        ramp = _ramp_mask(src["voiced"][a:b], s1 - s0, int(cfg.ramp_s * FS))
        f0_fill = np.where(f0[a:b] > 0, f0[a:b], np.nan)
        if np.isfinite(f0_fill).any():
            f0_fill = np.interp(np.arange(b - a), np.flatnonzero(np.isfinite(f0_fill)), f0_fill[np.isfinite(f0_fill)])
        else:
            f0_fill = np.full(b - a, centre)
        n_ctrl = (s1 - s0) // 16 + 1
        res = {}
        for arm, f0c in (("B", _ctrl(f0_fill, n_ctrl)), ("C_f0", np.interp(np.arange(n_ctrl), np.arange(len(f0c_draw)), f0c_draw))):
            rg = dict(rngs, synth=np.random.default_rng([SEED, mi, file_idx, k, 2]))
            v, asp = synth_source(fit, f0c, src["voiced"][a:b], L, rg, grid_d)
            v, asp = np.pad(v, (0, max(0, s1 - s0 - len(v))))[: s1 - s0], np.pad(asp, (0, max(0, s1 - s0 - len(asp))))[: s1 - s0]
            f0_meas = f0_fill if arm == "B" else np.interp(np.arange(b - a) * 10.0, np.arange(len(f0c_draw)), f0c_draw)
            srcs[arm][s0:s1], g_lin, nv = match_source(rec[s0:s1], v, asp, f0_meas, vfr, ramp,
                                                       g_fixed=None if arm == "B" else res["B"])
            res[arm] = g_lin
            if arm == "B":
                nvr = nv
        rows.append({"material": material, "file_index": file_idx, "source_path": path, "sex": _sex(material, path, zsex),
                     "technique": path.split("/")[2] if material == "vocalset" else "", "clip": k, "start_s": a * HOP / FS,
                     "dur_s": (b - a) * HOP / FS, "n_voiced": int(src["voiced"][a:b].sum()), "f0_med": centre,
                     **{f"F{j + 1}_med": float(Fmed[j]) for j in range(4)}, "length_est_cm": L, **fit,
                     "noise_to_voice_db": nvr, "asp_gain_db": 20 * np.log10(res["B"]) if res["B"] > 0 else -np.inf,
                     "jitter": rngs["jitter"], "shimmer_db": rngs["shimmer"],
                     "iaif_frac": float(iaif[a:b][src["voiced"][a:b]].mean()) if src["voiced"][a:b].any() else np.nan,
                     **cinfo})
    pF = dict(p, formants=Fd_all, bandwidths=Bd_all)
    variants = {
        "A": _render_arm(audio, src, p, cfg),
        "B": _render_arm(audio, dict(src, source=srcs["B"]), p, cfg),
        "C": _render_arm(audio, dict(src, source=srcs["C_f0"]), pF, cfg),
        "C_f0": _render_arm(audio, dict(src, source=srcs["C_f0"]), p, cfg),
        "C_F": _render_arm(audio, dict(src, source=srcs["B"]), pF, cfg),
    }
    starts = [{round(c[2]["qc"]["start_s"], 4) for c in v} for v in variants.values()]
    common = set.intersection(*starts)
    by_start = {round(r["start_s"], 4): r for r in rows}
    kept = []
    for arm, clips in variants.items():
        for au, lab, meta in clips:
            st = round(meta["qc"]["start_s"], 4)
            if st not in common:
                continue
            r = by_start[st]
            cid = mi * 1_000_000 + file_idx * 100 + r["clip"]
            np.savez(out / "clips" / arm / f"{cid}.npz", audio=au, voiced=lab["voiced"], sonorant=lab["sonorant"])
            if arm == "A":
                a0 = int(round(st * FS))
                seg = audio[a0:a0 + len(au)]
                pk = np.max(np.abs(seg))
                np.savez(out / "clips" / "real" / f"{cid}.npz", audio=(seg / pk * 0.9 if pk > 0 else seg).astype(np.float32),
                         voiced=lab["voiced"], sonorant=lab["sonorant"])
                kept.append(r | {"cid": cid})
    done.write_text(json.dumps({"rows": kept, "n_cuts": len(rows)}, default=float), encoding="utf-8")


def render(out: Path):
    import d045_discriminator as d45
    for a in ARMS:
        (out / "clips" / a).mkdir(parents=True, exist_ok=True)
    (out / "fits").mkdir(parents=True, exist_ok=True)
    zsex = {s: x for s, x in d45.zeroth_speakers().items()}
    jobs = [(m, i, out, zsex) for m in MATERIALS for i in picks(m)]
    with ProcessPoolExecutor(int(os.environ.get("D202_WORKERS", "16"))) as ex:
        for n, _ in enumerate(ex.map(_one, jobs, chunksize=1), 1):
            if n % 20 == 0:
                print(f"rendered {n}/{len(jobs)} recordings", flush=True)
    rows = [r for m in MATERIALS for i in picks(m)
            for r in json.loads((out / "fits" / f"{m}_{i:04d}.json").read_text(encoding="utf-8"))["rows"]]
    keys = list(rows[0])
    with open(out / "fits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(rows)} clips from {len(jobs)} recordings", flush=True)


def load_fits(out: Path) -> list[dict]:
    with open(out / "fits.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- features

def features(out: Path):
    """Per arm, every clip through D_h's channel draw: Parakeet rows (D-196's frame rule, up to P_CAP, with each row's
    distance from a sonorant stretch's edge) and teacher v3's rows (D-045's rule, up to H_CAP)."""
    import d196_parakeet_realness as m
    from vocal_analysis.synth.channel import ChannelConfig, augment
    fits = load_fits(out)
    cids = [int(r["cid"]) for r in fits]
    F = m.Feat()
    cfg3 = json.load(open(F.D.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    (out / "feat").mkdir(parents=True, exist_ok=True)
    for ai, arm in enumerate(ARMS):
        p = out / "feat" / f"{arm}.npz"
        if p.exists():
            continue
        prow, hrow = [], []
        for cid in cids:
            z = np.load(out / "clips" / arm / f"{cid}.npz")
            x = z["audio"].astype(np.float64)
            mask = np.pad(np.repeat(z["voiced"], 160), (0, max(0, len(x) - 160 * len(z["voiced"]))))[: len(x)]
            x, _ = augment(x, np.random.default_rng([CHANNEL_SEED, cid]), channel, mask, codec_stream=False)
            rng = np.random.default_rng([SEED, 7, ai, cid])
            r, P = F.run(x)
            keep, f0 = m.p_frames(r, P, rng, P_CAP)
            if len(keep):
                son = z["sonorant"]
                edge = np.flatnonzero(np.diff(son.astype(int)) != 0) * 0.01 + 0.005
                tc = keep * 0.08 + 0.04
                dist = np.min(np.abs(tc[:, None] - edge[None, :]), 1) if len(edge) else np.full(len(keep), 99.0)
                prow.append({"P": P[keep], "f0": f0, "clip": np.full(len(keep), cid), "edge_s": dist})
            idx = F.D.select(r, rng, H_CAP)
            if len(idx):
                hrow.append({"h": r["h"][idx].astype(np.float16), "f0": r["f0"][idx], "clip": np.full(len(idx), cid)})
        st = lambda rows: {k: np.concatenate([q[k] for q in rows]) for k in rows[0]}  # noqa: E731
        P_, H_ = st(prow), st(hrow)
        np.savez(p, P=P_["P"], f0=P_["f0"], clip=P_["clip"], edge_s=P_["edge_s"], h=H_["h"], h_f0=H_["f0"], h_clip=H_["clip"])
        m.log(f"{arm}: {len(P_['f0'])} Parakeet frames, {len(H_['f0'])} teacher frames")


# ---------------------------------------------------------------- scoring

def paired_rec(vb, va, rec_of: dict, rng, clips=None, n=1000):
    """b - a, f0-weighted medians over the clips both arms have (optionally only `clips`), bootstrap over recordings
    (each resampled recording brings all its clips)."""
    import d196_parakeet_realness as m
    keep = set(vb[2]) & set(va[2])
    if clips is not None:
        keep &= set(clips)
    keep = sorted(keep)
    if len(keep) < 5:
        return (np.nan, np.nan, np.nan, False, len(keep))
    ib = {c: np.flatnonzero(vb[2] == c) for c in keep}
    ia = {c: np.flatnonzero(va[2] == c) for c in keep}
    recs = {}
    for c in keep:
        recs.setdefault(rec_of[c], []).append(c)
    rk = sorted(recs)
    def stat(cl):
        kb, ka = np.concatenate([ib[c] for c in cl]), np.concatenate([ia[c] for c in cl])
        return m.wmed(vb[0][kb], vb[1][kb]) - m.wmed(va[0][ka], va[1][ka])
    e = stat(keep)
    bs = [stat([c for j in rng.integers(0, len(rk), len(rk)) for c in recs[rk[j]]]) for _ in range(n)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(e), float(lo), float(hi), bool(e >= 1.0 and lo > 0), len(keep)


def _subset(d: dict, rows_mask_key: str, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in d.items()}


def score(out: Path):
    import torch
    import d196_factorial as fac
    import d196_parakeet_realness as m
    dev = torch.device(os.environ.get("VA_DEVICE", "cuda"))
    fits = load_fits(out)
    info = {int(r["cid"]): r for r in fits}
    rec_of = {c: (r["material"], int(r["file_index"])) for c, r in info.items()}
    feats = {a: dict(np.load(out / "feat" / f"{a}.npz")) for a in ARMS}
    sets = {}
    for a, d in feats.items():
        sets["p", a] = {"P": d["P"], "f0": d["f0"], "clip": d["clip"]}
        sets["h", a] = {"h": d["h"], "f0": d["h_f0"], "clip": d["h_clip"]}
    edge_ok = {a: feats[a]["edge_s"] >= EDGE_S for a in ARMS}
    by_mat = {mat: [c for c, r in info.items() if r["material"] == mat] for mat in MATERIALS}
    by_sex = {sx: {c for c, r in info.items() if r["sex"] == sx} for sx in "fm"}
    stage2 = Path("cache/d196/stage2")
    all_cells = fac.CELLS + list(fac.ALWAYS)
    res = {"arms": {}, "cmp": {}, "fits": {}}
    lines = [f"D-202: resynthesis's realness, split into the real source (A - B) and the real contours (B - C). Seed {SEED}; "
             f"{N_REC} recordings from each validation store; {len(info)} clips "
             + ", ".join(f"({mat}: {len(v)})" for mat, v in by_mat.items())
             + ". Log-odds real (> 0 = real side), f0-weighted medians; differences paired over clips, 95 % bootstrap over "
             "recordings (1000); every clip under each sex's discriminator (D-196's convention), and matched-sex reported.", ""]
    comps = [("A", "B"), ("B", "C"), ("B", "C_f0"), ("B", "C_F"), ("real", "A")]
    kinds = os.environ.get("D202_KINDS", "p,h").split(",")
    for kind in kinds:
        neg1 = m._ld(Path("cache/d196/train_v2.npz")) if kind == "p" else m._ld(m.D045_CACHE / "synth.npz")
        neg2 = fac._neg(stage2, kind, all_cells)
        for corpus in os.environ.get("D202_CORPORA", ",".join(m.CORPORA)).split(","):  # smoke tests: one corpus
            real_all = m._real(Path("cache/d196"), kind, corpus)
            for sx in "fm":
                real = {k: v[real_all["sex"] == sx] for k, v in real_all.items()}
                for dname, fd in ((f"{kind}2", None), (kind, None)):
                    m.log(f"fitting D_{dname} {corpus} {sx}")
                    fd = (fac.Fact(kind, neg2, real, outer=False, dev=dev) if dname.endswith("2")
                          else m.Fitted(kind, neg1, real, outer=False, dev=dev))
                    sc = {a: fd.score(sets[kind, a]) for a in ARMS}
                    key = f"{dname}|{corpus}|{sx}"
                    for mat, cl in by_mat.items():
                        cl_set = set(cl)
                        meds = {}
                        for a in ARMS:
                            msk = np.isin(sc[a][2], cl)
                            meds[a] = m.wmed(sc[a][0][msk], sc[a][1][msk]) if msk.any() else np.nan
                        res["arms"][f"{key}|{mat}"] = meds
                        tag = " [IN-SAMPLE: the Zeroth discriminator's own real recordings, amendment 1]" if corpus == "zeroth" and mat == "zeroth" else ""
                        lines.append(f"D_{dname} {corpus} {sx} | {mat}{tag}: " + "  ".join(f"{a} {v:+.2f}" for a, v in meds.items()))
                        for b, a in comps:
                            rng = np.random.default_rng([SEED, len(dname), ord(corpus[0]), ord(sx), ord(b[0]), ord(a[0]), len(b), len(a)])
                            r_ = paired_rec(sc[b], sc[a], rec_of, rng, clips=cl_set)
                            res["cmp"][f"{key}|{mat}|{b}-{a}"] = r_
                            r2 = paired_rec(sc[b], sc[a], rec_of, rng, clips=cl_set & by_sex[sx], n=200)
                            res["cmp"][f"{key}|{mat}|{b}-{a}|matched"] = r2
                            lines.append(f"     {b:4s} - {a:4s} {r_[0]:+6.2f} [{r_[1]:+.2f}, {r_[2]:+.2f}] (n {r_[4]}); "
                                         f"matched sex {r2[0]:+.2f} (n {r2[4]})")
                        if dname == "p2" and corpus == "so_adult":  # edge-excluded B - C (reported)
                            vb, vc = sc["B"], sc["C"]
                            eb = (vb[0][edge_ok["B"]], vb[1][edge_ok["B"]], vb[2][edge_ok["B"]])
                            ec = (vc[0][edge_ok["C"]], vc[1][edge_ok["C"]], vc[2][edge_ok["C"]])
                            r_ = paired_rec(eb, ec, rec_of, np.random.default_rng([SEED, 9, ord(sx), len(mat)]), clips=cl_set)
                            res["cmp"][f"{key}|{mat}|B-C|edge"] = r_
                            lines.append(f"     B - C on frames >= {EDGE_S * 1000:.0f} ms from a sonorant edge: {r_[0]:+.2f} [{r_[1]:+.2f}, {r_[2]:+.2f}]")
                            # A - B and B - C by winner, f0 bin, technique, IAIF share (reported)
                            for label, groups in _breakdowns(info, cl).items():
                                for gname, gcl in groups.items():
                                    for b, a in (("A", "B"), ("B", "C")):
                                        r_ = paired_rec(sc[b], sc[a], rec_of, np.random.default_rng([SEED, 10, len(gname)]), clips=set(gcl), n=200)
                                        res["cmp"][f"{key}|{mat}|{b}-{a}|{label}={gname}"] = r_
                                    lines.append(f"     {label} {gname} (n {len(gcl)}): A - B {res['cmp'][f'{key}|{mat}|A-B|{label}={gname}'][0]:+.2f}, "
                                                 f"B - C {res['cmp'][f'{key}|{mat}|B-C|{label}={gname}'][0]:+.2f}")
                    del fd
                    torch.cuda.empty_cache()
                lines.append("")
    # the rules: D_p2, speechocean762 adults, channel, both sexes, both materials
    lines.append("Decision (D_p2, speechocean762 adults, channel; both sexes, both materials):")
    verdict = {}
    for b, a, name in (("A", "B", "the real source"), ("B", "C", "the real contours")):
        rs = [res["cmp"][f"p2|so_adult|{sx}|{mat}|{b}-{a}"] for sx in "fm" for mat in MATERIALS]
        matters = all(r[0] >= 1.0 and r[1] > 0 for r in rs)
        not_ = all(abs(r[0]) < 1.0 and r[1] > -1.5 and r[2] < 1.5 for r in rs)
        v = "MATTERS" if matters else "DOESN'T MATTER" if not_ else "MIXED"
        verdict[f"{b}-{a}"] = v
        lines.append(f"   {name} ({b} - {a}): {v}  (" + "; ".join(
            f"{mat} {sx} {res['cmp'][f'p2|so_adult|{sx}|{mat}|{b}-{a}'][0]:+.2f} [{res['cmp'][f'p2|so_adult|{sx}|{mat}|{b}-{a}'][1]:+.2f}, "
            f"{res['cmp'][f'p2|so_adult|{sx}|{mat}|{b}-{a}'][2]:+.2f}]" for mat in MATERIALS for sx in "fm") + ")")
    res["verdict"] = verdict
    # the fits (reported)
    lines += ["", "Source fits (per clip; reports/analysis/d202/fits.csv):"]
    for mat in MATERIALS:
        rows = [r for r in fits if r["material"] == mat]
        win = {w: sum(r["winner"] == w for r in rows) for w in ("lf", "chimera", "none")}
        lfe = np.array([float(r["lf_err"]) for r in rows if r["lf_err"] not in ("", "nan")])
        che = np.array([float(r["chi_err"]) for r in rows if r["chi_err"] not in ("", "nan")])
        lines.append(f"   {mat}: winners {win}; median RMS error LF {np.nanmedian(lfe):.2f} dB, CHIMERA {np.nanmedian(che):.2f} dB")
        res["fits"][mat] = {"winners": win, "lf_err": float(np.nanmedian(lfe)), "chi_err": float(np.nanmedian(che))}
    text = "\n".join(lines)
    print(text)
    (out / "d202.txt").write_text(text + "\n", encoding="utf-8")
    (out / "d202.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


def _breakdowns(info: dict, cl: list) -> dict:
    out = {"winner": {}, "f0": {}, "method": {}, "technique": {}}
    for c in cl:
        r = info[c]
        out["winner"].setdefault(r["winner"], []).append(c)
        f = float(r["f0_med"])
        out["f0"].setdefault("<180" if f < 180 else "180-350" if f < 350 else ">=350", []).append(c)
        fr = float(r["iaif_frac"]) if r["iaif_frac"] not in ("", "nan") else np.nan
        out["method"].setdefault("iaif" if fr >= 0.5 else "tracks" if fr < 0.5 else "?", []).append(c)
        if r["technique"]:
            out["technique"].setdefault(r["technique"], []).append(c)
    return {k: {g: v for g, v in d.items() if len(v) >= 10} for k, d in out.items() if d}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, o = sys.argv[1], Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    {"grid": grid, "render": render, "features": features, "score": score}[cmd](o)
