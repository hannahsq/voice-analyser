r"""D-206: does the piriform zero move predictably within a speaker? See decisions.md D-206.

    python d206_piriform_dynamic.py vtl OUT      (GPU, short windows: teacher v3.1's length head on D-204's recordings)
    python d206_piriform_dynamic.py measure OUT  (CPU pool: per recording, gated spectra summed per vowel and semitone
                                                  of f0, for the recording, D-204's null render and the moving-zero
                                                  recovery render; men's steady stretches)
    python d206_piriform_dynamic.py report OUT   (cells, candidate dips, tracking, the mixed model, the rules, the
                                                  length comparison -> OUT/d206.txt, d206.json, cells.csv)

Reuses D-204 (`d204_piriform.py`): its stores, noise gate, labels (OUT of D-204 = cache/d204, for Zeroth's alignments),
background noise and level matching; the null render is D-204's (its seed).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d204_piriform as d4  # noqa: E402

SEED = int(os.environ.get("D206_SEED", 5206))  # registered: 5206 (smoke tests set another through the environment)
D204_OUT = Path(os.environ.get("D206_D204", "cache/d204"))  # Zeroth's alignments (D-204's labels and align steps)
V31 = "runs/d040_5b_s2_b20k/ckpt_last.pt"  # teacher v3.1 (seed 2), joint VTL head
FS, HOP = d4.FS, d4.HOP
CROP = (3100.0, 6900.0)  # the search band 3.5-6.5 kHz with the running median's ±400 Hz
CI = np.flatnonzero((d4.FR >= CROP[0]) & (d4.FR <= CROP[1]))
FRC = d4.FR[CI]
SEARCH = d4.SEARCH
MIN_CELL = 150
MIN_VOWEL_S = 0.05
CAND_DB, CAND_SEP, MAX_CAND, MAX_ROUNDS = 1.0, 300.0, 3, 10
MIN_CELLS = 4
SLOPE_HZ_OCT = 300.0
REM_BAR, REC_REM_BAR = 150.0, 100.0
SLOPE_REL, SLOPE_ABS = 0.30, 50.0
N_BOOT = 2000
ST_REF = 55.0  # semitone bins of f0 re 55 Hz
STRETCH_MIN, STRETCH_F0_MAX = 10, 160.0
VZ = ("i", "e", "ɛ", "ɐ", "ʌ", "o", "u", "ɨ")  # korean_mfa vowels (ɨ is /ɯ/)
VV = ("a", "e", "i", "o", "u")  # VocalSet's file vowels
COVS = ("lF1", "lF2", "lf0", "lLv", "lLa")  # log2: F1, F2, f0, v3.1's length, the apparent length
DESIGNS = {"main": ("lF1", "lF2", "lf0"), "len_v31": ("lLv", "lf0"), "len_app": ("lLa", "lf0"),
           "vowel_and_v31": ("lF1", "lF2", "lLv", "lf0")}


def vowel_names(material):
    return VZ if material == "zeroth" else VV


def subset(n):
    """Every file, or for smoke tests ($D206_LIMIT=N) N evenly spaced ones, so several speakers are in."""
    lim = int(os.environ.get("D206_LIMIT", "0"))
    return sorted(set(np.linspace(0, n - 1, lim).round().astype(int).tolist())) if lim and lim < n else list(range(n))


# ---------------------------------------------------------------- v3.1's length (GPU)

def cmd_vtl(out: Path):
    import torch
    from vocal_analysis.device import setup_device
    from vocal_analysis.models.infer import analyse, load_teacher
    from voice_analyser_synth.resynth.audio import load_audio
    vd = out / "vtl"
    vd.mkdir(parents=True, exist_ok=True)
    jobs = []
    for key in d4.STORES:
        ix, root, _ = d4._index(key)
        jobs += [(key, fi, root / ix["files"][fi]) for fi in subset(len(ix["files"]))
                 if not (vd / f"{key[0]}_{key[1]}_{fi:05d}.npy").exists()]
    if not jobs:
        return
    dev = setup_device()
    model, _ = load_teacher(V31, dev)
    for k, (key, fi, path) in enumerate(jobs, 1):
        x = load_audio(path)
        n = len(x) // HOP + 1
        xp = np.pad(x, (0, (-len(x)) % FS)).astype(np.float32)  # whole seconds (MIOpen); windows of 400 frames
        res = analyse(model, xp, dev)
        np.save(vd / f"{key[0]}_{key[1]}_{fi:05d}.npy", np.asarray(res["vtl_log2cm"], np.float32)[:n])
        if k % 500 == 0:
            print(f"vtl {k}/{len(jobs)}", flush=True)
        if dev.type == "cuda" and k % 50 == 0:
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- per recording

def vowel_frames(material, path, n):
    """Per 10 ms frame: 0, or 1 + the vowel's index. Zeroth: MFA vowel phones at least 50 ms long, their middle half.
    VocalSet: the file's vowel."""
    lab = np.zeros(n, np.int8)
    if material == "vocalset":
        v = d4.stem_of(path).split("_")[-1]
        if v in VV:
            lab[:] = VV.index(v) + 1
        return lab
    p = D204_OUT / "align" / f"{d4.stem_of(path)}.json"
    if not p.exists():
        return lab
    t = np.arange(n) * HOP / FS
    for w in json.loads(p.read_text(encoding="utf-8"))["words"]:
        for ph, s, e in w[3]:
            ph = d4.PHONE_MAP.get(ph, ph)
            if ph in VZ and e - s >= MIN_VOWEL_S:
                q = (e - s) / 4
                lab[(t >= s + q) & (t < e - q)] = VZ.index(ph) + 1
    return lab


def gate(P, keep_vs, nonson):
    """D-204's noise gate: (kept, over the keep_vs frames; their spectra normalised on 0.3-3 kHz; the background)."""
    e = P.sum(1)
    pause = nonson & (e <= np.percentile(e, d4.PAUSE_PCT))
    if pause.sum() < d4.MIN_PAUSE:
        return None
    B = P[pause].mean(0)
    Ps = np.maximum(P[keep_vs] - B[None], 0.0)
    gb, nb = d4._band(*d4.GATE_BAND), d4._band(*d4.NORM_BAND)
    keep = Ps[:, gb].sum(1) >= 10 ** (d4.GATE_DB / 10) * B[gb].sum()
    norm = Ps[:, nb].sum(1)
    keep &= norm > 0
    return keep, Ps[keep] / norm[keep, None], B


def cell_sums(Ps, vow, sb):
    """Spectra (cropped) summed per (vowel, semitone bin) over labelled frames."""
    m = vow > 0
    key = vow[m].astype(np.int32) * 1000 + sb[m]
    u, inv = np.unique(key, return_inverse=True)
    S = np.zeros((len(u), len(CI)), np.float64)
    Pm = Ps[m][:, CI]
    for j in range(len(u)):
        S[j] = Pm[inv == j].sum(0)
    return u.astype(np.int32), S.astype(np.float32), np.bincount(inv, minlength=len(u)).astype(np.int32)


def stretches(fr_idx, f0):
    """Runs of consecutive frames with f0 within a semitone (max/min), at least STRETCH_MIN long, median f0 <= 160."""
    out, a = [], 0
    for i in range(1, len(fr_idx) + 1):
        seg = f0[a:i]
        if i < len(fr_idx) and fr_idx[i] == fr_idx[i - 1] + 1 and 12 * np.log2(max(seg.max(), f0[i]) / min(seg.min(), f0[i])) <= 1.0:
            continue
        if i - a >= STRETCH_MIN and np.median(f0[a:i]) <= STRETCH_F0_MAX:
            out.append((a, i))
        a = i
    return out


def recovery_zero(src, centre, slopes, med):
    """Per frame: the moving zero's frequency, the centre plus the slopes (Hz per octave) on the smoothed tracks' log2 F1,
    log2 F2 and log2 f0 about the speaker's medians; interpolated over frames without them, the centre if none."""
    tr, f0 = src["tracks"], np.where(src["f0"] > 0, src["f0"], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        X = np.stack([np.log2(tr[:, 0]), np.log2(tr[:, 1]), np.log2(f0)], 1) - np.asarray(med)[None]
    fz = centre + X @ np.asarray(slopes)
    ok = np.isfinite(fz)
    if not ok.any():
        return np.full(len(fz), centre)
    fz = np.interp(np.arange(len(fz)), np.flatnonzero(ok), fz[ok])
    return np.clip(fz, 3000.0, 7500.0)


def renders(audio, an, cfg, key, grid_d, bg, keep_vs, zero, slopes, med):
    """D-204's null render (its seed and draws), and the recovery: the null's tract output through a moving zero (and
    its pole 300 Hz above) before the same level gain and background."""
    import d059_realness as d9
    import d202_resynth_source as d2
    from voice_analyser_synth.resynth.render import _ramp_mask, refilter, source_from_audio
    from voice_analyser_synth.resynth.tracks import perturb
    from voice_analyser_synth.synth import filters
    src = source_from_audio(audio, an, cfg)
    f0, v = src["f0"], src["voiced"]
    rec = src["source"]
    n = len(audio)
    fr = np.flatnonzero(v & src["sonorant"] & np.isfinite(f0) & (f0 > 0))
    Fmed = np.array([np.nanmedian(src["tracks"][fr, j]) if len(fr) else np.nan for j in range(4)])
    L = d2.apparent_length(Fmed)
    fit = d2.fit_source(rec, f0, fr, grid_d, L)
    fit["lf_rd"] = fit["lf_rd"] if np.isfinite(fit["lf_rd"]) else 1.0
    fit["winner"] = "lf"
    cfg2 = d9.synth_config()
    g = np.random.default_rng([d4.SEED, *key, 1])
    rngs = {"jitter": float(g.uniform(*cfg2.jitter)), "shimmer": float(g.uniform(*cfg2.shimmer_db)),
            "synth": np.random.default_rng([d4.SEED, *key, 2])}
    f0_fill = np.where(f0 > 0, f0, np.nan)
    ok = np.isfinite(f0_fill)
    f0_fill = np.interp(np.arange(len(f0)), np.flatnonzero(ok), f0_fill[ok]) if ok.any() else np.full(len(f0), 150.0)
    vv, asp = d2.synth_source(fit, d2._ctrl(f0_fill, n // 16 + 1), v, L, rngs, grid_d)
    vv, asp = (np.pad(a, (0, max(0, n - len(a))))[:n] for a in (vv, asp))
    ramp = _ramp_mask(v, n, int(cfg.ramp_s * FS))
    s, _, _ = d2.match_source(rec, vv, asp, f0_fill, np.flatnonzero(v), ramp)
    s = s - (1 - ramp[:n]) * rec[:n]
    none = replace(cfg.perturb, alpha=(1.0, 1.0), offset_sd=(0.0, 0.0), bw_scale=(1.0, 1.0), upper_sd=0.0, p_nasal=0.0)
    p = perturb(src["tracks"], f0, v, np.random.default_rng(0), none)
    y0 = refilter(s, p["formants"], p["bandwidths"], p["extras"])[:n]
    fz = recovery_zero(src, zero[0], slopes, med)
    fzs = np.interp(np.arange(n) / HOP, np.arange(len(fz)), fz)
    y1 = filters.filter_tv(y0, np.stack([fzs, fzs + 300.0]), np.stack([np.full(n, zero[1]), np.full(n, 300.0)]), FS,
                           np.array([True, False]))
    gs = d4.level_gain(y0, audio, keep_vs)
    noise = d4.shaped_noise(bg, n, np.random.default_rng([d4.SEED, *key, 4]))
    return y0 * gs + noise, y1 * gs + noise


def _one(args):
    material, split, fi, out, speaker, sex, med, slopes = args
    dst = out / "acc" / f"{material}_{split}_{fi:05d}.npz"
    if dst.exists():
        return
    from voice_analyser_synth.resynth.audio import _analysis_name, load_audio
    ix, root, adir = d4._index((material, split))
    cfg = d4._cfg(ix)
    path = ix["files"][fi]
    audio = load_audio(root / path)
    with np.load(adir / _analysis_name(path)) as z:
        an = {k: z[k] for k in z.files}
    n = min(len(audio) // HOP + 1, len(an["f0"]))
    an = {k: np.asarray(v)[:n] for k, v in an.items()}
    audio = audio[: (n - 1) * HOP + HOP]
    f0 = an["f0"]
    voiced = an["voiced_p"] > cfg.voiced_threshold
    sonorant = (an["sonorant_p"] > cfg.sonorant_threshold) | voiced
    keep_vs = voiced & sonorant & np.isfinite(f0) & (f0 > 0)
    nonson = ~voiced & ~sonorant
    vt = np.full(n, np.nan, np.float32)
    vp = out / "vtl" / f"{material}_{split}_{fi:05d}.npy"
    if vp.exists():
        a = np.load(vp)[:n]
        vt[: len(a)] = a
    idx = np.flatnonzero(keep_vs)
    F = np.asarray(an["formants"], float)[idx, :4]
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = np.stack([np.log2(F[:, 0]), np.log2(F[:, 1]), np.log2(f0[idx]), vt[idx]], 1).astype(np.float32)
    vow = vowel_frames(material, path, n)[idx]
    sb = np.clip(np.round(12 * np.log2(f0[idx] / ST_REF)), 0, 120).astype(np.int32)
    save = {"idx": idx.astype(np.int32), "cov": cov, "F": F.astype(np.float32), "vow": vow, "sb": sb}
    P = d4.stft_power(audio, n)
    g = gate(P, keep_vs, nonson)
    if g is None:
        save["gated"] = "pauses"
        np.savez(dst, **save)
        return
    keep, Ps, B = g
    nb = d4._band(*d4.NORM_BAND)
    save.update(gated="", keep=keep, bg=(B / B[nb].sum())[CI].astype(np.float32))
    save["keys"], save["S"], save["C"] = cell_sums(Ps, vow[keep], sb[keep])
    if sex == "m":
        ki = idx[keep]
        st = stretches(ki, f0[ki])
        if st:
            save["st_S"] = np.stack([Ps[a:b][:, CI].sum(0) for a, b in st]).astype(np.float32)
            save["st_C"] = np.array([b - a for a, b in st], np.int32)
            save["st_rows"] = np.array(st, np.int32)  # into the kept frames
    zero = d4.zero_draw(material, speaker)
    key = (list(d4.STORES).index((material, split)), fi)
    y0, y1 = renders(audio, an, cfg, key, dict(np.load(d4.GRID)), B, keep_vs, zero, slopes, med)
    for nm, y in (("null", y0), ("rec", y1)):
        gg = gate(d4.stft_power(y, n), keep_vs, nonson)
        if gg is None:
            save[f"{nm}_gated"] = "pauses"
            continue
        save[f"{nm}_keep"] = gg[0]
        save[f"{nm}_keys"], save[f"{nm}_S"], save[f"{nm}_C"] = cell_sums(gg[1], vow[gg[0]], sb[gg[0]])
    save.update(zero_f=zero[0], zero_b=zero[1], slopes=np.asarray(slopes), med=np.asarray(med))
    np.savez(dst, **save)


def speaker_meta():
    """Per (material, speaker): sex, medians of log2 F1, F2 and f0 over voiced sonorant frames (the recovery zero's
    centring), and the recovery slopes, drawn per speaker (Hz per octave, uniform in ±300)."""
    from voice_analyser_synth.resynth.audio import _analysis_name
    zsex = d4.zeroth_sex()
    vals = {}
    for (m, split) in d4.STORES:
        ix, _, adir = d4._index((m, split))
        cfg = d4._cfg(ix)
        for p in ix["files"]:
            s = d4.speaker_of(m, p)
            with np.load(adir / _analysis_name(p)) as z:
                v = z["voiced_p"] > cfg.voiced_threshold
                so = (z["sonorant_p"] > cfg.sonorant_threshold) | v
                k = v & so & np.isfinite(z["f0"]) & (z["f0"] > 0)
                F = np.asarray(z["formants"], float)[k]
                vals.setdefault((m, s), []).append(np.stack([F[:, 0], F[:, 1], z["f0"][k]], 1))
    meta = {}
    for (m, s), v in vals.items():
        a = np.concatenate(v)
        g = np.random.default_rng([SEED, 10, zlib.crc32(f"{m}/{s}".encode())])
        meta[f"{m}/{s}"] = {"sex": d4.sex_of(m, s, zsex), "med": [float(x) for x in np.nanmedian(np.log2(a), 0)],
                            "slopes": [float(x) for x in g.uniform(-SLOPE_HZ_OCT, SLOPE_HZ_OCT, 3)]}
    return meta


def cmd_measure(out: Path):
    (out / "acc").mkdir(parents=True, exist_ok=True)
    mp = out / "speakers_meta.json"
    if not mp.exists():
        mp.write_text(json.dumps(speaker_meta()), encoding="utf-8")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    jobs = []
    for (material, split) in d4.STORES:
        ix, _, _ = d4._index((material, split))
        for fi in subset(len(ix["files"])):
            s = d4.speaker_of(material, ix["files"][fi])
            sm = meta[f"{material}/{s}"]
            jobs.append((material, split, fi, out, s, sm["sex"], sm["med"], sm["slopes"]))
    print(f"measure: {len(jobs)} recordings", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("D206_WORKERS", "12"))) as ex:
        for k, _ in enumerate(ex.map(_one, jobs, chunksize=2), 1):
            if k % 500 == 0:
                print(f"measure {k}/{len(jobs)}", flush=True)


# ---------------------------------------------------------------- cells, candidates, tracking

def candidates(Sdb):
    """Up to three dips of the residual against the ±400 Hz running median in 3.5-6.5 kHz: local minima at least 1 dB
    deep, at least 300 Hz apart, deepest first. Each (frequency, depth, width at half depth)."""
    if not np.all(np.isfinite(Sdb)):
        return []
    R = Sdb - d4.running_median(Sdb)
    band = np.flatnonzero((FRC >= SEARCH[0]) & (FRC <= SEARCH[1]))
    mins = [i for i in band if 0 < i < len(R) - 1 and R[i] < R[i - 1] and R[i] <= R[i + 1] and -R[i] >= CAND_DB]
    mins.sort(key=lambda i: R[i])
    out = []
    for i in mins:
        if all(abs(FRC[i] - FRC[j]) >= CAND_SEP for j, *_ in out):
            d = -R[i]
            a, b = i, i
            while a > 0 and R[a] < -d / 2:
                a -= 1
            while b < len(R) - 1 and R[b] < -d / 2:
                b += 1
            out.append((i, float(FRC[i]), float(d), float((b - a) * d4.DF)))
        if len(out) == MAX_CAND:
            break
    return [(f, d, w) for _, f, d, w in out]


def within_fit(spk, X, y):
    """Slopes from the speaker-demeaned data (the random-intercept model's within-speaker effects, the covariates
    centred within speaker), and each speaker's intercept, the mean of y - X b."""
    Xd, yd = X.copy(), y.copy()
    for s in np.unique(spk):
        m = spk == s
        Xd[m] -= X[m].mean(0)
        yd[m] -= y[m].mean()
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0] if len(y) > X.shape[1] else np.zeros(X.shape[1])
    a = {s: float(np.mean(y[spk == s] - X[spk == s] @ b)) for s in np.unique(spk)}
    return b, a


def track(cells, cols, b_fixed=None):
    """One candidate per cell: start from the deepest, fit, re-pick the candidate nearest the fit, refit (at most 10
    rounds). Returns the picks (index into each cell's candidates), the slopes and the intercepts."""
    X = np.array([[c[k] for k in cols] for c in cells])
    spk = np.array([c["spk"] for c in cells])
    pick = np.zeros(len(cells), int)
    b, a = None, None
    for _ in range(MAX_ROUNDS):
        y = np.array([c["cands"][p][0] for c, p in zip(cells, pick)])
        if b_fixed is None:
            b, a = within_fit(spk, X, y)
        else:
            b = np.asarray(b_fixed)
            a = {s: float(np.mean(y[spk == s] - X[spk == s] @ b)) for s in np.unique(spk)}
        pred = np.array([a[s] for s in spk]) + X @ b
        new = np.array([int(np.argmin([abs(f - pr) for f, _, _ in c["cands"]])) for c, pr in zip(cells, pred)])
        if np.array_equal(new, pick):
            break
        pick = new
    return pick, b, a


def lovo(cells, cols, b_fixed=None):
    """Leave one vowel out per speaker: that vowel's cells predicted from the speaker's other cells (its intercept) and
    the slopes fitted without them. Returns the remainders, and per speaker their RMS."""
    X = np.array([[c[k] for k in cols] for c in cells])
    y = np.array([c["f"] for c in cells])
    spk = np.array([c["spk"] for c in cells])
    vow = np.array([c["vowel"] for c in cells])
    rem, per = [], {}
    for s in np.unique(spk):
        for v in np.unique(vow[spk == s]):
            test = (spk == s) & (vow == v)
            own = (spk == s) & ~test
            if not own.any():
                continue
            b = np.asarray(b_fixed) if b_fixed is not None else within_fit(spk[~test], X[~test], y[~test])[0]
            a_s = float(np.mean(y[own] - X[own] @ b))
            r = y[test] - (a_s + X[test] @ b)
            rem += list(r)
            per.setdefault(s, []).extend(r)
    return np.array(rem), {s: float(np.sqrt(np.mean(np.square(v)))) for s, v in per.items()}


# ---------------------------------------------------------------- the report

def _db(S, C):
    return 10 * np.log10(np.maximum(S, 1e-30) / C)


def load_speakers(out):
    """Per (material, split, speaker): the summed spectra per (vowel, semitone bin) for the recording, null and
    recovery; the labelled kept frames' covariates per arm; the pause spectrum; men's stretches."""
    spk = {}
    for (material, split) in d4.STORES:
        ix, _, _ = d4._index((material, split))
        for fi, p in enumerate(ix["files"]):
            f = out / "acc" / f"{material}_{split}_{fi:05d}.npz"
            if not f.exists():
                continue
            z = dict(np.load(f))
            s = d4.speaker_of(material, p)
            d = spk.setdefault((material, split, s), {"real": {}, "null": {}, "rec": {}, "fr": {"real": [], "null": [],
                                                      "rec": []}, "pause": [], "st": [], "truth": None})
            if str(z["gated"]):
                continue
            for arm, pre in (("real", ""), ("null", "null_"), ("rec", "rec_")):
                if f"{pre}keys" not in z:
                    continue
                kp = z["keep"] if arm == "real" else z[f"{pre}keep"]
                for k, S, C in zip(z[f"{pre}keys"], z[f"{pre}S"], z[f"{pre}C"]):
                    t = d[arm].setdefault(int(k), [np.zeros(len(CI)), 0])
                    t[0] += S
                    t[1] += int(C)
                lab = z["vow"][kp] > 0
                d["fr"][arm].append(np.c_[z["vow"][kp][lab], z["sb"][kp][lab], z["cov"][kp][lab], z["F"][kp][lab]])
            d["pause"].append(z["bg"])
            if "st_S" in z:
                kc = z["cov"][z["keep"]]
                kF = z["F"][z["keep"]]
                for S, C, (a, b) in zip(z["st_S"], z["st_C"], z["st_rows"]):
                    d["st"].append({"S": _db(S, C), "cov": np.nanmedian(kc[a:b], 0), "F": np.nanmedian(kF[a:b], 0)})
            d["truth"] = (float(z["zero_f"]), np.asarray(z["slopes"]), np.asarray(z["med"]))
    return spk


def _cov_row(fr, F):
    """Cell covariates: medians of log2 F1, F2, f0 and v3.1's length; the apparent length from the median F1-F4."""
    import d202_resynth_source as d2
    c = np.nanmedian(fr, 0) if len(fr) else np.full(4, np.nan)
    Fm = np.nanmedian(F, 0) if len(F) else np.full(4, np.nan)
    La = d2.apparent_length(Fm)
    return {"lF1": float(c[0]), "lF2": float(c[1]), "lf0": float(c[2]), "lLv": float(c[3]),
            "lLa": float(np.log2(La)) if np.isfinite(La) else np.nan}


def build_cells(d, arm, spk_name):
    """The speaker's cells for one arm: vowel x f0 tercile (the speaker's terciles of its kept labelled real frames, at
    semitone resolution), at least 150 kept frames each."""
    fr_real = np.concatenate(d["fr"]["real"]) if d["fr"]["real"] else np.zeros((0, 10))
    if len(fr_real) == 0 or not d["fr"][arm]:
        return []
    edges = np.percentile(fr_real[:, 4], [100 / 3, 200 / 3])  # log2 f0 terciles
    fr = np.concatenate(d["fr"][arm])

    def terc_of_bin(b):
        return int(np.searchsorted(edges, np.log2(ST_REF * 2 ** (b / 12))))
    sums = {}
    for k, (S, C) in d[arm].items():
        v, b = divmod(k, 1000)
        t = sums.setdefault((v, terc_of_bin(b)), [np.zeros(len(CI)), 0])
        t[0] += S
        t[1] += C
    ft = np.array([terc_of_bin(int(b)) for b in fr[:, 1]])
    cells = []
    for (v, t), (S, C) in sorted(sums.items()):
        if C < MIN_CELL:
            continue
        m = (fr[:, 0] == v) & (ft == t)
        Sdb = _db(S, C)
        cells.append({"spk": spk_name, "vowel": int(v), "terc": t, "n": int(C), "Sdb": Sdb, "cands": candidates(Sdb),
                      **_cov_row(fr[m][:, 2:6], fr[m][:, 6:10])})
    return cells


def _finite(cells, cols):
    return [c for c in cells if c["cands"] and all(np.isfinite(c[k]) for k in cols)]


def run_design(cells_by_arm, cols, thr=None, b_fixed=None):
    """Track the real and null cells with one design; count the real cells against the null's 95th percentile of
    chosen depths; the model on counting cells of speakers with at least 4; the left-out-vowel remainders."""
    res = {}
    null = _finite(cells_by_arm["null"], cols)
    if thr is None:
        pk, _, _ = track(null, cols) if null else ([], None, None)
        nd = [c["cands"][p][1] for c, p in zip(null, pk)]
        thr = float(np.percentile(nd, 95)) if nd else np.nan
    res["thr"] = thr
    real = _finite(cells_by_arm["real"], cols)
    if not real:
        return res
    pk, b, a = track(real, cols, b_fixed)
    for c, p in zip(real, pk):
        c.update(f=c["cands"][p][0], depth=c["cands"][p][1], width=c["cands"][p][2], deepest=bool(p == 0),
                 count=bool(c["cands"][p][1] > thr))
    res["n_cells_all"] = len(cells_by_arm["real"])
    res["n_cells"] = len(real)
    res["share_count"] = float(np.mean([c["count"] for c in real]))
    res["share_not_deepest"] = float(np.mean([not c["deepest"] for c in real]))
    cnt = {}
    for c in real:
        if c["count"]:
            cnt.setdefault(c["spk"], []).append(c)
    use = [c for s, cs in cnt.items() if len(cs) >= MIN_CELLS for c in cs]
    res["n_spk"] = len({c["spk"] for c in use})
    res["cells"] = real
    if res["n_spk"] < 2:
        return res
    X = np.array([[c[k] for k in cols] for c in use])
    y = np.array([c["f"] for c in use])
    spk = np.array([c["spk"] for c in use])
    if b_fixed is None:
        b, a = within_fit(spk, X, y)
    else:
        b = np.asarray(b_fixed)
        a = {s: float(np.mean(y[spk == s] - X[spk == s] @ b)) for s in np.unique(spk)}
    rem, per = lovo(use, cols, b_fixed)
    res.update(b=[float(x) for x in b], a=a, use=use, rem_sd=float(np.std(rem)) if len(rem) else np.nan, per_spk=per,
               n_use=len(use))
    if b_fixed is None:
        rng = np.random.default_rng([SEED, 20, len(use)])
        sl = sorted(set(spk))
        bs = []
        for _ in range(N_BOOT):
            pick = rng.choice(len(sl), len(sl))
            rows = [(j, i) for j, si in enumerate(pick) for i in np.flatnonzero(spk == sl[si])]
            bs.append(within_fit(np.array([j for j, _ in rows]), X[[i for _, i in rows]], y[[i for _, i in rows]])[0])
        res["b_ci"] = [[float(x) for x in np.percentile(np.array(bs)[:, j], [2.5, 97.5])] for j in range(len(cols))]
    return res


def recovery(cells, cols, thr, truth):
    """The recovery renders tracked as the real ones (the pooled model); then per speaker with at least 5 counting
    cells, its own fit, its slopes against the drawn ones; the remainder SD of those fits (degrees of freedom
    corrected)."""
    rc = _finite(cells, cols)
    if not rc:
        return {}
    pk, b, _ = track(rc, cols)
    for c, p in zip(rc, pk):
        c.update(f=c["cands"][p][0], depth=c["cands"][p][1])
    errs, ssr, dof = [], 0.0, 0
    for s in sorted({c["spk"] for c in rc}):
        cs = [c for c in rc if c["spk"] == s and c["depth"] > thr]
        if len(cs) < 5:
            continue
        X = np.c_[np.ones(len(cs)), np.array([[c[k] for k in cols] for c in cs])]
        y = np.array([c["f"] for c in cs])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        ssr += float(np.sum((y - X @ coef) ** 2))
        dof += len(cs) - X.shape[1]
        tb = truth[s][1]
        errs.append([abs(coef[1 + j] - tb[j]) / max(SLOPE_REL * abs(tb[j]), SLOPE_ABS) for j in range(len(cols))])
    if not errs:
        return {"n_spk": 0}
    e = np.array(errs)
    return {"n_spk": len(errs), "slope_err_ratio_median": [float(x) for x in np.median(e, 0)],
            "slopes_ok": bool(np.all(np.median(e, 0) <= 1.0)), "rem_sd": float(np.sqrt(ssr / dof)) if dof > 0 else np.nan,
            "pooled_b": [float(x) for x in b], "mean_true_b": [float(x) for x in np.mean([truth[s][1] for s in truth], 0)]}


def cmd_report(out: Path):
    spk = load_speakers(out)
    lines = [f"D-206: the piriform zero tracked through speaker x vowel x f0-tercile cells (seed {SEED}; D-204's renders, "
             f"seed {d4.SEED}).",
             f"Cells: at least {MIN_CELL} kept frames. Candidates: up to {MAX_CAND} dips >= {CAND_DB} dB, >= {CAND_SEP:.0f} "
             f"Hz apart, in {SEARCH[0]:.0f}-{SEARCH[1]:.0f} Hz. Model: notch = speaker intercept + slopes (Hz per octave) "
             "on log2 covariates, within-speaker.", ""]
    res = {}
    rows_csv = []
    for material in ("vocalset", "zeroth"):
        meta = json.loads((out / "speakers_meta.json").read_text(encoding="utf-8"))
        for sx in ("m", "f"):
            names = vowel_names(material)
            by = {"train": {"real": [], "null": [], "rec": []}, "val": {"real": [], "null": [], "rec": []}}
            truth, pauses = {}, {}
            st = []
            for (m, split, s), d in spk.items():
                if m != material or meta[f"{m}/{s}"]["sex"] != sx:
                    continue
                for arm in ("real", "null", "rec"):
                    by[split][arm] += build_cells(d, arm, s)
                if d["truth"] is not None:
                    truth[s] = d["truth"]
                if d["pause"]:
                    pauses[s] = 10 * np.log10(np.mean(d["pause"], 0))
                if split == "train":
                    st += [dict(x, spk=s) for x in d["st"]]
            tr = by["train"]
            if not tr["real"]:
                continue
            sxn = {"m": "men", "f": "women"}[sx]
            out_r = {}
            main = run_design(tr, DESIGNS["main"])
            out_r["main"] = {k: v for k, v in main.items() if k not in ("cells", "use", "a", "per_spk")}
            r1 = main.get("share_count", 0) >= 0.5
            r2 = bool(np.isfinite(main.get("rem_sd", np.nan)) and main["rem_sd"] <= REM_BAR)
            rec = recovery(tr["rec"], DESIGNS["main"], main["thr"], truth)
            r3 = bool(rec.get("slopes_ok", False) and np.isfinite(rec.get("rem_sd", np.nan)) and rec["rem_sd"] <= REC_REM_BAR)
            out_r["recovery"] = rec
            verdict = "DYNAMIC PRIOR" if (r1 and r2 and r3 and main.get("n_spk", 0) >= 2) else "NOT MEASURABLE"
            a = main.get("a", {})
            ia = np.array(list(a.values())) if a else np.array([])
            iqr = float(np.subtract(*np.percentile(ia, [75, 25]))) if len(ia) >= 2 else np.nan
            ch_pause = sum(1 for s, a_s in a.items() if s in pauses and any(abs(f - a_s) <= 150.0 and dd > main["thr"]
                                                                          for f, dd, _ in candidates(pauses[s])))
            out_r.update(r1=r1, r2=r2, r3=r3, verdict=verdict, intercept_iqr=iqr, channel_pause_n=ch_pause,
                         intercepts=[float(x) for x in np.percentile(ia, [25, 50, 75])] if len(ia) else [],
                         intercept_sd=float(np.std(ia)) if len(ia) else np.nan)
            cols = DESIGNS["main"]
            lines += [f"{material}, {sxn} (training: {len({c['spk'] for c in tr['real']})} speakers, {main.get('n_cells_all', 0)} "
                      f"cells, {main.get('n_cells', 0)} with candidates):",
                      f"  null: 95th percentile of chosen depths {main['thr']:.2f} dB",
                      f"  rule 1: counting cells {main.get('share_count', np.nan):.2f} -> {'holds' if r1 else 'fails'}",
                      f"  model on {main.get('n_use', 0)} counting cells of {main.get('n_spk', 0)} speakers (>= {MIN_CELLS} "
                      "counting cells each):"]
            if "b" in main:
                lines.append("    slopes (Hz/oct, 95 % speaker bootstrap): " + "; ".join(
                    f"{k[1:]} {b:+.0f} [{lo:+.0f}, {hi:+.0f}]" for k, b, (lo, hi) in zip(cols, main["b"], main["b_ci"])))
                lines.append(f"    intercepts: median {out_r['intercepts'][1]:.0f} Hz [IQR {out_r['intercepts'][0]:.0f}-"
                             f"{out_r['intercepts'][2]:.0f}], SD {out_r['intercept_sd']:.0f} Hz")
            lines.append(f"  rule 2: left-out-vowel remainder SD {main.get('rem_sd', np.nan):.0f} Hz -> "
                         f"{'holds' if r2 else 'fails'}")
            if rec.get("n_spk"):
                lines.append(f"  rule 3: recovery over {rec['n_spk']} speakers: slope error / tolerance, median "
                             + ", ".join(f"{k[1:]} {x:.2f}" for k, x in zip(cols, rec["slope_err_ratio_median"]))
                             + f"; remainder SD {rec['rem_sd']:.0f} Hz -> {'holds' if r3 else 'fails'}")
                lines.append(f"    (reported: pooled slopes on the recovery {', '.join(f'{x:+.0f}' for x in rec['pooled_b'])};"
                             f" mean drawn {', '.join(f'{x:+.0f}' for x in rec['mean_true_b'])})")
            else:
                lines.append("  rule 3: no speaker with 5 counting recovery cells -> fails")
            lines.append(f"  channel: intercepts' IQR {iqr:.0f} Hz{' (FLAG)' if np.isfinite(iqr) and iqr < 50 else ''}; "
                         f"pause spectrum dip within 150 Hz of the intercept in {ch_pause} of {len(a)} speakers"
                         + (" (FLAG)" if a and ch_pause > 0.5 * len(a) else ""))
            lines.append(f"  -> {verdict}")
            # reported
            lines.append(f"  reported: cells where the tracked candidate isn't the deepest {main.get('share_not_deepest', np.nan):.2f}")
            null_full = run_design({"real": [dict(c) for c in tr["null"]], "null": tr["null"]}, cols, thr=-np.inf)
            lines.append(f"  reported: the null tracked as real, left-out-vowel remainder SD {null_full.get('rem_sd', np.nan):.0f} Hz "
                         f"(all cells counted)")
            if "use" in main:
                off = {}
                for c in main["use"]:
                    off.setdefault(c["vowel"], []).append((c["f"] - a[c["spk"]], c["lF1"], c["lF2"]))
                lines.append("  reported: per vowel, mean offset from the speaker intercept (Hz) [median F1, F2]: " + "; ".join(
                    f"{names[v - 1]} {np.mean([o for o, _, _ in xs]):+.0f} [{2 ** np.median([x for _, x, _ in xs]):.0f}, "
                    f"{2 ** np.median([x for _, _, x in xs]):.0f}] (n {len(xs)})" for v, xs in sorted(off.items())))
                for c in main["cells"]:
                    rows_csv.append({"material": material, "split": "train", "sex": sx, "speaker": c["spk"],
                                     "vowel": names[c["vowel"] - 1], "tercile": c["terc"], "n": c["n"], "f": c["f"],
                                     "depth": c["depth"], "width": c["width"], "count": c["count"], "deepest": c["deepest"],
                                     **{k: c[k] for k in COVS}})
            # men's stretches
            if sx == "m" and st and "b" in main:
                errs, deep = [], []
                for x in st:
                    if x["spk"] not in a:
                        continue
                    cv = {"lF1": x["cov"][0], "lF2": x["cov"][1], "lf0": x["cov"][2]}
                    if not all(np.isfinite(list(cv.values()))):
                        continue
                    pred = a[x["spk"]] + sum(b * cv[k] for k, b in zip(cols, main["b"]))
                    cd = candidates(x["S"])
                    if not cd:
                        continue
                    f, dd, _ = min(cd, key=lambda t: abs(t[0] - pred))
                    errs.append(f - pred)
                    deep.append(dd)
                if errs:
                    lines.append(f"  reported: steady stretches ({len(errs)} with candidates): nearest candidate minus the "
                                 f"cell model, median |.| {np.median(np.abs(errs)):.0f} Hz, within 150 Hz "
                                 f"{np.mean(np.abs(errs) <= 150):.2f}; median depth {np.median(deep):.1f} dB")
            # replicate
            va = by["val"]
            if va["real"] and "b" in main:
                rep = run_design(va, cols, thr=main["thr"], b_fixed=main["b"])
                if "a" in rep:
                    ra = np.array(list(rep["a"].values()))
                    lines.append(f"  replicate (validation, {rep['n_spk']} speakers): remainder SD with the training slopes "
                                 f"{rep['rem_sd']:.0f} Hz; intercepts median {np.median(ra):.0f} Hz ("
                                 f"{np.mean((ra >= out_r['intercepts'][0]) & (ra <= out_r['intercepts'][2])):.2f} inside the "
                                 "training IQR)")
                    out_r["replicate"] = {"n_spk": rep["n_spk"], "rem_sd": rep["rem_sd"], "intercepts": ra.tolist()}
                else:
                    lines.append(f"  replicate: fewer than 2 validation speakers with {MIN_CELLS} counting cells")
            # length comparison
            lines.append("  reported, length in place of the vowel (left-out-vowel remainder SD; paired by speaker against "
                         "the main model, mean difference of per-speaker RMS, 95 % bootstrap):")
            out_r["designs"] = {}
            for nm, dc in DESIGNS.items():
                if nm == "main":
                    continue
                rr = run_design(tr, dc)
                ent = {k: v for k, v in rr.items() if k not in ("cells", "use", "a", "per_spk")}
                txt = f"    {nm} ({', '.join(k[1:] for k in dc)}): null p95 {rr['thr']:.2f} dB, counting {rr.get('share_count', np.nan):.2f}"
                if "b" in rr:
                    txt += (f", slopes " + ", ".join(f"{k[1:]} {b:+.0f} [{lo:+.0f}, {hi:+.0f}]"
                                                     for k, b, (lo, hi) in zip(dc, rr["b"], rr["b_ci"]))
                            + f", remainder SD {rr['rem_sd']:.0f} Hz")
                    common = sorted(set(rr["per_spk"]) & set(main.get("per_spk", {})))
                    if len(common) >= 3:
                        dlt = np.array([rr["per_spk"][s] - main["per_spk"][s] for s in common])
                        g = np.random.default_rng([SEED, 30, len(common)])
                        bs = [np.mean(dlt[g.choice(len(dlt), len(dlt))]) for _ in range(N_BOOT)]
                        lo, hi = np.percentile(bs, [2.5, 97.5])
                        ent["paired"] = {"n": len(common), "mean_diff": float(dlt.mean()), "ci": [float(lo), float(hi)]}
                        txt += f"; vs main {dlt.mean():+.0f} Hz [{lo:+.0f}, {hi:+.0f}] over {len(common)} speakers"
                out_r["designs"][nm] = ent
                lines.append(txt)
            lines.append("")
            res[f"{material}_{sx}"] = out_r
    (out / "d206.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d206.json").write_text(json.dumps(res, default=float, indent=1), encoding="utf-8")
    if rows_csv:
        with open(out / "cells.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rows_csv[0]))
            w.writeheader()
            w.writerows(rows_csv)
    print("\n".join(lines))


def main():
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    {"vtl": cmd_vtl, "measure": cmd_measure, "report": cmd_report}[cmd](out)


if __name__ == "__main__":
    main()
