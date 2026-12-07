r"""D-204: the piriform fossa zero in real voices, measured on training voices to set a synthesis prior. See decisions.md.

    python d204_piriform.py labels OUT [ALIGN_CACHE]  Zeroth phone alignments for the store files: copied from
                                                      minimal-pairs' alignment cache (default below) into OUT/align/;
                                                      the files it lacks are listed in OUT/align_missing.txt
    python d204_piriform.py align OUT                 MFA for the files in OUT/align_missing.txt (vendored, below)
    python d204_piriform.py measure OUT               per recording: the real recording, the null and the recovery
                                                      render, accumulated into OUT/acc/ (CPU, a process pool)
    python d204_piriform.py report OUT                the speaker spectra, notches, rules: OUT/d204.txt, .json, speakers.csv

The MFA path (corpus preparation, the `mfa align` call and its arguments, the long-vowel phone map, the TextGrid
reading) is vendored from Hannah's minimal-pairs (github.com/hannahsq/minimal-pairs, `parser/src/minimal_pairs_parser/
alignment.py` and `parser/examples/korean/parser.patched.json`, at ade5c82), so the labels can be rebuilt without it.
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SEED = int(os.environ.get("D204_SEED", 5204))  # registered: 5204 (smoke tests set another through the environment)
STORES = {  # (material, split): (store, audio root, analysis dir)
    ("vocalset", "train"): ("data/resynth/vocalset_train_d16k", "data/vocalset",
                            "data/resynth/analysis/vocalset/bd90516ef923d592"),
    ("vocalset", "val"): ("data/resynth/vocalset_val_d16k", "data/vocalset",
                          "data/resynth/analysis/vocalset/bd90516ef923d592"),
    ("zeroth", "train"): ("data/resynth/zeroth_korean_train_d16k", "C:/github/datasets/zeroth_korean",
                          "data/resynth/analysis/zeroth_korean/bd90516ef923d592"),
    ("zeroth", "val"): ("data/resynth/zeroth_korean_val_d16k", "C:/github/datasets/zeroth_korean",
                        "data/resynth/analysis/zeroth_korean/bd90516ef923d592"),
}
ZEROTH = Path("C:/github/datasets/zeroth_korean")
GRID = Path("cache/d202/chimera_grid.npz")  # D-202's CHIMERA grid: `fit_source` reads it (only its LF fit is used here)
FS, HOP, WIN, NFFT = 16000, 160, 640, 2048
FR = np.fft.rfftfreq(NFFT, 1 / FS)
DF = FR[1]
NORM_BAND = (300.0, 3000.0)
GATE_BAND = (3000.0, 7000.0)
GATE_DB = 10.0
PAUSE_PCT = 20.0
MIN_PAUSE = 20
MIN_KEPT = 500
SEARCH = (3500.0, 6500.0)
TREND_HZ = 400.0
HALF_SEARCH_HZ = 500.0
DETECT_HZ = 100.0
DEPTH_MATCH_DB = 3.0
# labels: 0 unlabelled, 1 front, 2 back, 3 open, 4 another phone
FRONT, BACK, OPEN = {"i", "e", "ɛ"}, {"u", "o", "ʌ", "ɨ"}, {"ɐ", "a"}  # korean_mfa writes /ɯ/ as ɨ
VS_VOWEL = {"e": 1, "i": 1, "o": 2, "u": 2, "a": 3}
GROUPS = ("all", "lab0", "lab1", "lab2", "lab3", "lab4", "f2lo", "f2hi")

# minimal-pairs' Korean aligner settings (parser.patched.json), vendored
MFA_CMD = os.environ.get("D204_MFA", "C:/github/.conda/run-mfa.cmd")
MFA_DICT = os.environ.get("D204_MFA_DICT", "C:/github/minimal-pairs/data/ko/korean_mfa_patched.dict")
MFA_ARGS = ["--clean", "--output_format", "long_textgrid", "--no_tokenization", "--use_mp", "-j", "4"]
PHONE_MAP = {"ʌː": "ʌ", "iː": "i", "oː": "o", "uː": "u", "ɨː": "ɨ", "eː": "e", "ɛː": "ɛ"}
SILENCE = frozenset({"", "sil", "sp", "<eps>", "<sil>"})
ALIGN_CACHE = Path("C:/github/minimal-pairs/data/cache/align")


# ---------------------------------------------------------------- stores, speakers, labels

def _index(key):
    store, root, adir = STORES[key]
    ix = json.loads((Path(store) / "index.json").read_text(encoding="utf-8"))
    return ix, Path(root), Path(adir)


def _cfg(ix):
    from voice_analyser_synth.resynth.render import ResynthConfig
    from voice_analyser_synth.resynth.tracks import PerturbConfig
    rc = dict(ix["resynth_config"])
    pc = {k: tuple(v) if isinstance(v, list) else v for k, v in rc.pop("perturb").items()}
    return ResynthConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in rc.items()}, perturb=PerturbConfig(**pc))


def zeroth_sex() -> dict:
    """{speaker id: 'f' | 'm'} from AUDIO_INFO's SPEAKERID and SEX columns only (never the names)."""
    out = {}
    with open(ZEROTH / "AUDIO_INFO", encoding="utf-8", errors="replace") as f:
        cols = [c.strip() for c in f.readline().rstrip("\n").split("|")]
        si, xi = cols.index("SPEAKERID"), cols.index("SEX")
        for line in f:
            p = [c.strip() for c in line.rstrip("\n").split("|")]
            if len(p) > max(si, xi):
                out[p[si]] = {"F": "f", "M": "m", "f": "f", "m": "m"}.get(p[xi], "?")
    return out


def speaker_of(material: str, path: str) -> str:
    return path.split("/")[1] if material == "vocalset" else path.split("/")[2]


def sex_of(material: str, speaker: str, zsex: dict) -> str:
    if material == "vocalset":
        return "f" if speaker.startswith("female") else "m"
    return zsex.get(speaker, "?")


def stem_of(path: str) -> str:
    return Path(path).name.split(".")[0]


def frame_labels(material: str, path: str, n: int, align_dir: Path) -> np.ndarray:
    """Per 10 ms frame (frame i at i * 10 ms): 0 unlabelled, 1 front, 2 back, 3 open, 4 another phone."""
    lab = np.zeros(n, np.int8)
    if material == "vocalset":
        lab[:] = VS_VOWEL.get(stem_of(path).split("_")[-1], 0)
        return lab
    p = align_dir / f"{stem_of(path)}.json"
    if not p.exists():
        return lab
    a = json.loads(p.read_text(encoding="utf-8"))
    t = np.arange(n) * HOP / FS
    for w in a["words"]:
        for ph, s, e in w[3]:
            code = 1 if ph in FRONT else 2 if ph in BACK else 3 if ph in OPEN else 4
            lab[(t >= s) & (t < e)] = code
    return lab


# ---------------------------------------------------------------- labels: minimal-pairs' cache, else MFA (vendored)

def cmd_labels(out: Path, cache: Path = ALIGN_CACHE):
    ad = out / "align"
    ad.mkdir(parents=True, exist_ok=True)
    want = {}
    for split in ("train", "val"):
        ix, _, _ = _index(("zeroth", split))
        for p in ix["files"]:
            want[stem_of(p)] = p
    have = {s for s in want if (ad / f"{s}.json").exists()}
    if len(have) < len(want) and cache.exists():
        for p in cache.glob("*.json"):
            a = json.loads(p.read_text(encoding="utf-8")).get("alignment")
            if a is None or a["utterance_id"] not in want or a["utterance_id"] in have:
                continue
            a["source"] = f"minimal-pairs cache {p.name}"
            (ad / f"{a['utterance_id']}.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
            have.add(a["utterance_id"])
    missing = sorted(set(want) - have)
    (out / "align_missing.txt").write_text("".join(f"{want[s]}\n" for s in missing), encoding="utf-8")
    print(f"labels: {len(have)} of {len(want)} Zeroth store files aligned; {len(missing)} missing", flush=True)


def _transcript(path: str) -> str | None:
    """Zeroth's transcript for a file: its chapter's <speaker>_<chapter>.trans.txt."""
    d = ZEROTH / Path(path).parent
    stem = stem_of(path)
    for t in d.glob("*.trans.txt"):
        for line in t.read_text(encoding="utf-8").splitlines():
            k, _, text = line.partition(" ")
            if k == stem:
                return text.strip()
    return None


def read_textgrid(path: Path) -> dict:
    """Long-format TextGrid: {tier: [(start, end, label)]}."""
    t = path.read_text(encoding="utf-8")
    tiers = {}
    for blk in re.split(r"item \[\d+\]:", t)[1:]:
        name = re.search(r'name = "([^"]*)"', blk).group(1)
        iv = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', blk)
        tiers[name] = [(float(a), float(b), x) for a, b, x in iv]
    return tiers


def cmd_align(out: Path):
    """minimal-pairs' MfaAligner for the missing files: 16 kHz WAVs and .lab transcripts, one folder per speaker; `mfa
    align` with its Korean arguments; words with their phones (silences dropped, long vowels mapped)."""
    import soundfile as sf
    from voice_analyser_synth.resynth.audio import load_audio
    missing = [p for p in (out / "align_missing.txt").read_text(encoding="utf-8").splitlines() if p]
    if not missing:
        print("align: nothing missing", flush=True)
        return
    work = out / "mfa"
    corpus, aligned = work / "corpus", work / "aligned"
    for p in missing:
        text = _transcript(p)
        if text is None:
            print(f"align: no transcript for {p}", flush=True)
            continue
        d = corpus / speaker_of("zeroth", p)
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / f"{stem_of(p)}.wav", np.clip(load_audio(ZEROTH / p), -1, 1), FS, subtype="PCM_16")
        (d / f"{stem_of(p)}.lab").write_text(text + "\n", encoding="utf-8")
    rc = subprocess.run([MFA_CMD, "align", str(corpus), MFA_DICT, "korean_mfa", str(aligned), *MFA_ARGS]).returncode
    if rc:  # MFA exits 1 when it can align none of the files (beam failures); those stay unlabelled, and are counted
        print(f"align: mfa exited {rc}", flush=True)
    n = 0
    for tg in sorted(aligned.rglob("*.TextGrid")) if aligned.exists() else []:
        tiers = read_textgrid(tg)
        words = []
        for ws, we, wl in tiers.get("words", []):
            if wl in SILENCE:
                continue
            phs = [[PHONE_MAP.get(pl, pl), ps, pe] for ps, pe, pl in tiers.get("phones", [])
                   if ws <= (ps + pe) / 2 <= we and pl not in SILENCE]
            words.append([wl, ws, we, phs])
        a = {"utterance_id": tg.stem, "confidence": None, "words": words, "source": "MFA (d204 align)"}
        (out / "align" / f"{tg.stem}.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
        n += 1
    print(f"align: {n} of {len(missing)} aligned", flush=True)


# ---------------------------------------------------------------- the measure

def stft_power(x: np.ndarray, n_frames: int) -> np.ndarray:
    """(n_frames, NFFT/2+1) power, 40 ms Hann centred on frame i at i * HOP."""
    xp = np.pad(np.asarray(x, float), (WIN // 2, WIN + n_frames * HOP))
    w = np.hanning(WIN)
    out = np.empty((n_frames, len(FR)))
    for a in range(0, n_frames, 500):
        idx = np.arange(a, min(a + 500, n_frames))[:, None] * HOP + np.arange(WIN)[None]
        out[a:a + 500] = np.abs(np.fft.rfft(xp[idx] * w, NFFT, axis=1)) ** 2
    return out


def _band(lo, hi):
    return (FR >= lo) & (FR <= hi)


def accumulate(x, masks, lab, f2, f2_split):
    """One recording's sums over its kept frames. masks: (voiced-sonorant-with-f0, pause candidates) per frame."""
    keep_vs, nonson = masks
    n = len(keep_vs)
    P = stft_power(x, n)
    e = P.sum(1)
    pause = nonson & (e <= np.percentile(e, PAUSE_PCT))
    res = {"n_vs": int(keep_vs.sum()), "n_pause": int(pause.sum())}
    if pause.sum() < MIN_PAUSE:
        res["gated"] = "pauses"
        return res
    B = P[pause].mean(0)
    Ps = np.maximum(P[keep_vs] - B[None], 0.0)
    gb, nb = _band(*GATE_BAND), _band(*NORM_BAND)
    keep = Ps[:, gb].sum(1) >= 10 ** (GATE_DB / 10) * B[gb].sum()
    norm = Ps[:, nb].sum(1)
    keep &= norm > 0
    Ps = Ps[keep] / norm[keep, None]
    lv, f2v = lab[keep_vs][keep], f2[keep_vs][keep]
    hi = f2v >= f2_split
    G = np.zeros((len(GROUPS), len(FR)))
    C = np.zeros(len(GROUPS))
    sel = {"all": np.ones(len(Ps), bool), **{f"lab{k}": lv == k for k in range(5)}, "f2lo": ~hi & np.isfinite(f2v),
           "f2hi": hi}
    for gi, g in enumerate(GROUPS):
        G[gi], C[gi] = Ps[sel[g]].sum(0), sel[g].sum()
    agree = np.array([[np.sum((lv == 1) & ~hi), np.sum((lv == 1) & hi)], [np.sum((lv == 2) & ~hi), np.sum((lv == 2) & hi)]])
    res.update(gated="", bg=B, G=G, C=C, agree=agree, n_kept=int(keep.sum()))
    return res


def shaped_noise(bg, n, rng):
    """Gaussian noise whose STFT power matches bg (per bin), so a render carries the recording's background."""
    w = rng.standard_normal(n)
    Pw = stft_power(w, n // HOP + 1).mean(0)
    W = np.fft.rfft(w)
    W *= np.interp(np.fft.rfftfreq(n, 1 / FS), FR, np.sqrt(bg / np.maximum(Pw, 1e-30)))
    return np.fft.irfft(W, n)


def zero_draw(material, speaker):
    g = np.random.default_rng([SEED, 9, zlib.crc32(f"{material}/{speaker}".encode())])
    fz = float(np.exp(g.uniform(np.log(3800), np.log(5500))))
    bz = float(np.exp(g.uniform(np.log(80), np.log(400))))
    return fz, bz


def renders(audio, an, cfg, key, grid_d, bg, zero, keep_vs):
    """The null (no zero) and the recovery render (one zero-pole pair added), D-202's arm B source on the recording's
    unperturbed tracks, each plus the recording's background as shaped noise."""
    import d059_realness as d9
    import d202_resynth_source as d2
    from voice_analyser_synth.resynth.render import _ramp_mask, refilter, source_from_audio
    from voice_analyser_synth.resynth.tracks import perturb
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
    g = np.random.default_rng([SEED, *key, 1])
    rngs = {"jitter": float(g.uniform(*cfg2.jitter)), "shimmer": float(g.uniform(*cfg2.shimmer_db)),
            "synth": np.random.default_rng([SEED, *key, 2])}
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
    ex = p["extras"]
    ex1 = {"extra_pole_f": np.r_[ex["extra_pole_f"], zero[0] + 300.0], "extra_pole_b": np.r_[ex["extra_pole_b"], 300.0],
           "extra_zero_f": np.r_[ex["extra_zero_f"], zero[0]], "extra_zero_b": np.r_[ex["extra_zero_b"], zero[1]]}
    y0 = refilter(s, p["formants"], p["bandwidths"], ex)[:n]
    y1 = refilter(s, p["formants"], p["bandwidths"], ex1)[:n]
    gs = level_gain(y0, audio, keep_vs)  # one gain curve for both, so the inserted zero is untouched
    noise = shaped_noise(bg, n, np.random.default_rng([SEED, *key, 4]))
    return y0 * gs + noise, y1 * gs + noise, {"lf_rd": fit["lf_rd"], "length_cm": L}


def level_gain(y, ref, frames):
    """Per-sample gain matching y's 0.3-3 kHz power to ref's on the given frames (per 10 ms frame, median of 5,
    interpolated between frames and held outside them)."""
    from scipy.ndimage import median_filter
    nf = len(frames)
    nb = _band(*NORM_BAND)
    py, pr = stft_power(y, nf)[:, nb].sum(1), stft_power(ref, nf)[:, nb].sum(1)
    g = np.where(frames & (py > 0), np.sqrt(pr / np.maximum(py, 1e-30)), np.nan)
    ok = np.isfinite(g)
    if not ok.any():
        return np.ones(len(y))
    g = median_filter(np.interp(np.arange(nf), np.flatnonzero(ok), g[ok]), 5, mode="nearest")
    return np.interp(np.arange(len(y)) / HOP, np.arange(nf), g)


def _one(args):
    material, split, fi, out, f2_split, speaker = args
    dst = out / "acc" / f"{material}_{split}_{fi:05d}.npz"
    if dst.exists():
        return
    from voice_analyser_synth.resynth.audio import _analysis_name, load_audio
    ix, root, adir = _index((material, split))
    cfg = _cfg(ix)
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
    masks = (keep_vs, ~voiced & ~sonorant)
    f2 = np.asarray(an["formants"], float)[:, 1]
    lab = frame_labels(material, path, n, out / "align")
    r = accumulate(audio, masks, lab, f2, f2_split)
    save = {"gated": r["gated"], "n_vs": r["n_vs"], "n_pause": r["n_pause"]}
    if not r["gated"]:
        save.update(bg=r["bg"], G=r["G"], C=r["C"], agree=r["agree"], n_kept=r["n_kept"])
        F = np.asarray(an["formants"], float)[keep_vs][:, :4]
        save.update(F_med=np.nanmedian(F, 0) if len(F) else np.full(4, np.nan),
                    f0_med=float(np.median(f0[keep_vs])) if keep_vs.any() else np.nan)
        zero = zero_draw(material, speaker)
        key = (list(STORES).index((material, split)), fi)
        y0, y1, info = renders(audio, an, cfg, key, dict(np.load(GRID)), r["bg"], zero, keep_vs)
        lab0 = np.zeros(n, np.int8)
        r0 = accumulate(y0, masks, lab0, f2, f2_split)
        r1 = accumulate(y1, masks, lab0, f2, f2_split)
        for k, rr in (("null", r0), ("rec", r1)):
            if rr["gated"]:
                save[f"{k}_gated"] = rr["gated"]
            else:
                save.update({f"{k}_G": rr["G"][0], f"{k}_C": rr["C"][0], f"{k}_kept": rr["n_kept"]})
        lvl = lambda y: float(np.median(stft_power(y, n)[keep_vs][:, _band(*NORM_BAND)].sum(1)))  # noqa: E731
        save.update(zero_f=zero[0], zero_b=zero[1], lf_rd=info["lf_rd"], length_cm=info["length_cm"],
                    null_level_db=10 * np.log10(lvl(y0) / lvl(audio)) if keep_vs.any() else np.nan)
    np.savez(dst, **save)


def speaker_f2(material, zsex):
    """Per speaker: median tracked F2 over voiced sonorant frames with f0 (the split point), and the sex."""
    from voice_analyser_synth.resynth.audio import _analysis_name
    vals, sex = {}, {}
    for (m, split) in STORES:
        if m != material:
            continue
        ix, _, adir = _index((m, split))
        cfg = _cfg(ix)
        for p in ix["files"]:
            spk = speaker_of(m, p)
            with np.load(adir / _analysis_name(p)) as z:
                v = z["voiced_p"] > cfg.voiced_threshold
                s = (z["sonorant_p"] > cfg.sonorant_threshold) | v
                k = v & s & np.isfinite(z["f0"]) & (z["f0"] > 0)
                vals.setdefault(spk, []).append(np.asarray(z["formants"], float)[k, 1])
            sex[spk] = sex_of(m, spk, zsex)
    return {s: float(np.nanmedian(np.concatenate(v))) for s, v in vals.items()}, sex


def cmd_measure(out: Path):
    (out / "acc").mkdir(parents=True, exist_ok=True)
    zsex = zeroth_sex()
    jobs, meta = [], {}
    for material in ("vocalset", "zeroth"):
        f2s, sex = speaker_f2(material, zsex)
        meta[material] = {"f2_split": f2s, "sex": sex}
        for split in ("train", "val"):
            ix, _, _ = _index((material, split))
            for fi, p in enumerate(ix["files"]):
                spk = speaker_of(material, p)
                jobs.append((material, split, fi, out, f2s[spk], spk))
    (out / "speakers_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    lim = int(os.environ.get("D204_LIMIT", "0"))  # smoke tests: the first N jobs of each store
    if lim:
        by = {}
        for j in jobs:
            by.setdefault((j[0], j[1]), []).append(j)
        jobs = [j for v in by.values() for j in v[:lim]]
    print(f"measure: {len(jobs)} recordings", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("D204_WORKERS", "12"))) as ex:
        for k, _ in enumerate(ex.map(_one, jobs, chunksize=2), 1):
            if k % 200 == 0:
                print(f"measure {k}/{len(jobs)}", flush=True)


# ---------------------------------------------------------------- notches and the report

def running_median(S):
    from scipy.ndimage import median_filter
    half = int(round(TREND_HZ / DF))
    return median_filter(S, size=2 * half + 1, mode="nearest")


def notch(S, lo=SEARCH[0], hi=SEARCH[1]):
    """(frequency, depth dB, width Hz) of the deepest point of S minus its ±400 Hz running median in lo-hi."""
    if not np.all(np.isfinite(S)):
        return np.nan, np.nan, np.nan
    R = S - running_median(S)
    band = np.flatnonzero((FR >= lo) & (FR <= hi))
    if len(band) == 0:
        return np.nan, np.nan, np.nan
    i = band[np.argmin(R[band])]
    d = -R[i]
    if d <= 0:
        return float(FR[i]), float(d), np.nan
    a = i
    while a > 0 and R[a] < -d / 2:
        a -= 1
    b = i
    while b < len(R) - 1 and R[b] < -d / 2:
        b += 1
    return float(FR[i]), float(d), float((b - a) * DF)


def depth_at(S, f):
    """Depth of S's residual at its lowest point within ±DETECT_HZ of f."""
    R = S - running_median(S)
    m = np.abs(FR - f) <= DETECT_HZ
    return float(-R[m].min())


def _db(G, C):
    return 10 * np.log10(G / C) if C > 0 and np.all(G > 0) else np.full(len(FR), np.nan)


def cmd_report(out: Path):
    from scipy.stats import spearmanr
    meta = json.loads((out / "speakers_meta.json").read_text(encoding="utf-8"))
    spk = {}
    n_gated = {}
    for (material, split) in STORES:
        ix, _, _ = _index((material, split))
        for fi, p in enumerate(ix["files"]):
            f = out / "acc" / f"{material}_{split}_{fi:05d}.npz"
            if not f.exists():
                continue
            z = dict(np.load(f))
            s = speaker_of(material, p)
            k = (material, split, s)
            d = spk.setdefault(k, {"G": np.zeros((len(GROUPS), len(FR))), "C": np.zeros(len(GROUPS)),
                                   "null_G": np.zeros(len(FR)), "null_C": 0.0, "rec_G": np.zeros(len(FR)), "rec_C": 0.0,
                                   "pause": np.zeros(len(FR)), "n_pause_rec": 0, "agree": np.zeros((2, 2)), "n_rec": 0,
                                   "n_rec_kept": 0, "F": [], "f0": [], "w": [], "lvl": [], "tech": {}})
            d["n_rec"] += 1
            if str(z["gated"]):
                n_gated[(material, split)] = n_gated.get((material, split), 0) + 1
                continue
            d["n_rec_kept"] += 1
            d["G"] += z["G"]
            d["C"] += z["C"]
            d["agree"] += z["agree"]
            nb = _band(*NORM_BAND)
            d["pause"] += z["bg"] / z["bg"][nb].sum()
            d["n_pause_rec"] += 1
            d["F"].append(z["F_med"])
            d["f0"].append(float(z["f0_med"]))
            d["w"].append(float(z["n_kept"]))
            d["lvl"].append(float(z["null_level_db"]))
            for kk in ("null", "rec"):
                if f"{kk}_G" in z:
                    d[f"{kk}_G"] += z[f"{kk}_G"]
                    d[f"{kk}_C"] += float(z[f"{kk}_C"])
            d["zero"] = (float(z["zero_f"]), float(z["zero_b"]))
            if material == "vocalset":
                t = p.split("/")[2]
                tg = d["tech"].setdefault(t, [np.zeros(len(FR)), 0.0])
                tg[0] += z["G"][0]
                tg[1] += float(z["C"][0])
    rows = []
    for (material, split, s), d in sorted(spk.items()):
        S = _db(d["G"][0], d["C"][0])
        f, dep, wid = notch(S)
        r = {"material": material, "split": split, "speaker": s, "sex": meta[material]["sex"].get(s, "?"),
             "n_rec": d["n_rec"], "n_rec_kept": d["n_rec_kept"], "n_kept": int(d["C"][0]), "f": f, "depth": dep, "width": wid}
        w = np.array(d["w"])
        if len(w):
            Fm = np.array(d["F"])
            Fw = np.array([np.average(Fm[np.isfinite(Fm[:, j]), j], weights=w[np.isfinite(Fm[:, j])])
                           if np.isfinite(Fm[:, j]).any() else np.nan for j in range(4)])
            import d202_resynth_source as d2
            r["length_cm"] = d2.apparent_length(Fw)
            r["f0_med"] = float(np.average(np.array(d["f0"]), weights=w))
            r["null_level_db"] = float(np.nanmedian(d["lvl"]))
        for nm, a, b in (("lab", "lab1", "lab2"), ("f2", "f2lo", "f2hi")):
            fs = []
            for g in (a, b):
                gi = GROUPS.index(g)
                Sg = _db(d["G"][gi], d["C"][gi])
                fs.append(notch(Sg, f - HALF_SEARCH_HZ, f + HALF_SEARCH_HZ)[0] if np.isfinite(f) and d["C"][gi] >= 100
                          else np.nan)
                r[f"n_{g}"] = int(d["C"][gi])
            r[f"df_{nm}"] = abs(fs[0] - fs[1]) if np.all(np.isfinite(fs)) else np.nan
        ag = d["agree"]
        tot = ag.sum()
        r["split_agree"] = float((ag[0, 1] + ag[1, 0]) / tot) if tot else np.nan  # front in the high-F2 half, back in the low
        vi = [GROUPS.index(g) for g in ("lab1", "lab2", "lab3")]
        Sv = _db(d["G"][vi].sum(0), d["C"][vi].sum())
        r["f_vowels"], r["depth_vowels"], _ = notch(Sv) if material == "zeroth" else (np.nan, np.nan, np.nan)
        Sp = 10 * np.log10(d["pause"] / d["n_pause_rec"]) if d["n_pause_rec"] else np.full(len(FR), np.nan)
        r["f_pause"], r["depth_pause"], _ = notch(Sp)
        Sn = _db(d["null_G"], d["null_C"])
        r["null_f"], r["null_depth"], _ = notch(Sn)
        Sr = _db(d["rec_G"], d["rec_C"])
        if "zero" in d and np.all(np.isfinite(Sr)):
            fz, bz = d["zero"]
            fr_, dr_, _ = notch(Sr)
            r.update(zero_f=fz, zero_b=bz, rec_f=fr_, rec_detect=bool(abs(fr_ - fz) <= DETECT_HZ),
                     rec_err=fr_ - fz, rec_depth_at=depth_at(Sr, fz))
        r["tech"] = {t: notch(_db(g, c))[0] for t, (g, c) in d["tech"].items() if c >= 200}
        rows.append(r)

    lines = ["D-204: the piriform fossa zero, measured on training voices (prior) and validation voices (replicate).",
             f"Seed {SEED}. Notch: deepest point of the speaker spectrum minus its ±{TREND_HZ:.0f} Hz running median in "
             f"{SEARCH[0]:.0f}-{SEARCH[1]:.0f} Hz. Speakers with at least {MIN_KEPT} kept frames enter the rules.", ""]
    lines.append("Recordings left out by the noise gate (fewer than 20 pause frames): "
                 + ", ".join(f"{m} {s} {n_gated.get((m, s), 0)}" for (m, s) in STORES))
    res = {"rows": rows, "rules": {}}
    for material in ("vocalset", "zeroth"):
        for sx in ("m", "f"):
            tr = [r for r in rows if r["material"] == material and r["split"] == "train" and r["sex"] == sx
                  and r["n_kept"] >= MIN_KEPT]
            if not tr:
                continue
            thr = float(np.percentile([r["null_depth"] for r in tr if np.isfinite(r.get("null_depth", np.nan))], 95))
            cnt = [r for r in tr if np.isfinite(r["depth"]) and r["depth"] > thr]
            r1 = len(cnt) >= 0.5 * len(tr)
            dfl = [r["df_lab"] for r in cnt if np.isfinite(r["df_lab"])]
            med_df = float(np.median(dfl)) if dfl else np.nan
            r2 = bool(np.isfinite(med_df) and med_df <= 150.0)
            real_med_depth = float(np.median([r["depth"] for r in cnt])) if cnt else np.nan
            recs = [r for r in tr if "zero_f" in r]
            near = [r for r in recs if np.isfinite(real_med_depth) and abs(r["rec_depth_at"] - real_med_depth) <= DEPTH_MATCH_DB]
            det = float(np.mean([r["rec_detect"] for r in near])) if near else np.nan
            r3 = bool(np.isfinite(det) and det >= 0.8)
            fq = [r["f"] for r in cnt]
            iqr_f = float(np.subtract(*np.percentile(fq, [75, 25]))) if len(fq) >= 2 else np.nan
            ch1 = bool(np.isfinite(iqr_f) and iqr_f < 50.0)
            ch2 = sum(1 for r in tr if np.isfinite(r["f_pause"]) and r["depth_pause"] > thr and np.isfinite(r["f"])
                      and abs(r["f_pause"] - r["f"]) <= 150.0) > 0.5 * len(tr)
            verdict = "MEASURABLE" if (r1 and r2 and r3) else "NOT MEASURABLE"
            pct = lambda v: [float(x) for x in np.percentile(v, [25, 50, 75])] if len(v) else [np.nan] * 3  # noqa: E731
            prior = {"f": pct(fq), "depth": pct([r["depth"] for r in cnt]), "width": pct([r["width"] for r in cnt
                                                                                        if np.isfinite(r["width"])])}
            va = [r for r in rows if r["material"] == material and r["split"] == "val" and r["sex"] == sx
                  and r["n_kept"] >= MIN_KEPT and np.isfinite(r["depth"]) and r["depth"] > thr]
            rep = float(np.median([r["f"] for r in va])) if va else np.nan
            res["rules"][f"{material}_{sx}"] = dict(n=len(tr), null_p95=thr, n_count=len(cnt), r1=r1, med_df_lab=med_df,
                                                     r2=r2, real_med_depth=real_med_depth, n_rec_near=len(near),
                                                     rec_detect=det, r3=r3, iqr_f=iqr_f, channel_spread=ch1,
                                                     channel_pause=ch2, verdict=verdict, prior=prior,
                                                     val_n=len(va), val_median_f=rep)
            sxn = {"m": "men", "f": "women"}[sx]
            lines += ["", f"{material}, {sxn} (training, {len(tr)} speakers):",
                      f"  null depth 95th percentile {thr:.2f} dB; counting notches {len(cnt)}/{len(tr)} -> rule 1 "
                      f"{'holds' if r1 else 'fails'}",
                      f"  within-speaker |df| (vowel labels), median {med_df:.0f} Hz over {len(dfl)} -> rule 2 "
                      f"{'holds' if r2 else 'fails'}",
                      f"  recovery at the real median depth {real_med_depth:.2f} dB (±{DEPTH_MATCH_DB:.0f}): "
                      f"{det if np.isfinite(det) else float('nan'):.2f} within ±{DETECT_HZ:.0f} Hz of {len(near)} -> rule 3 "
                      f"{'holds' if r3 else 'fails'}",
                      f"  channel: counted notches' IQR {iqr_f:.0f} Hz{' (FLAG)' if ch1 else ''}; pause spectrum "
                      f"{'FLAG' if ch2 else 'clear'}",
                      f"  -> {verdict}{' (channel flag: not for the prior)' if (ch1 or ch2) else ''}",
                      f"  prior (counted speakers): frequency {prior['f'][1]:.0f} Hz [IQR {prior['f'][0]:.0f}-"
                      f"{prior['f'][2]:.0f}], depth {prior['depth'][1]:.1f} dB [{prior['depth'][0]:.1f}-"
                      f"{prior['depth'][2]:.1f}], width {prior['width'][1]:.0f} Hz [{prior['width'][0]:.0f}-"
                      f"{prior['width'][2]:.0f}]",
                      f"  replicate (validation, {len(va)} counting): median frequency {rep:.0f} Hz" +
                      (" (no replicate)" if not np.isfinite(rep) else
                       f" ({'inside' if prior['f'][0] <= rep <= prior['f'][2] else 'outside'} the training IQR)")]
            ok = [r for r in cnt if np.isfinite(r.get("length_cm", np.nan))]
            if len(ok) >= 5:
                rl = spearmanr([r["f"] for r in ok], [r["length_cm"] for r in ok])[0]
                rf = spearmanr([r["f"] for r in ok], [r["f0_med"] for r in ok])[0]
                lines.append(f"  reported: Spearman of notch frequency with apparent length {rl:+.2f}, with median f0 "
                             f"{rf:+.2f}")
            ag = [r["split_agree"] for r in tr if np.isfinite(r["split_agree"])]
            lines.append(f"  reported: label/F2 split agreement median {np.median(ag):.2f}; flagged (< 2/3) "
                         f"{sum(a < 2 / 3 for a in ag)}" if ag else "  reported: no label split")
            dff = [r["df_f2"] for r in cnt if np.isfinite(r["df_f2"])]
            if dff:
                lines.append(f"  reported: within-speaker |df| (F2 split), median {np.median(dff):.0f} Hz")
            if material == "zeroth":
                fv = [r["f_vowels"] - r["f"] for r in cnt if np.isfinite(r["f_vowels"])]
                if fv:
                    lines.append(f"  reported: vowels-only notch minus all-frames notch, median {np.median(fv):+.0f} Hz")
            lv = [r["null_level_db"] for r in tr if np.isfinite(r.get("null_level_db", np.nan))]
            if lv:
                lines.append(f"  check: null render's voiced level re the recording, median {np.median(lv):+.1f} dB")
    vs = [r for r in rows if r["material"] == "vocalset" and r["split"] == "train" and r["n_kept"] >= MIN_KEPT]
    techs = sorted({t for r in vs for t in r["tech"]})
    if techs:
        lines += ["", "VocalSet by technique (training; median notch frequency over singers, men / women):"]
        for t in techs:
            m = [r["tech"][t] for r in vs if t in r["tech"] and r["sex"] == "m" and np.isfinite(r["tech"][t])]
            f = [r["tech"][t] for r in vs if t in r["tech"] and r["sex"] == "f" and np.isfinite(r["tech"][t])]
            lines.append(f"  {t:<14} {np.median(m) if m else np.nan:6.0f} (n {len(m)})   {np.median(f) if f else np.nan:6.0f} "
                         f"(n {len(f)})")
    (out / "d204.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d204.json").write_text(json.dumps(res, default=float, indent=1), encoding="utf-8")
    keys = [k for k in rows[0] if k != "tech"] if rows else []
    with open(out / "speakers.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print("\n".join(lines))


def main():
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if cmd == "labels":
        cmd_labels(out, Path(sys.argv[3]) if len(sys.argv) > 3 else ALIGN_CACHE)
    elif cmd == "align":
        cmd_align(out)
    elif cmd == "measure":
        cmd_measure(out)
    elif cmd == "report":
        cmd_report(out)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
