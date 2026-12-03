r"""D-177: do level and the band above 3 kHz matter for KL's murmurs (A5, A6 against D-176's A4), and does a murmur's
shape against its vowel change with register (Part B)? Targets come from a private recording session (inference only):
its paths are arguments, and everything derived from it (targets, gains, gate values, per-take numbers) is written to
PRIVATE_DIR, never to the repo. See decisions.md D-177.

    python d177_level.py prep SESSION_DIR PRIVATE_DIR      (CPU: cut the takes for MFA; amendment 1)
    run-mfa.cmd align PRIVATE_DIR/mfa/corpus PRIVATE_DIR/mfa/dict.txt english_mfa PRIVATE_DIR/mfa/out --clean --single_speaker
    python d177_level.py target SESSION_DIR PRIVATE_DIR    (CPU: the private target from block 2's aligned takes)
    python d177_level.py calib PRIVATE_DIR                 (CPU: A5 and A6 gains on D-170's fitting clips, filter, gate)
    python d177_level.py features                          (GPU, VA_DEVICE=cuda: trunk output on A5's and A6's KL clips)
    python d177_level.py probe PRIVATE_DIR OUT_DIR         (CPU: probes, the rule; OUT_DIR gets no private values)
    python d177_level.py check SESSION_DIR PRIVATE_DIR     (CPU: blocks 3-4 against the target; reported)
    python d177_level.py partb SESSION_DIR PRIVATE_DIR OUT_DIR   (CPU: block 5, M2 against M1; OUT_DIR gets the reading only)

Session layout: block_0/silence.flac (room tone), block_2/round_<r>.flac (one file per round, takes in take-list
order, a redo directly after the take it replaces), protocol/take_list.md (the order and the ticked redos).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

CACHE = Path("cache/d177")
D170 = Path("cache/d170")
D176_GAINS = Path("cache/d176/gains.json")
PLACES = ("m", "n", "ng")
NASAL_OF = {"m": "m", "n": "n", "ŋ": "ng"}
BANDS = ((40, 300), (300, 1000), (1000, 3000), (3000, 8000))
EDGES6 = (300.0, 1000.0, 3000.0)
HOP_S = 0.01
FS = 16000
# segmentation (fixed before any block 2-5 audio is read)
UTT_DB = 20.0        # an utterance's frames: overall level at least this far above the room tone's
UTT_GAP = 30         # frames of quiet that split utterances (300 ms)
UTT_MIN = 30         # shortest utterance kept (300 ms)
EDGE_TRIM = 3        # frames at each utterance end not eligible for a murmur
MUR_MIN = 15         # shortest murmur (150 ms)
VOW_MIN = 10         # shortest vowel part on each side (100 ms)
CORE_SKIP = (10, 5)  # frames dropped from the murmur's start and end (100 ms, 50 ms)
VOW_SKIP = 5         # vowel frames dropped next to the murmur and at the utterance's ends (50 ms)
CORE_MIN = 5
SUB_FLOOR = 0.01     # noise subtraction never lowers a bin's power by more than 20 dB
GATE_BAND, GATE_LEVEL = 1.0, 0.5
MARGIN_MATTERS, MARGIN_NOT = 0.10, 0.05


def _d176():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d176_bright as d

    return d


def _d170():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d170_murmur_probe as d

    return d


# ----------------------------------------------------------------------------- frame features (VQT input)


def _freqs():
    from vocal_analysis.features.vqt import bin_frequencies

    return bin_frequencies()


def frame_feats(V: np.ndarray):
    """V: (frames, bins) dB. -> overall level (mean over bins), four bands relative to it."""
    f = _freqs()
    lev = V.mean(1)
    B = np.stack([V[:, (f >= lo) & (f < hi)].mean(1) - lev for lo, hi in BANDS], 1)
    return lev, B


def _load16(path: Path) -> np.ndarray:
    import soundfile as sf
    from math import gcd

    from scipy.signal import resample_poly

    x, sr = sf.read(str(path), always_2d=True)
    y = x[:, 0]
    if sr != FS:
        g = gcd(FS, sr)
        y = resample_poly(y, FS // g, sr // g)
    return y.astype(np.float32)


def _clipped(path: Path) -> bool:
    import soundfile as sf

    x, _ = sf.read(str(path), always_2d=True)
    a = np.abs(x[:, 0]) >= 0.999
    return bool(np.any(a[1:] & a[:-1]))


def _clip_runs(path: Path) -> np.ndarray:
    """Sample times (s) of runs of two or more samples at full scale."""
    import soundfile as sf

    x, sr = sf.read(str(path), always_2d=True)
    a = np.abs(x[:, 0]) >= 0.999
    return np.flatnonzero(a[1:] & a[:-1]) / sr


def vqt_db(y: np.ndarray, noise_p: np.ndarray | None = None) -> np.ndarray:
    d = _d176()
    V = d._vqt(y, len(y) // 160 + 1)
    if noise_p is None:
        return V
    P = 10 ** (V / 10)
    P = np.maximum(P - noise_p[None, :], SUB_FLOOR * P)
    return 10 * np.log10(P)


def power_db(V: np.ndarray) -> np.ndarray:
    """Total power over the bins (dB), from the raw (not noise-subtracted) spectrum: used to find speech."""
    return 10 * np.log10((10 ** (V / 10)).sum(1))


def noise_power(session: Path) -> tuple[np.ndarray, float]:
    V = vqt_db(_load16(session / "block_0" / "silence.flac"))
    P = 10 ** (V / 10)
    return np.median(P, 0), float(np.median(power_db(V)))


def utterances(pw: np.ndarray, floor_db: float) -> list[np.ndarray]:
    """pw: power_db of the raw spectrum; floor_db: the room tone's median power_db."""
    on = pw > floor_db + UTT_DB
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    parts = np.split(idx, np.flatnonzero(np.diff(idx) > UTT_GAP) + 1)
    return [np.arange(p[0], p[-1] + 1) for p in parts if p[-1] - p[0] + 1 >= UTT_MIN]


def murmur_runs(V: np.ndarray, u: np.ndarray, longest_only: bool = True) -> list[np.ndarray]:
    """Murmur spans in utterance u (V raw). Cue per frame: mean dB over 300-3000 Hz minus mean dB over 40-300 Hz,
    3-frame smoothing. Threshold: midway between the cue's upper quartile over the utterance and its minimum away from
    the utterance's ends (EDGE_TRIM + VOW_MIN frames). A murmur is a run below it of at least MUR_MIN frames with at least
    VOW_MIN frames above it on each side (so a fading end of the utterance is not one)."""
    f = _freqs()
    W = V[u]
    cue = W[:, (f >= 300) & (f < 3000)].mean(1) - W[:, (f >= 40) & (f < 300)].mean(1)
    cue = np.convolve(np.pad(cue, 1, mode="edge"), np.ones(3) / 3, "valid")
    k = EDGE_TRIM + VOW_MIN
    if len(u) < 2 * k + MUR_MIN:
        return []
    thr = (np.percentile(cue, 75) + cue[k:-k].min()) / 2
    below = cue < thr
    low = np.flatnonzero(below)
    if not len(low):
        return []
    runs = []
    for r in np.split(low, np.flatnonzero(np.diff(low) > 1) + 1):
        if len(r) < MUR_MIN:
            continue
        if (~below[:r[0]]).sum() >= VOW_MIN and (~below[r[-1] + 1:]).sum() >= VOW_MIN:
            runs.append(r)
    if longest_only and runs:
        runs = [max(runs, key=len)]
    return [u[r] for r in runs]


def take_frames(V: np.ndarray, u: np.ndarray, mur: np.ndarray):
    """(core frame indices, vowel frame indices) for one murmur in utterance u, or None."""
    core = mur[CORE_SKIP[0]: len(mur) - CORE_SKIP[1]]
    before = u[(u < mur[0] - VOW_SKIP) & (u >= u[0] + VOW_SKIP)]
    after = u[(u > mur[-1] + VOW_SKIP) & (u <= u[-1] - VOW_SKIP)]
    if len(core) < CORE_MIN or (mur[0] - u[0]) < VOW_MIN or (u[-1] - mur[-1]) < VOW_MIN or len(before) + len(after) < VOW_MIN:
        return None
    return core, np.r_[before, after]


# ----------------------------------------------------------------------------- take list


def block2_rows(take_list: Path) -> dict[int, list[dict]]:
    """Round -> rows in order: vowel, nasal, redo ticked."""
    t = take_list.read_text(encoding="utf-8")
    blk = t[t.index("## Block 2"): t.index("## Block 3")]
    rounds = {}
    for m in re.finditer(r"### Round (\d+)(.*?)(?=### Round|\Z)", blk, re.S):
        rows = []
        for line in m.group(2).splitlines():
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) == 6 and c[0].isdigit():
                ipa = c[2].strip("/")
                nas = next(k for k in NASAL_OF if k in ipa)
                rows.append(dict(say=c[1].strip("*"), vowel=c[3], nasal=NASAL_OF[nas], redo="[x]" in c[5].lower()))
        rounds[int(m.group(1))] = rows
    return rounds


# ----------------------------------------------------------------------------- target


def target(session: Path, priv: Path):
    priv.mkdir(parents=True, exist_ok=True)
    noise_p, floor_db = noise_power(session)
    rows = block2_rows(session / "protocol" / "take_list.md")
    takes, log = [], []
    for r, rr in sorted(rows.items()):
        path = session / "block_2" / f"round_{r}.flac"
        if not path.exists():
            log.append(f"round {r}: no file")
            continue
        y = _load16(path)
        Vr = vqt_db(y)                                    # raw: finding speech and murmurs
        V = vqt_db(y, noise_p)                            # noise-subtracted: the measures
        U = utterances(power_db(Vr), floor_db)
        expected = len(rr) + sum(x["redo"] for x in rr)
        if len(U) != expected:
            log.append(f"round {r}: {len(U)} utterances, {expected} expected; round left out until mapped by hand")
            continue
        clips = _clip_runs(path)
        k = 0
        for row in rr:
            if row["redo"]:
                k += 1  # the replaced take comes first
            u = U[k]
            k += 1
            t0, t1 = u[0] * HOP_S, (u[-1] + 1) * HOP_S
            if np.any((clips >= t0) & (clips <= t1)):
                log.append(f"round {r} {row['say']}: clipped, dropped")
                continue
            m = murmur_runs(Vr, u)
            fr = take_frames(V, u, m[0]) if m else None
            if fr is None:
                log.append(f"round {r} {row['say']}: no murmur and vowels by the rule, dropped")
                continue
            core, vow = fr
            lc, bc = frame_feats(V[core])
            lv, bv = frame_feats(V[vow])
            takes.append(dict(round=r, vowel=row["vowel"], nasal=row["nasal"], murmur_ms=len(m[0]) * 10,
                              lev_core=lc.tolist(), b_core=bc.tolist(), lev_vow=lv.tolist(), b_vow=bv.tolist()))
    tgt = {}
    for p in PLACES:
        ctx = []
        for v in sorted({t["vowel"] for t in takes}):
            T = [t for t in takes if t["nasal"] == p and t["vowel"] == v]
            if not T:
                continue
            lc = np.concatenate([t["lev_core"] for t in T])
            lv = np.concatenate([t["lev_vow"] for t in T])
            bc = np.concatenate([t["b_core"] for t in T])
            bv = np.concatenate([t["b_vow"] for t in T])
            ctx.append(dict(vowel=v, n_takes=len(T), level=float(np.median(lc) - np.median(lv)),
                            bands=(np.median(bc, 0) - np.median(bv, 0)).tolist()))
        tgt[p] = dict(contexts=ctx, level=float(np.mean([c["level"] for c in ctx])) if ctx else None,
                      bands=np.mean([c["bands"] for c in ctx], 0).tolist() if ctx else None)
    (priv / "target.json").write_text(json.dumps(dict(target=tgt, log=log, n_takes=len(takes),
                                                      takes=[{k: v for k, v in t.items() if not k.startswith(("lev_", "b_"))} for t in takes]),
                                                 indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(log) or "all rounds mapped")
    print(f"{len(takes)} takes kept; contexts per place: " + ", ".join(f"/{p}/ {len(tgt[p]['contexts'])}" for p in PLACES))


# ----------------------------------------------------------------------------- KL side


def measure170(z: dict, audio_key: str = "audio") -> dict:
    """D-170's level and four bands per place on KL clips (frames as D-176's measure)."""
    d = _d176()
    fr = d._frames_mask(z, _d170().EDGE)
    acc = {p: dict(mur=[], vow=[]) for p in PLACES}
    for c in range(len(z["a_off"]) - 1):
        a, b = z["f_off"][c], z["f_off"][c + 1]
        V = d._vqt(z[audio_key][z["a_off"][c]: z["a_off"][c + 1]], b - a)
        use, cl = fr[a:b], z["closure"][a:b]
        p = PLACES[int(z["place"][c])]
        acc[p]["mur"].append(V[use & cl]), acc[p]["vow"].append(V[use & ~cl & (z["port"][a:b] <= d.PORT_VOWEL)])
    out = {}
    for p in PLACES:
        lm, bm = frame_feats(np.concatenate(acc[p]["mur"]))
        lw, bw = frame_feats(np.concatenate(acc[p]["vow"]))
        out[p] = dict(level=float(np.median(lm) - np.median(lw)), bands=(np.median(bm, 0) - np.median(bw, 0)).tolist())
    return out


def gain6(f: np.ndarray, g, const: float = 0.0) -> np.ndarray:
    lf = np.log2(np.maximum(f, 1.0))
    out = np.full(len(f), float(g[0]))
    for k, e in enumerate(EDGES6):
        w = np.clip((lf - np.log2(e)) / (1 / 3) + 0.5, 0.0, 1.0)
        out += w * (g[k + 1] - g[k])
    return out + const


def filter_all(z: dict, curves: dict) -> np.ndarray:
    d = _d176()
    out = np.empty_like(z["audio"])
    for c in range(len(z["a_off"]) - 1):
        a, b = z["a_off"][c], z["a_off"][c + 1]
        fa, fb = z["f_off"][c], z["f_off"][c + 1]
        out[a:b] = d.apply(z["audio"][a:b], z["closure"][fa:fb], curves[PLACES[int(z["place"][c])]])
    return out


def calib(priv: Path):
    import shutil

    d = _d176()
    fs = d._fstft()
    tgt = json.loads((priv / "target.json").read_text(encoding="utf-8"))["target"]
    assert all(tgt[p]["level"] is not None for p in PLACES), "a place has no target"
    a4 = json.loads(D176_GAINS.read_text(encoding="utf-8"))["gains"]
    z = dict(np.load(D170 / "kl_train.npz"))
    log = {}
    # A5: A4's shape, the level constant moved to the target (one step, one refinement)
    c5 = {p: dict(g=a4[p]["g"], const=a4[p]["const"]) for p in PLACES}
    for step in range(2):
        z["f"] = filter_all(z, {p: d.gain_db(fs, c5[p]["g"], c5[p]["const"]) for p in PLACES})
        m = measure170(z, "f")
        log[f"A5_step{step}"] = m
        for p in PLACES:
            c5[p]["const"] += tgt[p]["level"] - m[p]["level"]
    # A6: four-band shape to the target (one step, one refinement), then the level constant
    m0 = measure170(z)
    g6 = {p: dict(g=[t - mm for t, mm in zip(tgt[p]["bands"], m0[p]["bands"])], const=0.0) for p in PLACES}
    for step in range(2):
        z["f"] = filter_all(z, {p: gain6(fs, g6[p]["g"], g6[p]["const"]) for p in PLACES})
        m = measure170(z, "f")
        log[f"A6_step{step}"] = m
        if step == 0:
            for p in PLACES:
                g6[p]["g"] = [g + t - mm for g, t, mm in zip(g6[p]["g"], tgt[p]["bands"], m[p]["bands"])]
    z["f"] = filter_all(z, {p: gain6(fs, g6[p]["g"], g6[p]["const"]) for p in PLACES})
    m = measure170(z, "f")
    for p in PLACES:
        g6[p]["const"] = tgt[p]["level"] - m[p]["level"]
    gains = {"A5": c5, "A6": g6}
    (priv / "gains.json").write_text(json.dumps(dict(gains=gains, log=log), indent=1), encoding="utf-8")
    # filter both splits and gate on the fitting clips
    gate = {}
    for arm in ("A5", "A6"):
        mk = (lambda p: d.gain_db(fs, gains[arm][p]["g"], gains[arm][p]["const"])) if arm == "A5" else \
             (lambda p: gain6(fs, gains[arm][p]["g"], gains[arm][p]["const"]))
        out = CACHE / arm
        out.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val"):
            zz = dict(np.load(D170 / f"kl_{split}.npz"))
            zz["audio"] = filter_all(zz, {p: mk(p) for p in PLACES})
            np.savez(out / f"kl_{split}.npz", **zz)
            if split == "train":
                m170 = measure170(zz)
                mf = d.measure(zz)
        if not (out / "cv_labels.json").exists():
            shutil.copy(D170 / "cv_labels.json", out / "cv_labels.json")
        ok = {}
        for p in PLACES:
            lev_ok = abs(m170[p]["level"] - tgt[p]["level"]) <= GATE_LEVEL
            if arm == "A5":
                band_ok = bool(np.all(np.abs(np.array(mf[p]["bands"]) - np.array(d.TARGET[p])) <= GATE_BAND))
            else:
                band_ok = bool(np.all(np.abs(np.array(m170[p]["bands"]) - np.array(tgt[p]["bands"])) <= GATE_BAND))
            ok[p] = bool(lev_ok and band_ok)
        gate[arm] = dict(passed=all(ok.values()), per_place=ok, m170=m170, fujimura=mf)
        print(f"{arm}: gate {'passed' if gate[arm]['passed'] else 'FAILED'} " + " ".join(f"/{p}/ {'ok' if v else 'fail'}" for p, v in ok.items()))
    (priv / "gate.json").write_text(json.dumps(gate, indent=1), encoding="utf-8")
    if not all(g["passed"] for g in gate.values()):
        sys.exit(1)


def features():
    d = _d176()
    for arm in ("A5", "A6"):
        d.CACHE = CACHE / arm
        d.features()


def probe(priv: Path, out_dir: Path):
    d0 = _d170()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"A1": json.loads(Path("reports/analysis/d170/d170.json").read_text(encoding="utf-8")),
           "A4": json.loads(Path("reports/analysis/d176/d176_a4_probe.json").read_text(encoding="utf-8"))}
    for arm in ("A5", "A6"):
        js = out_dir / f"d177_{arm.lower()}_probe.json"
        if not js.exists():
            d0.CACHE = CACHE / arm
            tmp = out_dir / "_probe"
            d0.probe(tmp)
            (tmp / "d170.txt").replace(out_dir / f"d177_{arm.lower()}_probe.txt")
            (tmp / "d170.json").replace(js)
            tmp.rmdir()
        res[arm] = json.loads(js.read_text(encoding="utf-8"))
    gate = json.loads((priv / "gate.json").read_text(encoding="utf-8"))
    M = d0.MODELS
    t = {a: [res[a][m]["trunk"]["transfer_auc"] for m in M] for a in res}

    def rule(new, old, yes):
        dv = [x - y for x, y in zip(t[new], t[old])]
        v = yes if all(x >= MARGIN_MATTERS for x in dv) else "it doesn't" if all(x < MARGIN_NOT for x in dv) else "unclear"
        return dv, v

    d_level, v_level = rule("A5", "A4", "level matters")
    d_shape, v_shape = rule("A6", "A5", "the shape to 8 kHz matters")
    lines = ["D-177: transfer AUC (trunk, KL-fitted probe on Common Voice), per seed " + " / ".join(M),
             f"Gate (fitting clips; values private): A5 {'passed' if gate['A5']['passed'] else 'FAILED'}, A6 {'passed' if gate['A6']['passed'] else 'FAILED'}"]
    for a in ("A1", "A4", "A5", "A6"):
        r = [res[a][m]["trunk"] for m in M]
        lines.append(f"  {a}: " + " / ".join(f"{x['transfer_auc']:.3f} [{x['transfer_ci'][0]:.3f}, {x['transfer_ci'][1]:.3f}]" for x in r)
                     + "; KL held-out " + " / ".join(f"{x['kl_auc']:.3f}" for x in r)
                     + "; input transfer " + " / ".join(f"{res[a][m]['input']['transfer_auc']:.3f}" for m in M))
    lines.append(f"Level (A5 - A4): {', '.join(f'{x:+.3f}' for x in d_level)} -> {v_level}")
    lines.append(f"Shape to 8 kHz (A6 - A5): {', '.join(f'{x:+.3f}' for x in d_shape)} -> {v_shape}")
    for a in ("A5", "A6"):
        q2 = "yes" if all(x >= 0.85 for x in t[a]) else "no" if all(x < 0.70 for x in t[a]) else "partly"
        lines.append(f"D-170's Q2 on {a} (reported): {q2}; {a} - A1: " + ", ".join(f"{x - y:+.3f}" for x, y in zip(t[a], t['A1'])))
    print("\n".join(lines))
    (out_dir / "d177.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "d177.json").write_text(json.dumps(dict(transfer=t, level=dict(diff=d_level, verdict=v_level),
                                                       shape=dict(diff=d_shape, verdict=v_shape),
                                                       gate={a: gate[a]["passed"] for a in ("A5", "A6")}), indent=1), encoding="utf-8")



# ----------------------------------------------------------------------------- blocks 3-5 (fixed before they are read)

WORD_NASAL = {"hammer": "m", "summer": "m", "lemon": "m", "humour": "m", "banner": "n", "dinner": "n", "honey": "n",
              "tuna": "n", "singer": "ng", "hanger": "ng", "ringing": "ng", "longing": "ng"}


def _table_rows(take_list: Path, start: str, end: str | None) -> dict[str, list[list[str]]]:
    t = take_list.read_text(encoding="utf-8")
    blk = t[t.index(start): t.index(end) if end else len(t)]
    out = {}
    for m in re.finditer(r"### (.+?)\n(.*?)(?=\n### |\Z)", blk, re.S):
        rows = []
        for line in m.group(2).splitlines():
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) >= 3 and c[0].isdigit():
                rows.append(c)
        out[m.group(1).strip()] = rows
    if not out:  # a block with one table and no sub-headings (block 4)
        out["all"] = [c for c in ([x.strip() for x in line.strip().strip("|").split("|")] for line in blk.splitlines())
                      if len(c) >= 3 and c[0].isdigit()]
    return out


def _session_takes(path: Path, n_expected: int, noise_p, floor_db, log: list, tag: str):
    """(raw V, subtracted V, utterances, clip times) or None when the utterance count doesn't match."""
    y = _load16(path)
    Vr, V = vqt_db(y), vqt_db(y, noise_p)
    U = utterances(power_db(Vr), floor_db)
    if len(U) != n_expected:
        log.append(f"{tag}: {len(U)} utterances, {n_expected} expected; left out until mapped by hand")
        return None
    return Vr, V, U, _clip_runs(path)


def _clipped_utt(u, clips) -> bool:
    return bool(np.any((clips >= u[0] * HOP_S) & (clips <= (u[-1] + 1) * HOP_S)))


def _measure_pairs(pairs, V) -> dict:
    """pairs: list of (core frames, vowel frames). Pooled medians, core minus vowel."""
    lc, bc = frame_feats(V[np.concatenate([c for c, _ in pairs])])
    lv, bv = frame_feats(V[np.concatenate([v for _, v in pairs])])
    return dict(n=len(pairs), level=float(np.median(lc) - np.median(lv)), bands=(np.median(bc, 0) - np.median(bv, 0)).tolist())


def check(session: Path, priv: Path):
    """Blocks 3 (words, per place, the longest murmur with vowel on both sides) and 4 (sentences, every such murmur,
    pooled over places) against block 2's target. Reported; the committed line says only whether any difference
    exceeds 2 dB."""
    noise_p, floor_db = noise_power(session)
    tl = session / "protocol" / "take_list.md"
    tgt = json.loads((priv / "target.json").read_text(encoding="utf-8"))["target"]
    log, res = [], {}
    words = _table_rows(tl, "## Block 3", "## Block 4")
    per_place = {p: [] for p in PLACES}
    Vs = []
    for r, (name, rows) in enumerate(sorted(words.items()), 1):
        f = session / "block_3" / f"round_{r}.flac"
        st = _session_takes(f, len(rows), noise_p, floor_db, log, f"block 3 round {r}") if f.exists() else None
        if st is None:
            continue
        Vr, V, U, clips = st
        for row, u in zip(rows, U):
            w = row[1].strip("*")
            if _clipped_utt(u, clips):
                continue
            m = murmur_runs(Vr, u)
            fr = take_frames(V, u, m[0]) if m else None
            if fr is not None:
                per_place[WORD_NASAL[w]].append((len(Vs), fr))
        Vs.append(V)
    for p in PLACES:
        pr = per_place[p]
        if pr:
            cat = [(c + sum(len(v) for v in Vs[:i]), v + sum(len(v) for v in Vs[:i])) for i, (c, v) in pr]
            res[f"words_{p}"] = _measure_pairs(cat, np.concatenate(Vs))
    sent = _table_rows(tl, "## Block 4", "## Block 5")
    rows = sum(sent.values(), []) if sent else []
    f4 = sorted((session / "block_4").glob("*.flac"))
    pairs, V4 = [], None
    if f4 and rows:
        st = _session_takes(f4[0], len(rows), noise_p, floor_db, log, "block 4")
        if st is not None:
            Vr, V4, U, clips = st
            for u in U:
                if _clipped_utt(u, clips):
                    continue
                for m in murmur_runs(Vr, u, longest_only=False):
                    fr = _frames_multi(V4, u, m, murmur_runs(Vr, u, longest_only=False))
                    if fr is not None:
                        pairs.append(fr)
            if pairs:
                res["sentences_pooled"] = _measure_pairs(pairs, V4)
    tmean = dict(level=float(np.mean([tgt[p]["level"] for p in PLACES])), bands=np.mean([tgt[p]["bands"] for p in PLACES], 0).tolist())
    flags = {}
    for k, v in res.items():
        ref = tgt[k.split("_")[1]] if k.startswith("words_") else tmean
        dif = [v["level"] - ref["level"]] + [a - b for a, b in zip(v["bands"], ref["bands"])]
        v["diff_from_target"] = dif
        flags[k] = bool(np.max(np.abs(dif)) > 2.0)
    (priv / "check.json").write_text(json.dumps(dict(results=res, flags=flags, log=log), indent=1), encoding="utf-8")
    print("\n".join(log) or "blocks 3-4 mapped")
    print("differs from block 2's target by more than 2 dB (level or any band): "
          + ", ".join(f"{k} (n={res[k]['n']}): {'yes' if v else 'no'}" for k, v in flags.items()))


def _frames_multi(V, u, mur, all_runs):
    """Core of one murmur; vowel frames: the utterance's frames outside every murmur (VOW_SKIP from each, and from the
    utterance's ends)."""
    core = mur[CORE_SKIP[0]: len(mur) - CORE_SKIP[1]]
    bad = np.zeros(len(V), bool)
    for r in all_runs:
        bad[max(0, r[0] - VOW_SKIP): r[-1] + VOW_SKIP + 1] = True
    vow = u[(u >= u[0] + VOW_SKIP) & (u <= u[-1] - VOW_SKIP)]
    vow = vow[~bad[vow]]
    if len(core) < CORE_MIN or len(vow) < VOW_MIN:
        return None
    return core, vow


def partb(session: Path, priv: Path, out_dir: Path):
    """Block 5: per nasal and register, per murmur: core median minus its take's vowel median (level, four bands);
    register value = the mean over murmurs; M2 - M1 with a bootstrap over murmurs (1000, seed 177). Reading on the
    four bands (level reported): "changes" if for >= 2 nasals the same band's |M2 - M1| >= 2 dB with a 95 % interval
    excluding 0; "no sign" if no band reaches that for any nasal; "mixed" otherwise."""
    noise_p, floor_db = noise_power(session)
    tl = session / "protocol" / "take_list.md"
    tabs = _table_rows(tl, "## Block 5", "## Block 6")
    log, per = [], {}
    for reg in ("M1", "M2"):
        rows = next(v for k, v in tabs.items() if k.startswith(reg))
        f = session / "block_5" / f"{reg.lower()}_round1.flac"
        st = _session_takes(f, len(rows), noise_p, floor_db, log, f"block 5 {reg}") if f.exists() else None
        if st is None:
            continue
        Vr, V, U, clips = st
        for row, u in zip(rows, U):
            ipa = row[2].strip("/")
            nas = next((NASAL_OF[k] for k in NASAL_OF if k in ipa), None)
            if nas is None or _clipped_utt(u, clips):
                continue
            runs = murmur_runs(Vr, u, longest_only=False)
            for m in runs:
                fr = _frames_multi(V, u, m, runs)
                if fr is None:
                    continue
                lc, bc = frame_feats(V[fr[0]])
                lv, bv = frame_feats(V[fr[1]])
                per.setdefault((nas, reg), []).append([np.median(lc) - np.median(lv), *(np.median(bc, 0) - np.median(bv, 0))])
    rng = np.random.default_rng(177)
    res, hits = {}, {}
    for p in PLACES:
        a, b = np.array(per.get((p, "M1"), [])), np.array(per.get((p, "M2"), []))
        if len(a) < 2 or len(b) < 2:
            log.append(f"/{p}/: too few murmurs (M1 {len(a)}, M2 {len(b)})")
            continue
        diff = b.mean(0) - a.mean(0)
        boot = np.array([b[rng.integers(0, len(b), len(b))].mean(0) - a[rng.integers(0, len(a), len(a))].mean(0) for _ in range(1000)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        res[p] = dict(n_m1=len(a), n_m2=len(b), diff=diff.tolist(), lo=lo.tolist(), hi=hi.tolist())
        hits[p] = [bool(abs(diff[k]) >= 2.0 and (lo[k] > 0 or hi[k] < 0)) for k in range(1, 5)]
    names = [f"{lo}-{hi}" for lo, hi in BANDS]
    band_counts = [sum(hits[p][k] for p in hits) for k in range(4)]
    reading = ("the murmur's shape changes with register" if max(band_counts, default=0) >= 2
               else "no sign" if not any(any(h) for h in hits.values()) else "mixed")
    (priv / "partb.json").write_text(json.dumps(dict(results=res, hits=hits, reading=reading, log=log), indent=1), encoding="utf-8")
    involved = [names[k] for k in range(4) if band_counts[k]]
    big = max((abs(res[p]["diff"][k]) for p in res for k in range(1, 5)), default=float("nan"))
    lines = [f"D-177 Part B (register, block 5): {reading}",
             f"  murmurs per nasal (M1 / M2): " + ", ".join(f"/{p}/ {res[p]['n_m1']} / {res[p]['n_m2']}" for p in res),
             f"  bands meeting the bar (number of nasals): " + (", ".join(f"{names[k]} Hz ({band_counts[k]})" for k in range(4) if band_counts[k]) or "none"),
             f"  largest |M2 - M1| in any band: {big:.1f} dB"] + [f"  {x}" for x in log]
    print("\n".join(lines))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "d177_partb.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- amendment 1: forced alignment (MFA)
#
#   python d177_level.py prep SESSION_DIR PRIVATE_DIR      (cut takes into PRIVATE_DIR/mfa/corpus, write the dictionary)
#   run-mfa.cmd align PRIVATE_DIR/mfa/corpus PRIVATE_DIR/mfa/dict.txt english_mfa PRIVATE_DIR/mfa/out --clean --single_speaker
#   then target / check / partb read PRIVATE_DIR/mfa/out (the spectral-cue rule above is no longer used).

PAD_S = 0.15
VOWEL_PHONE = {"FLEECE": "iː", "GOOSE": "ʉː", "FOOL": "uː", "PALM": "aː", "THOUGHT": "oː"}
NASAL_PHONE = {"m": "m", "n": "n", "ng": "ŋ"}
PHONE_NASAL = {"m": "m", "n": "n", "ŋ": "ng"}
MFA_VOWELS = {"a", "aː", "e", "eː", "i", "iː", "o", "oː", "u", "uː", "æ", "ɐ", "ɑ", "ɑː", "ɒ", "ɒː", "ɔ", "ə", "ɚ", "ɛ",
              "ɛː", "ɜ", "ɜː", "ɝ", "ɪ", "ʉ", "ʉː", "ʊ", "aj", "aw", "ej", "ow", "ɔj", "əw"}
WORD_PRON = {"hammer": "h æ m ə", "summer": "s ɐ m ə", "lemon": "l e m ə n", "humour": "h j ʉː m ə",
             "banner": "b æ n ə", "dinner": "d ɪ n ə", "honey": "h ɐ n i", "tuna": "tʃ ʉː n ə",
             "singer": "s ɪ ŋ ə", "hanger": "h æ ŋ ə", "ringing": "ɹ ɪ ŋ ɪ ŋ", "longing": "l ɔ ŋ ɪ ŋ",
             "ian's": "iː ə n z"}
SUNG_PRON = {"amamama": "ɐ m ɐ m ɐ m ɐ", "ananana": "ɐ n ɐ n ɐ n ɐ", "angangang": "ɐ ŋ ɐ ŋ ɐ ŋ ɐ", "ah": "aː"}
US_DICT = Path.home() / "Documents" / "MFA" / "pretrained_models" / "dictionary" / "english_us_mfa.dict"


def _write_take(corpus: Path, tid: str, y: np.ndarray, u: np.ndarray, lab: str) -> float:
    import soundfile as sf

    a = max(0, int((u[0] * HOP_S - PAD_S) * FS))
    b = min(len(y), int(((u[-1] + 1) * HOP_S + PAD_S) * FS))
    sf.write(str(corpus / f"{tid}.wav"), y[a:b], FS, subtype="PCM_16")
    (corpus / f"{tid}.lab").write_text(lab, encoding="utf-8")
    return a / FS


def prep(session: Path, priv: Path):
    import shutil

    noise_p, floor_db = noise_power(session)
    tl = session / "protocol" / "take_list.md"
    corpus = priv / "mfa" / "corpus"
    if corpus.exists():
        shutil.rmtree(corpus)
    corpus.mkdir(parents=True)
    index, log, pron = [], [], {}

    def takes(path, n_expected, tag):
        y = _load16(path)
        U = utterances(power_db(vqt_db(y)), floor_db)
        if len(U) != n_expected:
            log.append(f"{tag}: {len(U)} utterances, {n_expected} expected; left out until mapped by hand")
            return y, None
        return y, U

    rmap_f = priv / "round_map.json"  # hand mapping: round -> the take-list rows (1-based) actually recorded
    rmap = json.loads(rmap_f.read_text(encoding="utf-8")) if rmap_f.exists() else {}
    for r, rows in sorted(block2_rows(tl).items()):
        f = session / "block_2" / f"round_{r}.flac"
        if not f.exists():
            continue
        if str(r) in rmap:
            rows = [rows[i - 1] for i in rmap[str(r)]]
            log.append(f"block 2 round {r}: rows {rmap[str(r)]} only (mapped by hand)")
        y, U = takes(f, len(rows) + sum(x["redo"] for x in rows), f"block 2 round {r}")
        if U is None:
            continue
        k = 0
        for j, row in enumerate(rows):
            k += row["redo"]
            tok = f"vnv_{row['vowel'].lower()}_{row['nasal']}"
            v = VOWEL_PHONE[row["vowel"]]
            pron[tok] = f"{v} {NASAL_PHONE[row['nasal']]} {v}"
            tid = f"b2_r{r}_{j:02d}"
            t0 = _write_take(corpus, tid, y, U[k], tok)
            index.append(dict(id=tid, block=2, file=str(f), t0=t0, u=[int(U[k][0]), int(U[k][-1])], vowel=row["vowel"], nasal=row["nasal"]))
            k += 1
    words = _table_rows(tl, "## Block 3", "## Block 4")
    for r, (name, rows) in enumerate(sorted(words.items()), 1):
        f = session / "block_3" / f"round_{r}.flac"
        if not f.exists():
            continue
        y, U = takes(f, len(rows), f"block 3 round {r}")
        if U is None:
            continue
        for j, (row, u) in enumerate(zip(rows, U)):
            w = row[1].strip("*")
            pron[w] = WORD_PRON[w]
            tid = f"b3_r{r}_{j:02d}"
            t0 = _write_take(corpus, tid, y, u, w)
            index.append(dict(id=tid, block=3, file=str(f), t0=t0, u=[int(u[0]), int(u[-1])], word=w, nasal=WORD_NASAL[w]))
    f4 = sorted((session / "block_4").glob("*.flac"))
    sent = sum(_table_rows(tl, "## Block 4", "## Block 5").values(), [])
    if f4 and sent:
        y = _load16(f4[0])
        text = " ".join(row[1] for row in sent)
        toks = [re.sub(r"[^a-z']", "", w.lower()) for w in text.split()]
        us = {}
        for line in US_DICT.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if parts[0] in toks and parts[0] not in us:
                us[parts[0]] = parts[-1]
        for w in toks:
            pron.setdefault(w, WORD_PRON.get(w) or us.get(w))
        missing = [w for w in toks if not pron.get(w)]
        if missing:
            log.append(f"block 4: no pronunciation for {sorted(set(missing))}; block 4 left out")
        else:
            u = np.arange(0, len(y) // 160)
            tid = "b4_all"
            t0 = _write_take(corpus, tid, y, u, " ".join(toks))
            index.append(dict(id=tid, block=4, file=str(f4[0]), t0=t0, u=[0, int(u[-1])]))
    tabs = _table_rows(tl, "## Block 5", "## Block 6")
    for reg in ("M1", "M2"):
        rows = next((v for k, v in tabs.items() if k.startswith(reg)), [])
        f = session / "block_5" / f"{reg.lower()}_round1.flac"
        if not f.exists() or not rows:
            continue
        y, U = takes(f, len(rows), f"block 5 {reg}")
        if U is None:
            continue
        for j, (row, u) in enumerate(zip(rows, U)):
            item = row[1].strip("*").split()[0]
            pron[item] = SUNG_PRON[item]
            tid = f"b5_{reg.lower()}_{j:02d}"
            t0 = _write_take(corpus, tid, y, u, item)
            index.append(dict(id=tid, block=5, file=str(f), t0=t0, u=[int(u[0]), int(u[-1])], register=reg, item=item))
    (priv / "mfa" / "dict.txt").write_text("\n".join(f"{k}\t{v}" for k, v in sorted(pron.items())) + "\n", encoding="utf-8")
    (priv / "mfa" / "index.json").write_text(json.dumps(dict(takes=index, log=log), indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(log) or "all mapped")
    print(f"{len(index)} takes written: " + ", ".join(f"block {b} {sum(t['block'] == b for t in index)}" for b in (2, 3, 4, 5)))


def _phones(priv: Path, tid: str):
    d = _d170()
    tg = priv / "mfa" / "out" / f"{tid}.TextGrid"
    if not tg.exists():
        return None
    return [(a, b, s) for a, b, s in d._tiers(str(tg))["phones"] if s not in ("", "sil", "spn")]


class _Files:
    """Noise-subtracted VQT and clip times per session file, computed once."""

    def __init__(self, session: Path):
        self.noise_p, _ = noise_power(session)
        self.c = {}

    def get(self, f: str):
        if f not in self.c:
            self.c[f] = (vqt_db(_load16(Path(f)), self.noise_p), _clip_runs(Path(f)))
        return self.c[f]


def _fr(t0: float, a: float, b: float) -> np.ndarray:
    """File frames whose centres lie in [t0 + a, t0 + b)."""
    lo, hi = int(np.ceil((t0 + a) / HOP_S)), int(np.ceil((t0 + b) / HOP_S))
    return np.arange(lo, hi)


def _nasal_pairs(ph, t0: float, all_vowels: bool = False):
    """[(core frames, vowel frames)] for nasals with an aligned vowel on each side. Murmur at least MUR_MIN frames, each
    neighbouring vowel at least VOW_MIN; core trimmed by CORE_SKIP, vowels by VOW_SKIP at both of their ends. With
    all_vowels, the vowel frames are every vowel of the take (Part B)."""
    out = []
    vow_all = [_fr(t0, a, b) for a, b, s in ph if s in MFA_VOWELS]
    for i in range(1, len(ph) - 1):
        a, b, s = ph[i]
        if s not in PHONE_NASAL or ph[i - 1][2] not in MFA_VOWELS or ph[i + 1][2] not in MFA_VOWELS:
            continue
        mur = _fr(t0, a, b)
        v1, v2 = _fr(t0, *ph[i - 1][:2]), _fr(t0, *ph[i + 1][:2])
        if len(mur) < MUR_MIN or len(v1) < VOW_MIN or len(v2) < VOW_MIN:
            continue
        core = mur[CORE_SKIP[0]: len(mur) - CORE_SKIP[1]]
        vs = vow_all if all_vowels else [v1, v2]
        vow = np.concatenate([v[VOW_SKIP: len(v) - VOW_SKIP] for v in vs])
        if len(core) >= CORE_MIN and len(vow) >= VOW_MIN:
            out.append((PHONE_NASAL[s], core, vow))
    return out


def _clip_in(t, clips) -> bool:
    return bool(np.any((clips >= t["u"][0] * HOP_S) & (clips <= (t["u"][1] + 1) * HOP_S)))


def target_aligned(session: Path, priv: Path):
    idx = json.loads((priv / "mfa" / "index.json").read_text(encoding="utf-8"))
    F = _Files(session)
    takes, log = [], list(idx["log"])
    for t in [x for x in idx["takes"] if x["block"] == 2]:
        V, clips = F.get(t["file"])
        if _clip_in(t, clips):
            log.append(f"{t['id']}: clipped, dropped")
            continue
        ph = _phones(priv, t["id"])
        pr = [x for x in (_nasal_pairs(ph, t["t0"]) if ph else []) if x[0] == t["nasal"]]
        if len(pr) != 1:
            log.append(f"{t['id']} ({t['vowel']} /{t['nasal']}/): {'no alignment' if ph is None else 'murmur or vowels too short'}, dropped")
            continue
        _, core, vow = pr[0]
        lc, bc = frame_feats(V[core])
        lv, bv = frame_feats(V[vow])
        takes.append(dict(id=t["id"], vowel=t["vowel"], nasal=t["nasal"], murmur_ms=int((len(core) + sum(CORE_SKIP)) * 10),
                          lev_core=lc, b_core=bc, lev_vow=lv, b_vow=bv))
    tgt = {}
    for p in PLACES:
        ctx = []
        for v in VOWEL_PHONE:
            T = [x for x in takes if x["nasal"] == p and x["vowel"] == v]
            if not T:
                continue
            cat = lambda k: np.concatenate([x[k] for x in T])  # noqa: E731
            ctx.append(dict(vowel=v, n_takes=len(T), level=float(np.median(cat("lev_core")) - np.median(cat("lev_vow"))),
                            bands=(np.median(cat("b_core"), 0) - np.median(cat("b_vow"), 0)).tolist()))
        tgt[p] = dict(contexts=ctx, level=float(np.mean([c["level"] for c in ctx])) if ctx else None,
                      bands=np.mean([c["bands"] for c in ctx], 0).tolist() if ctx else None)
    (priv / "target.json").write_text(json.dumps(dict(target=tgt, log=log, n_takes=len(takes),
                                                      takes=[dict(id=x["id"], vowel=x["vowel"], nasal=x["nasal"], murmur_ms=x["murmur_ms"]) for x in takes]),
                                                 indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(log) or "no drops")
    print(f"{len(takes)} takes kept; contexts per place: " + ", ".join(f"/{p}/ {len(tgt[p]['contexts'])}" for p in PLACES))


def check_aligned(session: Path, priv: Path):
    idx = json.loads((priv / "mfa" / "index.json").read_text(encoding="utf-8"))
    tgt = json.loads((priv / "target.json").read_text(encoding="utf-8"))["target"]
    F = _Files(session)
    groups = {}
    for t in [x for x in idx["takes"] if x["block"] in (3, 4)]:
        V, clips = F.get(t["file"])
        ph = _phones(priv, t["id"])
        if ph is None or (t["block"] == 3 and _clip_in(t, clips)):
            continue
        for nas, core, vow in _nasal_pairs(ph, t["t0"]):
            if t["block"] == 3 and nas != t["nasal"]:
                continue
            key = f"words_{nas}" if t["block"] == 3 else "sentences_pooled"
            groups.setdefault(key, []).append((t["file"], core, vow))
    res = {}
    for key, items in groups.items():
        lc = np.concatenate([frame_feats(F.get(f)[0][c])[0] for f, c, _ in items])
        bc = np.concatenate([frame_feats(F.get(f)[0][c])[1] for f, c, _ in items])
        lv = np.concatenate([frame_feats(F.get(f)[0][v])[0] for f, _, v in items])
        bv = np.concatenate([frame_feats(F.get(f)[0][v])[1] for f, _, v in items])
        res[key] = dict(n=len(items), level=float(np.median(lc) - np.median(lv)), bands=(np.median(bc, 0) - np.median(bv, 0)).tolist())
    tmean = dict(level=float(np.mean([tgt[p]["level"] for p in PLACES])), bands=np.mean([tgt[p]["bands"] for p in PLACES], 0).tolist())
    flags = {}
    for k, v in res.items():
        ref = tgt[k.split("_")[1]] if k.startswith("words_") else tmean
        dif = [v["level"] - ref["level"]] + [a - b for a, b in zip(v["bands"], ref["bands"])]
        v["diff_from_target"] = dif
        flags[k] = bool(np.max(np.abs(dif)) > 2.0)
    (priv / "check.json").write_text(json.dumps(dict(results=res, flags=flags), indent=1), encoding="utf-8")
    print("differs from block 2's target by more than 2 dB (level or any band): "
          + (", ".join(f"{k} (n={res[k]['n']}): {'yes' if v else 'no'}" for k, v in flags.items()) or "no murmurs long enough"))


def partb_aligned(session: Path, priv: Path, out_dir: Path):
    """As `partb`, with aligned spans: per murmur, core median minus the median over every vowel of its take."""
    idx = json.loads((priv / "mfa" / "index.json").read_text(encoding="utf-8"))
    F = _Files(session)
    per, log = {}, []
    for t in [x for x in idx["takes"] if x["block"] == 5]:
        V, clips = F.get(t["file"])
        ph = _phones(priv, t["id"])
        if ph is None or _clip_in(t, clips):
            continue
        for nas, core, vow in _nasal_pairs(ph, t["t0"], all_vowels=True):
            lc, bc = frame_feats(V[core])
            lv, bv = frame_feats(V[vow])
            per.setdefault((nas, t["register"]), []).append([np.median(lc) - np.median(lv), *(np.median(bc, 0) - np.median(bv, 0))])
    rng = np.random.default_rng(177)
    res, hits = {}, {}
    for p in PLACES:
        a, b = np.array(per.get((p, "M1"), [])), np.array(per.get((p, "M2"), []))
        if len(a) < 2 or len(b) < 2:
            log.append(f"/{p}/: too few murmurs (M1 {len(a)}, M2 {len(b)})")
            continue
        diff = b.mean(0) - a.mean(0)
        boot = np.array([b[rng.integers(0, len(b), len(b))].mean(0) - a[rng.integers(0, len(a), len(a))].mean(0) for _ in range(1000)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        res[p] = dict(n_m1=len(a), n_m2=len(b), diff=diff.tolist(), lo=lo.tolist(), hi=hi.tolist())
        hits[p] = [bool(abs(diff[k]) >= 2.0 and (lo[k] > 0 or hi[k] < 0)) for k in range(1, 5)]
    names = [f"{lo}-{hi}" for lo, hi in BANDS]
    counts = [sum(hits[p][k] for p in hits) for k in range(4)]
    reading = ("the murmur's shape changes with register" if max(counts, default=0) >= 2
               else "no sign" if not any(any(h) for h in hits.values()) else "mixed")
    (priv / "partb.json").write_text(json.dumps(dict(results=res, hits=hits, reading=reading, log=log), indent=1), encoding="utf-8")
    big = max((abs(res[p]["diff"][k]) for p in res for k in range(1, 5)), default=float("nan"))
    lines = [f"D-177 Part B (register, block 5): {reading}",
             "  murmurs per nasal (M1 / M2): " + ", ".join(f"/{p}/ {res[p]['n_m1']} / {res[p]['n_m2']}" for p in res),
             "  bands meeting the bar (number of nasals): " + (", ".join(f"{names[k]} Hz ({counts[k]})" for k in range(4) if counts[k]) or "none"),
             f"  largest |M2 - M1| in any band: {big:.1f} dB"] + [f"  {x}" for x in log]
    print("\n".join(lines))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "d177_partb.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    a = sys.argv[1:]
    if a[:1] == ["prep"] and len(a) == 3:
        prep(Path(a[1]), Path(a[2]))
    elif a[:1] == ["target"] and len(a) == 3:
        target_aligned(Path(a[1]), Path(a[2]))
    elif a[:1] == ["calib"] and len(a) == 2:
        calib(Path(a[1]))
    elif a[:1] == ["features"]:
        features()
    elif a[:1] == ["probe"] and len(a) == 3:
        probe(Path(a[1]), Path(a[2]))
    elif a[:1] == ["check"] and len(a) == 3:
        check_aligned(Path(a[1]), Path(a[2]))
    elif a[:1] == ["partb"] and len(a) == 4:
        partb_aligned(Path(a[1]), Path(a[2]), Path(a[3]))
    else:
        raise SystemExit(__doc__)
