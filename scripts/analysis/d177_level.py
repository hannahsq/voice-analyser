r"""D-177: do level and the band above 3 kHz matter for KL's murmurs (A5, A6 against D-176's A4), and does a murmur's
shape against its vowel change with register (Part B)? Targets come from a private recording session (inference only):
its paths are arguments, and everything derived from it (targets, gains, gate values, per-take numbers) is written to
PRIVATE_DIR, never to the repo. See decisions.md D-177.

    python d177_level.py target SESSION_DIR PRIVATE_DIR    (CPU: the private target from block 2)
    python d177_level.py calib PRIVATE_DIR                 (CPU: A5 and A6 gains on D-170's fitting clips, filter, gate)
    python d177_level.py features                          (GPU, VA_DEVICE=cuda: trunk output on A5's and A6's KL clips)
    python d177_level.py probe PRIVATE_DIR OUT_DIR         (CPU: probes, the rule; OUT_DIR gets no private values)
    python d177_level.py check SESSION_DIR PRIVATE_DIR     (CPU: blocks 3-4 against the target; reported)
    python d177_level.py partb SESSION_DIR PRIVATE_DIR     (CPU: block 5, M2 against M1)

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


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    a = sys.argv[1:]
    if a[:1] == ["target"] and len(a) == 3:
        target(Path(a[1]), Path(a[2]))
    elif a[:1] == ["calib"] and len(a) == 2:
        calib(Path(a[1]))
    elif a[:1] == ["features"]:
        features()
    elif a[:1] == ["probe"] and len(a) == 3:
        probe(Path(a[1]), Path(a[2]))
    else:
        raise SystemExit(__doc__)
