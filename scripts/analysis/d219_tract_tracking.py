r"""D-219: per-frame tract shapes from audio (roadmap S1). See decisions.md D-219.

    python d219_tract_tracking.py render      (CPU: articulated C and U tube clips, seed 5219, per-frame labels from
                                               the sampler's keyframe record)
    python d219_tract_tracking.py heads       (GPU: D-218's head refitted for each trunk, weights kept; predictions on
                                               D-218's evaluation clips for the reproduction check)
    python d219_tract_tracking.py features    (GPU, short bursts: per-frame head outputs and readings on Part A's clips
                                               and on Hillenbrand dev)
    python d219_tract_tracking.py report      (CPU: smoothing, tracking, lag, the shape's poles, the rule)

Frames: those the trunk calls voiced and sonorant with f0 > 0 (D-203's rule). Channel augmentation: teacher v3's,
draw [5219, k] on Part A's clips.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("D219_CACHE", ROOT / "cache/d219"))  # smoke tests set another
REP = Path(os.environ.get("D219_REP", ROOT / "reports/analysis/d219"))
SEED = 5219
N = int(os.environ.get("D219_N", 2000))  # registered: 2000 (smoke tests set fewer)
HILL_MAX = int(os.environ.get("D219_HILL_MAX", 10 ** 9))  # smoke tests only
WORKERS = int(os.environ.get("D219_WORKERS", 10))
TRUNKS = {"bi1": "d211_bi_s1_b20k", "bi2": "d211_bi_s2_b20k", "v31": "d040_5b_s2_b20k"}
DECIDE_SEEDS = ("bi1", "bi2")
TARGETS = ("q1", "q2", "L", "phar", "oral", "pg", "pm", "epi")
DECIDE = ("q1", "q2", "phar")
EPI_SECTIONS = 6
PHARYNX_SECTIONS = 22
RESIDUAL_MAX = 0.01
BAR_TRACK, BAR_RATIO, REPRO_TOL = 0.10, 1.25, 0.01
LAGS = range(-10, 11)
Q_GRID = (1e-4, 1e-3, 1e-2, 1e-1)
SMOOTHERS = ("raw", "med5", "med9") + tuple(f"rts{q:g}" for q in Q_GRID)
SAMPLE_EVERY, SAMPLE_FIRST = 25, 10  # Part A's synthetic-ratio times: every 250 ms from 100 ms
F_MAX = 5000.0


def _mod(name):
    if name in sys.modules:
        return sys.modules[name]
    sys.path.insert(0, str(ROOT / "scripts/analysis"))
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/analysis/{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------- rendering

def _cfgs():
    import d196_factorial as fac
    fix = dict(duration_s=(2.0, 4.0), p_nasal=0.0, acoustic_labels=True, interactive_acoustic_labels=True)
    return {a: replace(fac.cfg_for(cell)[1], **fix) for a, cell in
            (("C", "tube_c.chi.turb.story"), ("U", "tube_u.chi.turb.story"))}


def _frame_labels(cap: dict, hop_ctrl: int) -> dict:
    """Per-frame tract labels from the keyframe record (D-219): the frame's shape is its two keyframes' blend at its
    weight; q1, q2, pg, pm linear along the target path (exact for Story's model without a constriction)."""
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.sampler import KEYFRAMES_PER_STEP
    kf, drawn, n = cap["kf"], cap["drawn"], cap["n"]
    fi = np.arange(0, n - 1, hop_ctrl)
    block, w, nxt = kf["block"][fi], kf["w"][fi], kf["nxt"][fi]
    pos = (block + w) / KEYFRAMES_PER_STEP
    info = [d[2] for d in drawn]
    T = np.arange(len(info), dtype=float)
    out = {k: np.interp(pos, T, [i[s] for i in info]) for k, s in (("q1", "q1"), ("q2", "q2"), ("pg", "pg_cm"), ("pm", "pm_cm"))}
    con = np.array([i.get("constrict") is not None for i in info])
    lo, hi = np.floor(pos).astype(int), np.minimum(np.ceil(pos).astype(int), len(info) - 1)
    out["constrict"] = con[lo] | con[hi]
    shapes = kf["shapes"]
    L, ph, ep = (np.zeros(len(fi)) for _ in range(3))
    memo = {}
    for i, (b, ww, nx) in enumerate(zip(block, w, nxt)):
        key = (int(b), int(nx), round(float(ww), 9))
        if key not in memo:
            s = isrc.blend_shapes(shapes[b], shapes[nx], float(ww)) if ww > 0 else shapes[b]
            memo[key] = (s.lengths.sum(), s.lengths[:PHARYNX_SECTIONS].sum(), s.areas[:EPI_SECTIONS].mean())
        L[i], ph[i], ep[i] = memo[key]
    out.update(L=L, phar=ph, oral=L - ph, epi=ep, pos=pos, moving=np.abs(pos - np.round(pos)) > 1e-6)
    return out


def _one(k):
    lab = CACHE / "labels" / f"{k:05d}.npz"
    if lab.exists() and all((CACHE / "clips" / a / f"{k:05d}.npz").exists() for a in ("C", "U")):
        return
    from voice_analyser_synth.synth import interactive, sampler
    cfgs = _cfgs()
    orig = sampler._interactive_tract
    clips, caps = {}, {}
    for a in ("C", "U"):
        cap: dict = {}

        def wrap(spk, drawn, tt, widths, n, glottis, sub_gain, *args, kf_out=None, **kw):
            d = {} if kf_out is None else kf_out  # C's own record (its acoustic labels) is passed through unchanged
            r = orig(spk, drawn, tt, widths, n, glottis, sub_gain, *args, kf_out=d, **kw)
            cap.update(kf=d, drawn=drawn, n=n)
            return r
        sampler._interactive_tract = wrap
        try:
            clips[a] = sampler.generate(k, cfgs[a], SEED)
        finally:
            sampler._interactive_tract = orig
        caps[a] = cap
    qa, qb = ([d[2]["q1"] for d in caps[a]["drawn"]] for a in ("C", "U"))
    assert np.allclose(qa, qb, rtol=0, atol=1e-12), "C and U drew different targets"
    hop_ctrl = int(round(cfgs["C"].hop_s * 1000))
    d = _frame_labels(caps["C"], hop_ctrl)
    c = clips["C"]
    nf = len(d["q1"])
    assert len(c.labels["voiced"]) == nf, (len(c.labels["voiced"]), nf)
    d["Fa"] = c.labels["formants_acoustic"][:, :4]
    d["F"] = c.labels["formants"][:, :4]
    d["voiced"] = c.labels["voiced"]
    d["residual"] = float(interactive.residual_oscillation(c.audio, clips["U"].audio))
    for a, cl in clips.items():
        np.savez(CACHE / "clips" / a / f"{k:05d}.npz", audio=cl.audio.astype(np.float32), voiced=cl.labels["voiced"])
    np.savez(lab, **d)


def render():
    for a in ("C", "U"):
        (CACHE / "clips" / a).mkdir(parents=True, exist_ok=True)
    (CACHE / "labels").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for n, _ in enumerate(ex.map(_one, range(N), chunksize=2), 1):
            if n % 250 == 0:
                print(f"rendered {n}/{N}", flush=True)
    print(f"rendered {N}", flush=True)


def _labels() -> list[dict]:
    return [dict(np.load(CACHE / "labels" / f"{k:05d}.npz")) for k in range(N)]


# ---------------------------------------------------------------- heads

def _dev():
    from vocal_analysis.device import DeviceConfig, setup_device
    return setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))


def heads():
    import torch
    d218 = _mod("d218_tract_head")
    dev = _dev()
    lab = d218._labels(d218.TRAIN, d218.N_TRAIN)
    tr_c, va_c = d218._split(lab)
    for tk in TRUNKS:
        outp = CACHE / f"head_{tk}.pt"
        if outp.exists():
            continue
        f = d218.fit(tk, dev, lab, tr_c, va_c)
        preds = {}
        for a in ("C", "U"):
            z = np.load(d218._featfile("eval", tk, a))
            preds[f"frames_{a}"] = d218.predict(z["h"], f["net"], f["mx"], f["sx"], f["my"], f["sy"], dev).astype(np.float32)
            preds[f"off_{a}"] = z["off"]
        np.savez(CACHE / f"repro_{tk}.npz", epochs=len(f["log"]), **preds)
        torch.save({"state": {k: v.cpu() for k, v in f["net"].state_dict().items()},
                    **{k: f[k] for k in ("mx", "sx", "my", "sy", "log", "best")}, "targets": TARGETS}, outp)
        print(f"head {tk}: {len(f['log'])} epochs, best val loss {f['best']:.4f}", flush=True)
        del f
        torch.cuda.empty_cache()


def _load_head(tk, dev):
    import torch
    z = torch.load(CACHE / f"head_{tk}.pt", weights_only=False)
    net = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, len(TARGETS))).to(dev)
    net.load_state_dict(z["state"])
    net.eval()
    return net, z["mx"], z["sx"], z["my"], z["sy"]


# ---------------------------------------------------------------- features

def _featfile(tk, arm):
    return CACHE / f"feat_{tk}_{arm}.npz"


def features():
    import torch
    d203 = _mod("d203_tract_probe")
    d45 = _mod("d045_discriminator")
    d150 = _mod("d150_dev_dropped")
    d218 = _mod("d218_tract_head")
    from vocal_analysis.synth.channel import ChannelConfig, augment
    dev = _dev()
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})

    def audio(k, arm):
        z = np.load(CACHE / "clips" / arm / f"{k:05d}.npz")
        x, voiced = z["audio"], z["voiced"]
        mask = np.pad(np.repeat(voiced, 160), (0, max(0, len(x) - 160 * len(voiced))))[: len(x)]
        return augment(x.astype(np.float64), np.random.default_rng([SEED, k]), channel, mask, codec_stream=False)[0]

    tokens = None
    for tk in TRUNKS:
        todo = [a for a in ("C", "U") if not _featfile(tk, a).exists()]
        hill = CACHE / f"hill_{tk}.npz"
        if not todo and hill.exists():
            continue
        m = d203.V31(d218.CKPT[tk], dev)
        head = _load_head(tk, dev)
        for a in todo:
            cols = {k: [] for k in ("pred", "voiced_p", "sonorant_p", "f0", "F")}
            off = [0]
            for k in range(N):
                r = m.file(audio(k, a).astype(np.float32))
                cols["pred"].append(d218.predict(r["h"], *head, dev).astype(np.float32))
                for c in ("voiced_p", "sonorant_p", "f0", "F"):
                    cols[c].append(np.asarray(r[c], np.float32))
                off.append(off[-1] + len(r["f0"]))
            np.savez(_featfile(tk, a), off=np.array(off), **{c: np.concatenate(v) for c, v in cols.items()})
            print(f"features {tk} {a}: {N} clips, {off[-1]} frames", flush=True)
        if not hill.exists():
            if tokens is None:
                tokens = []
                for i, (row, it, y) in enumerate(d150._tokens()):
                    if i >= HILL_MAX:
                        break
                    tokens.append((row.speaker_id, it.meta["vowel"], np.asarray(it.times), np.asarray(it.formants)[:, :3],
                                   np.asarray(y, np.float32)))
            rows = {k: [] for k in ("speaker", "vowel", "gold", "read", "pred")}
            for spk, vowel, times, gold, y in tokens:
                r = m.file(y)
                pred = d218.predict(r["h"], *head, dev)
                for t, g in zip(times, gold):
                    if not (np.isfinite(t) and np.all(np.isfinite(g))):
                        continue
                    i = int(round(t / d150.HOP))
                    kk = np.arange(max(0, i - 2), min(len(r["voiced_p"]), i + 3))
                    kk = kk[(r["voiced_p"][kk] > 0.5) & np.all(np.isfinite(r["F"][kk, :3]), 1)]
                    if len(kk) < 2:
                        continue
                    rows["speaker"].append(spk)
                    rows["vowel"].append(vowel)
                    rows["gold"].append(g)
                    rows["read"].append(np.median(r["F"][kk, :3], 0))
                    rows["pred"].append(np.median(pred[kk], 0))
            np.savez(hill, **{k: np.array(v) for k, v in rows.items()})
            print(f"hillenbrand {tk}: {len(tokens)} tokens, {len(rows['gold'])} labelled times", flush=True)
        del m, head
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- report helpers

def _poles_batch(rows):
    """Closed F1-F3 of build_shape(q1, q2, L, pharynx_ratio) per row (q1, q2, L, phar); NaN where it fails."""
    from voice_analyser_synth.synth import tube
    out = np.full((len(rows), 3), np.nan)
    for i, (q1, q2, L, ph) in enumerate(rows):
        if not (np.isfinite([q1, q2, L, ph]).all() and 0 < ph < L):
            continue
        try:
            f, _ = tube.poles(tube.build_shape(q1, q2, L, pharynx_ratio=ph / (L - ph)), F_MAX)
        except (RuntimeError, ValueError, FloatingPointError):
            continue
        k = min(3, len(f))
        out[i, :k] = f[:k]
    return out


def _poles(rows: np.ndarray) -> np.ndarray:
    if len(rows) == 0:
        return np.zeros((0, 3))
    chunks = np.array_split(rows, max(1, min(len(rows) // 50, WORKERS * 8)))
    with ProcessPoolExecutor(WORKERS) as ex:
        return np.concatenate(list(ex.map(_poles_batch, chunks)))


def _cents(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1200 * np.abs(np.log2(a / b))


def _r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 3:
        return np.nan
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def _rts(Y, M, r, q):
    """Random-walk Kalman filter and Rauch-Tung-Striebel smoother, vectorised over clips: Y (clips, frames), M the
    frames observed (others predicted only), observation variance r, process variance q per frame."""
    n, T = Y.shape
    xf, Pf = np.zeros((n, T)), np.zeros((n, T))
    x = np.where(M[:, 0], Y[:, 0], 0.0)
    P = np.where(M[:, 0], r, 1e12)
    first = M[:, 0].copy()
    xf[:, 0], Pf[:, 0] = x, P
    for t in range(1, T):
        Pp = P + q
        K = np.where(M[:, t], Pp / (Pp + r), 0.0)
        new = M[:, t] & ~first  # the first observation initialises the state
        x = np.where(new, Y[:, t], x + K * (np.nan_to_num(Y[:, t]) - x))
        P = np.where(new, r, (1 - K) * Pp)
        first |= M[:, t]
        xf[:, t], Pf[:, t] = x, P
    xs = xf.copy()
    for t in range(T - 2, -1, -1):
        G = Pf[:, t] / (Pf[:, t] + q)
        xs[:, t] = xf[:, t] + G * (xs[:, t + 1] - xf[:, t])
    return xs


def _smooth(seqs: list[tuple[np.ndarray, np.ndarray]], method: str, r: float) -> list[np.ndarray]:
    """Each clip's (frame index, prediction) on its selected frames, smoothed; returns the smoothed predictions."""
    from scipy.ndimage import median_filter
    if method == "raw":
        return [p for _, p in seqs]
    if method.startswith("med"):
        w = int(method[3:])
        return [median_filter(p, size=w, mode="nearest") if len(p) else p for _, p in seqs]
    q = float(method[3:]) * r
    T = max((int(i.max()) + 1 for i, _ in seqs if len(i)), default=1)
    Y, M = np.full((len(seqs), T), np.nan), np.zeros((len(seqs), T), bool)
    for c, (i, p) in enumerate(seqs):
        Y[c, i], M[c, i] = p, True
    xs = _rts(Y, M, r, q)
    return [xs[c, i] for c, (i, _) in enumerate(seqs)]


# ---------------------------------------------------------------- report

def _repro(lines, res):
    """Reproduction: the refitted heads' clip-mean R^2 on D-218's evaluation clips against D-218's; and each head's
    per-frame observation variance on C (the smoother's r)."""
    d203 = _mod("d203_tract_probe")
    d218 = _mod("d218_tract_head")
    lab = d218._labels(d218.D203, d218.N_EVAL)
    ok = (lab["residual"] <= d203.RESIDUAL_MAX) & np.all(np.isfinite(lab["F"][:, :4]), 1)
    ok &= np.all(np.isfinite(lab["Fa"][:, :4]) & np.isfinite(lab["Ba"][:, :4]), 1)
    for tk in d218.TRUNKS:
        for a in ("C", "U"):
            ok &= np.load(d218._featfile("eval", tk, a))["n"] > 0
    keep = np.flatnonzero(ok)
    ref = json.loads((d218.REP / "d218.json").read_text(encoding="utf-8"))
    ti = {t: i for i, t in enumerate(TARGETS)}
    lines.append(f"Reproduction (D-218's evaluation clips, {len(keep)} kept; clip-mean head R^2 on C, refit vs D-218; "
                 f"tolerance {REPRO_TOL})")
    rvar, allok = {}, True
    for tk in TRUNKS:
        z = np.load(CACHE / f"repro_{tk}.npz")
        fr, off = z["frames_C"], z["off_C"]
        cm = np.stack([fr[off[j]:off[j + 1]].mean(0) for j in keep])
        row = []
        for t in DECIDE:
            new, old = _r2(lab[t][keep], cm[:, ti[t]]), ref[f"{tk}|{t}"]["head_C"]
            good = abs(new - old) <= REPRO_TOL
            allok &= bool(good) if tk in DECIDE_SEEDS else True
            res[f"repro|{tk}|{t}"] = [new, old]
            row.append(f"{t} {new:.3f} vs {old:.3f}{'' if good else ' (OUTSIDE)'}")
        lines.append(f"  {TRUNKS[tk]:18s} epochs {int(z['epochs'])}; " + "; ".join(row))
        yy = np.stack([lab[t][keep].astype(float) for t in TARGETS], 1)
        resid = np.concatenate([fr[off[j]:off[j + 1]] - yy[c] for c, j in enumerate(keep)])
        rvar[tk] = resid.var(0)
    res["repro_ok"] = allok
    lines.append(f"  -> {'reproduced' if allok else 'NOT reproduced on a B+I head (see above)'}")
    return rvar


def _part_a(labs, keep, lines, res, rvar):
    d218_res = json.loads((_mod("d218_tract_head").REP / "d218.json").read_text(encoding="utf-8"))
    ti = {t: i for i, t in enumerate(TARGETS)}
    rng = np.random.default_rng([SEED, 1])
    perm = rng.permutation(keep)
    half_a, half_b = set(perm[: len(perm) // 2].tolist()), set(perm[len(perm) // 2:].tolist())
    lines.append(f"Part A: {len(keep)} speaker draws kept (residual <= {RESIDUAL_MAX}), half A {len(half_a)}, half B "
                 f"{len(half_b)}; moving frames {np.mean(np.concatenate([labs[k]['moving'] for k in keep])):.2f} of all")
    feats = {(tk, a): np.load(_featfile(tk, a)) for tk in TRUNKS for a in ("C", "U")}
    chosen, tracks = {}, {}
    for tk in TRUNKS:
        per = {}
        for a in ("C", "U"):
            z = feats[(tk, a)]
            off = z["off"]
            seqs = {}
            for k in keep:
                nf = min(off[k + 1] - off[k], len(labs[k]["q1"]))
                s = slice(off[k], off[k] + nf)
                sel = np.flatnonzero((z["voiced_p"][s] > 0.5) & (z["sonorant_p"][s] > 0.5) & (z["f0"][s] > 0))
                seqs[k] = (sel, z["pred"][s][sel])
            per[a] = seqs
        # smoothing: chosen on half A (C), per head
        scores = {}
        sm = {}
        for meth in SMOOTHERS:
            for a in ("C", "U"):
                out = {}
                for t in TARGETS:
                    ks = list(per[a])
                    sq = [(per[a][k][0], per[a][k][1][:, ti[t]]) for k in ks]
                    for k, v in zip(ks, _smooth(sq, meth, float(rvar[tk][ti[t]]))):
                        out.setdefault(k, {})[t] = v
                sm[(meth, a)] = out
            sA = [k for k in per["C"] if k in half_a]
            scores[meth] = float(np.mean([_r2(np.concatenate([labs[k][t][per["C"][k][0]] for k in sA]),
                                              np.concatenate([sm[(meth, "C")][k][t] for k in sA])) for t in DECIDE]))
        best = max(SMOOTHERS, key=lambda m: scores[m])
        chosen[tk] = best
        res[f"smooth|{tk}"] = {"scores_half_a": scores, "chosen": best}
        lines.append(f"  {TRUNKS[tk]}: smoothers on half A (mean R^2, q1 q2 phar, C): " +
                     ", ".join(f"{m} {scores[m]:.3f}" for m in SMOOTHERS) + f" -> {best}")

        def r2_on(meth, a, ks, t, which=None):
            ys, ps = [], []
            for k in ks:
                sel = per[a][k][0]
                y = labs[k][t][sel]
                p = sm[(meth, a)][k][t]
                if which is not None:
                    mv = labs[k]["moving"][sel]
                    y, p = (y[mv], p[mv]) if which == "moving" else (y[~mv], p[~mv])
                ys.append(y)
                ps.append(p)
            return _r2(np.concatenate(ys), np.concatenate(ps))
        hb = [k for k in keep if k in half_b]
        row, n_ok = [], 0
        for t in TARGETS:
            vC, vU = r2_on(best, "C", hb, t), r2_on(best, "U", hb, t)
            raw = r2_on("raw", "C", hb, t)
            mv, st = r2_on(best, "C", hb, t, "moving"), r2_on(best, "C", hb, t, "steady")
            res[f"track|{tk}|{t}"] = {"C": vC, "U": vU, "C_raw": raw, "C_moving": mv, "C_steady": st}
            if t in DECIDE:
                bar = d218_res[f"frame|{tk}|{t}"][0] - BAR_TRACK
                good = vC >= bar
                n_ok += good
                res[f"track|{tk}|{t}"]["bar"] = bar
                row.append(f"{t} {vC:.3f} (raw {raw:.3f}; bar {bar:.3f}{', ok' if good else ''}; moving {mv:.3f}, "
                           f"steady {st:.3f}; U {vU:.3f})")
        tracks[tk] = n_ok >= 2
        lines.append(f"    half B, {best}, per-frame R^2 on C: " + "; ".join(row) + f" -> tracks {tracks[tk]}")
        lines.append("    reported, every target C (U): " + ", ".join(
            f"{t} {res[f'track|{tk}|{t}']['C']:.3f} ({res[f'track|{tk}|{t}']['U']:.3f})" for t in TARGETS))
        # lag on q1 (raw predictions), clips with a transition
        lags = []
        for k in keep:
            sel, p = per["C"][k]
            if not labs[k]["moving"].any() or len(sel) < 20:
                continue
            truth = labs[k]["q1"]
            pq = p[:, ti["q1"]]
            best_s, best_c = None, -np.inf
            for s in LAGS:
                j = sel - s
                okk = (j >= 0) & (j < len(truth))
                if okk.sum() < 10 or np.std(truth[j[okk]]) < 1e-9:
                    continue
                c = np.corrcoef(pq[okk], truth[j[okk]])[0, 1]
                if c > best_c:
                    best_s, best_c = s, c
            if best_s is not None:
                lags.append(best_s)
        res[f"lag|{tk}"] = {"median": float(np.median(lags)) if lags else None, "n": len(lags),
                            "iqr": np.percentile(lags, [25, 75]).tolist() if lags else None}
        lines.append(f"    lag of q1 (frames, + = the head behind the tract), median over {len(lags)} clips with a "
                     f"transition: {res[f'lag|{tk}']['median']} (IQR {res[f'lag|{tk}']['iqr']})")
    return tracks, per_c_points(labs, keep, feats)


def per_c_points(labs, keep, feats):
    """Part A's synthetic-ratio points on C: every SAMPLE_EVERY frames, the median over voiced frames within +-2 of
    the head's outputs and of the model's F1-F3 (as D-150's frames); gold = the acoustic formants at the centre."""
    pts = {}
    for tk in TRUNKS:
        z = feats[(tk, "C")]
        off = z["off"]
        G, R, P = [], [], []
        for k in keep:
            nf = min(off[k + 1] - off[k], len(labs[k]["q1"]))
            vp, F, pr = z["voiced_p"][off[k]:off[k] + nf], z["F"][off[k]:off[k] + nf, :3], z["pred"][off[k]:off[k] + nf]
            for i in range(SAMPLE_FIRST, nf - 2, SAMPLE_EVERY):
                g = labs[k]["Fa"][i, :3]
                if not np.all(np.isfinite(g)):
                    continue
                kk = np.arange(i - 2, i + 3)
                kk = kk[(vp[kk] > 0.5) & np.all(np.isfinite(F[kk]), 1)]
                if len(kk) < 2:
                    continue
                G.append(g)
                R.append(np.median(F[kk], 0))
                P.append(np.median(pr[kk], 0))
        pts[tk] = (np.array(G), np.array(R), np.array(P))
    return pts


def _ratio(gold, read, shp):
    ok = np.all(np.isfinite(shp), 1)
    out = {}
    for f in range(3):
        e_s = np.median(_cents(shp[ok, f], gold[ok, f]))
        e_r = np.median(_cents(read[ok, f], gold[ok, f]))
        out[f"F{f + 1}"] = {"shape_cents": float(e_s), "reading_cents": float(e_r), "ratio": float(e_s / e_r)}
    out["n"], out["n_failed"] = int(ok.sum()), int((~ok).sum())
    return out


def report():
    sys.path.insert(0, str(ROOT / "scripts/analysis"))
    REP.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    L = ["D-219: per-frame tract shapes from audio (S1): D-218's head on articulated tube clips (Part A) and on "
         "Hillenbrand dev (Part B)", ""]
    rvar = _repro(L, res)
    L.append("")
    labs = _labels()
    keep = np.array([k for k in range(N) if labs[k]["residual"] <= RESIDUAL_MAX])
    tracks, pts = _part_a(labs, keep, L, res, rvar)
    ti = {t: i for i, t in enumerate(TARGETS)}
    sh = lambda P: np.stack([P[:, ti["q1"]], P[:, ti["q2"]], P[:, ti["L"]], P[:, ti["phar"]]], 1)  # noqa: E731
    L += ["", "Synthetic ratio (Part A, C, against the acoustic formants): median |cents| of the shape's poles over the "
          "model's own readings'"]
    syn, real, consistent = {}, {}, {}
    for tk in TRUNKS:
        G, R, P = pts[tk]
        syn[tk] = _ratio(G, R, _poles(sh(P)))
        res[f"ratio_syn|{tk}"] = syn[tk]
        L.append(f"  {TRUNKS[tk]:18s} n {syn[tk]['n']} (failed {syn[tk]['n_failed']}): " + "; ".join(
            f"F{f} shape {syn[tk][f'F{f}']['shape_cents']:.0f} c, reading {syn[tk][f'F{f}']['reading_cents']:.0f} c, "
            f"ratio {syn[tk][f'F{f}']['ratio']:.2f}" for f in (1, 2, 3)))
    L += ["", "Real ratio (Hillenbrand dev, every vowel, D-150's frames): the same against gold"]
    hill = {}
    for tk in TRUNKS:
        z = np.load(CACHE / f"hill_{tk}.npz")
        shp = _poles(sh(z["pred"]))
        hill[tk] = (z, shp)
        real[tk] = _ratio(z["gold"], z["read"], shp)
        res[f"ratio_real|{tk}"] = real[tk]
        L.append(f"  {TRUNKS[tk]:18s} n {real[tk]['n']} (failed {real[tk]['n_failed']}): " + "; ".join(
            f"F{f} shape {real[tk][f'F{f}']['shape_cents']:.0f} c, reading {real[tk][f'F{f}']['reading_cents']:.0f} c, "
            f"ratio {real[tk][f'F{f}']['ratio']:.2f}" for f in (1, 2, 3)))
        consistent[tk] = all(real[tk][f"F{f}"]["ratio"] <= BAR_RATIO * syn[tk][f"F{f}"]["ratio"] for f in (1, 2))
    L += ["", f"Rule (B+I's heads): tracks = half-B per-frame R^2 on C >= D-218's steady per-frame R^2 - {BAR_TRACK} on "
          f">= 2 of {', '.join(DECIDE)}; consistent = real ratio <= {BAR_RATIO} x synthetic ratio on F1 and F2"]
    for tk in DECIDE_SEEDS:
        L.append(f"  {TRUNKS[tk]}: tracks {tracks[tk]}, consistent {consistent[tk]} (F1 {real[tk]['F1']['ratio']:.2f} vs "
                 f"bar {BAR_RATIO * syn[tk]['F1']['ratio']:.2f}; F2 {real[tk]['F2']['ratio']:.2f} vs bar "
                 f"{BAR_RATIO * syn[tk]['F2']['ratio']:.2f})")
    T = {tracks[tk] for tk in DECIDE_SEEDS}
    C = {consistent[tk] for tk in DECIDE_SEEDS}
    if len(T) > 1 or len(C) > 1:
        out = "MIXED across seeds: reported, Hannah's call"
    elif T == {True} and C == {True}:
        out = "BOTH HOLD: S1 goes to R1 as it stands"
    elif T == {True}:
        out = "TRACKS ONLY: S1 goes to R1 with the shape fitted to the formant readings as a correction"
    elif C == {True}:
        out = "CONSISTENT ONLY: back to H1 (frame-level training on articulated clips)"
    else:
        out = "NEITHER: back to H1 (frame-level training on articulated clips)"
    if not res["repro_ok"]:
        out += " [the reproduction check failed: see above]"
    res["outcome"] = {"tracks": {tk: tracks[tk] for tk in DECIDE_SEEDS},
                      "consistent": {tk: consistent[tk] for tk in DECIDE_SEEDS}, "text": out}
    L.append("DECISION: " + out)
    # reported: per vowel and sex on Hillenbrand
    L += ["", "Reported: Hillenbrand per sex (speaker-id prefix) and vowel, median |cents| shape / reading, F1 F2 F3"]
    for tk in TRUNKS:
        z, shp = hill[tk]
        sex = np.array([s.split(":")[-1][0] for s in z["speaker"]])
        rows = []
        for grp, m in [(f"sex {g}", sex == g) for g in sorted(set(sex))] + \
                      [(f"/{v}/", z["vowel"] == v) for v in sorted(set(z["vowel"].tolist()))]:
            ok = m & np.all(np.isfinite(shp), 1)
            if ok.sum() < 5:
                continue
            rows.append(f"{grp} ({int(ok.sum())}): " + " ".join(
                f"{np.median(_cents(shp[ok, f], z['gold'][ok, f])):.0f}/{np.median(_cents(z['read'][ok, f], z['gold'][ok, f])):.0f}"
                for f in range(3)))
        L.append(f"  {TRUNKS[tk]}: " + "; ".join(rows))
    (REP / "d219.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d219.json").write_text(json.dumps(res, indent=1, default=_plain), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(ROOT / "scripts/analysis"))
    CACHE.mkdir(parents=True, exist_ok=True)
    {"render": render, "heads": heads, "features": features, "report": report}[sys.argv[1]]()
