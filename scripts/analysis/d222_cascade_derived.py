r"""D-222: closed formants derived from the tract head (D-221) on cascade clips. See decisions.md D-222.

    python d222_cascade_derived.py render     (CPU: K-free and K-story cascade clips, seed 5222)
    python d222_cascade_derived.py heads      (GPU: D-220's arm L and D-221's arm L+F refitted, weights kept; the
                                               reproduction check on D-203's C clips)
    python d222_cascade_derived.py features   (GPU, short bursts: per-frame head outputs and readings)
    python d222_cascade_derived.py reach      (GPU: the reachability floor's fits through E1)
    python d222_cascade_derived.py report     (CPU: exact poles, the reading)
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
CACHE = Path(os.environ.get("D222_CACHE", ROOT / "cache/d222"))
REP = Path(os.environ.get("D222_REP", ROOT / "reports/analysis/d222"))
SEED = 5222
N = int(os.environ.get("D222_N", 600))  # registered: 600 per arm
WORKERS = int(os.environ.get("D222_WORKERS", 12))
ARMS = {"free": "cascade.lf.asp.free", "story": "cascade.lf.asp.story"}
TRUNKS = ("bi1", "bi2")
HEADS = {"L": 0.0, "LF": 1.0}
SAMPLE_EVERY, SAMPLE_FIRST = 25, 10
N_STARTS, N_STEPS = 16, 300
REPRO_TOL = {"L": 0.01, "LF": 0.03}  # amendment 1: L+F's refit varies about 0.02 on q1
UNREACH_C = 50.0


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


# ---------------------------------------------------------------- render

def _render_one(args):
    arm, k = args
    out = CACHE / "clips" / arm / f"{k:05d}.npz"
    if out.exists():
        return
    from voice_analyser_synth.synth import sampler
    fac = _mod("d196_factorial")
    cfg = replace(fac.cfg_for(ARMS[arm])[1], duration_s=(2.0, 4.0), p_nasal=0.0)
    c = sampler.generate(k, cfg, SEED)
    np.savez(out, audio=c.audio.astype(np.float32), voiced=c.labels["voiced"], F=c.labels["formants"][:, :4])


def render():
    for arm in ARMS:
        (CACHE / "clips" / arm).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_render_one, [(a, k) for a in ARMS for k in range(N)], chunksize=4))
    print(f"render: {N} clips per arm", flush=True)


# ---------------------------------------------------------------- heads

def heads():
    import torch
    d218, d220 = _mod("d218_tract_head"), _mod("d220_tract_emulator")
    dev = d220._dev()
    CACHE.mkdir(parents=True, exist_ok=True)
    lab = d220._ext(d218._labels(d218.TRAIN, d218.N_TRAIN), dict(np.load(ROOT / "cache/d220/labels_train.npz")))
    lab_e = d220._ext(d218._labels(d218.D203, d218.N_EVAL), dict(np.load(ROOT / "cache/d220/labels_eval.npz")))
    tr_c, va_c = d218._split(lab)
    emu = d220.Emu(dev)
    ix = {t: i for i, t in enumerate(d220.OUT_T)}
    lines = []
    for tk in TRUNKS:
        todo = [h for h in HEADS if not (CACHE / f"head_{tk}_{h}.pt").exists()]
        if not todo:
            continue
        Xtr, Ytr, Ftr, _ = d220._frames(d218, "train", tk, tr_c, lab)
        Xva, Yva, Fva, _ = d220._frames(d218, "train", tk, va_c, lab)
        z = np.load(d218._featfile("eval", tk, "C"))
        C = np.repeat(np.arange(len(z["off"]) - 1), np.diff(z["off"]))
        for h in todo:
            lam = HEADS[h]
            net, mx, sx, my, sy, log = d220._fit(dev, Xtr, Ytr, Ftr, Xva, Yva, Fva, lam, emu if lam > 0 else None)
            M = d220._clip_means(net, mx, sx, my, sy, z["h"], C, np.arange(len(lab_e["q1"])), dev)
            ref = np.load(ROOT / f"cache/d220/head_{tk}_{'L' if h == 'L' else 'LF1'}.npz")["eval_C"]
            rows = []
            for t in ("q1", "q2", "phar"):
                y = lab_e[t].astype(float)
                rows.append((t, d220._r2(y, M[:, ix[t]]), d220._r2(y, ref[:, ix[t]])))
            ok = all(abs(a - b) <= REPRO_TOL[h] for _, a, b in rows)
            np.save(CACHE / f"evalC_{tk}_{h}.npy", M)
            lines.append(f"{tk} {h}: " + ", ".join(f"{t} {a:.4f} (D-220/221 {b:.4f})" for t, a, b in rows) + f": {'ok' if ok else 'FAILS'}")
            print(lines[-1], flush=True)
            if not ok:
                raise SystemExit(f"FAILED: reproduction check {tk} {h} (tolerance {REPRO_TOL[h]})")
            torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mx": mx, "sx": sx, "my": my,
                        "sy": sy, "epochs": len(log)}, CACHE / f"head_{tk}_{h}.pt")
            del net
            torch.cuda.empty_cache()
    if lines:
        (CACHE / "repro.txt").write_text("\n".join(lines) + "\n")


def _load_head(tk, h, dev):
    import torch
    d220 = _mod("d220_tract_emulator")
    z = torch.load(CACHE / f"head_{tk}_{h}.pt", map_location="cpu", weights_only=False)
    net = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, len(d220.OUT_T))).to(dev)
    net.load_state_dict(z["state"])
    net.eval()
    return net, z["mx"], z["sx"], z["my"], z["sy"]


def _apply(net, mx, sx, my, sy, h, dev):
    import torch
    d220 = _mod("d220_tract_emulator")
    with torch.inference_mode():
        x = torch.from_numpy(((h.astype(np.float32) - mx) / sx).astype(np.float32)).to(dev)
        o = torch.cat([net(x[i:i + 65536]) for i in range(0, len(x), 65536)]).cpu().numpy()
    ci = d220.OUT_T.index("con")
    raw = o * sy + my
    raw[:, ci] = 1 / (1 + np.exp(-o[:, ci]))
    return raw.astype(np.float32)


# ---------------------------------------------------------------- features

def features():
    d203, d45, d218 = _mod("d203_tract_probe"), _mod("d045_discriminator"), _mod("d218_tract_head")
    d220 = _mod("d220_tract_emulator")
    from vocal_analysis.synth.channel import ChannelConfig, augment
    dev = d220._dev()
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})

    def audio(arm, k):
        z = np.load(CACHE / "clips" / arm / f"{k:05d}.npz")
        x, voiced = z["audio"], z["voiced"]
        mask = np.pad(np.repeat(voiced, 160), (0, max(0, len(x) - 160 * len(voiced))))[: len(x)]
        return augment(x.astype(np.float64), np.random.default_rng([SEED, k]), channel, mask, codec_stream=False)[0]

    for tk in TRUNKS:
        todo = [a for a in ARMS if not (CACHE / f"feat_{tk}_{a}.npz").exists()]
        if not todo:
            continue
        m = d203.V31(d218.CKPT[tk], dev)
        hd = {h: _load_head(tk, h, dev) for h in HEADS}
        for a in todo:
            cols = {k: [] for k in ("pred_L", "pred_LF", "voiced_p", "sonorant_p", "f0", "F")}
            off = [0]
            for k in range(N):
                r = m.file(audio(a, k).astype(np.float32))
                for h in HEADS:
                    cols[f"pred_{h}"].append(_apply(*hd[h], r["h"], dev))
                for c in ("voiced_p", "sonorant_p", "f0", "F"):
                    cols[c].append(np.asarray(r[c], np.float32))
                off.append(off[-1] + len(r["f0"]))
            np.savez(CACHE / f"feat_{tk}_{a}.npz", off=np.array(off), **{c: np.concatenate(v) for c, v in cols.items()})
            print(f"features {tk} {a}: {N} clips, {off[-1]} frames", flush=True)


# ---------------------------------------------------------------- sampled frames

def _points(arm, tk):
    """D-219's Part A frames: (clip, centre frame), the label F1-F3, medians of readings and both heads' outputs."""
    z = np.load(CACHE / f"feat_{tk}_{arm}.npz")
    off = z["off"]
    vp, sp, f0, F = z["voiced_p"], z["sonorant_p"], z["f0"], z["F"]
    P = {h: z[f"pred_{h}"] for h in HEADS}
    rows = {"clip": [], "frame": [], "gold": [], "read": [], **{f"pred_{h}": [] for h in HEADS}}
    for k in range(N):
        lab = np.load(CACHE / "clips" / arm / f"{k:05d}.npz")["F"]
        o, nf = off[k], min(off[k + 1] - off[k], len(lab))
        for i in range(SAMPLE_FIRST, nf - 2, SAMPLE_EVERY):
            g = lab[i, :3]
            if not np.all(np.isfinite(g)):
                continue
            kk = np.arange(i - 2, i + 3)
            kk = kk[(vp[o + kk] > 0.5) & (sp[o + kk] > 0.5) & (f0[o + kk] > 0) & np.all(np.isfinite(F[o + kk, :3]), 1)]
            if len(kk) < 2:
                continue
            rows["clip"].append(k)
            rows["frame"].append(i)
            rows["gold"].append(g)
            rows["read"].append(np.median(F[o + kk, :3], 0))
            for h in HEADS:
                rows[f"pred_{h}"].append(np.median(P[h][o + kk], 0))
    return {k: np.array(v) for k, v in rows.items()}


def _gold_union():
    """Every arm's sampled labels (the union over trunks is the same frames' labels; fit them once per arm)."""
    return {a: _points(a, TRUNKS[0]) for a in ARMS}


# ---------------------------------------------------------------- reachability

def reach():
    import torch
    d220 = _mod("d220_tract_emulator")
    dev = d220._dev()
    emu = d220.Emu(dev)
    X = np.load(ROOT / "cache/d220/emu_train.npz")["X"]
    lo, hi = X.min(0), X.max(0)
    names = d220.EMU_IN
    ci = names.index("con")
    con_t = [names.index(t) for t in d220.CON_T]
    for a, pts in _gold_union().items():
        out = CACHE / f"reach_{a}.npz"
        if out.exists():
            continue
        G = pts["gold"]
        n = len(G)
        best_x, best_l = np.zeros((n, len(names))), np.full(n, np.inf)
        tgt = torch.tensor(np.log2(G / 1000.0), dtype=torch.float32, device=dev)
        lo_t, hi_t = torch.tensor(lo, dtype=torch.float32, device=dev), torch.tensor(hi, dtype=torch.float32, device=dev)
        for con in (0, 1):
            g = torch.Generator(device="cpu").manual_seed(SEED + con)
            for s0 in range(0, N_STARTS):
                u = torch.randn(n, len(names), generator=g).to(dev).requires_grad_(True)
                opt = torch.optim.Adam([u], 0.05)
                for _ in range(N_STEPS):
                    x = lo_t + (hi_t - lo_t) * torch.sigmoid(u)
                    x = x.clone()
                    x[:, ci] = float(con)
                    if con == 0:
                        for j, t in zip(con_t, d220.CON_T):
                            x[:, j] = d220.ABSENT[t]
                    lf, _ = emu(x)
                    loss_i = (12.0 * (lf[:, :3] - tgt).abs()).mean(1)
                    opt.zero_grad()
                    loss_i.sum().backward()
                    opt.step()
                with torch.no_grad():
                    x = lo_t + (hi_t - lo_t) * torch.sigmoid(u)
                    x[:, ci] = float(con)
                    if con == 0:
                        for j, t in zip(con_t, d220.CON_T):
                            x[:, j] = d220.ABSENT[t]
                    lf, _ = emu(x)
                    li = (12.0 * (lf[:, :3] - tgt).abs()).mean(1).cpu().numpy()
                    xn = x.cpu().numpy()
                better = li < best_l
                best_l[better], best_x[better] = li[better], xn[better]
            print(f"reach {a}: con {con} done, median E1 loss {np.median(best_l) * 100:.1f} cents", flush=True)
        np.savez(out, x=best_x, emu_cents=best_l * 100)


# ---------------------------------------------------------------- report

def _rows_from_x(x):
    d220 = _mod("d220_tract_emulator")
    return [dict(zip(d220.EMU_IN, map(float, r))) for r in x]


def _rows_from_pred(P):
    d220 = _mod("d220_tract_emulator")
    return d220._params(P)


def _stat(e):
    ok = np.all(np.isfinite(e), 1)
    per = [float(np.median(e[ok, i])) for i in range(3)]
    return per, float(np.mean(per)), int(ok.sum())


def report():
    d220 = _mod("d220_tract_emulator")
    d220.WORKERS = WORKERS
    REP.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    L = ["D-222: closed formants derived from the tract head (D-221) on cascade clips (descriptive)", ""]
    rp = CACHE / "repro.txt"
    L.append("Reproduction check (q1 / q2 / pharynx R^2 on D-203's C clips, refit against D-220 / D-221's):")
    L += ["  " + s for s in rp.read_text().splitlines()] if rp.exists() else ["  (heads fitted earlier; repro.txt missing)"]
    lab_e = None
    for tk in TRUNKS:
        for h in HEADS:
            f = CACHE / f"evalC_{tk}_{h}.npy"
            if not f.exists():
                continue
            if lab_e is None:
                d218 = _mod("d218_tract_head")
                lab_e = d218._labels(d218.D203, d218.N_EVAL)
                keep = np.flatnonzero(np.all(np.isfinite(lab_e["F"][:, :4]), 1) & (lab_e["residual"] <= 0.01))
            M = np.load(f)[keep]
            P = d220._pool(d220._pole_rows, d220._params(M))
            per, mean, n = _stat(d220._cents_err(P[:, :3], lab_e["F"][keep, :3].astype(float)))
            res[f"refit_d203C|{tk}|{h}"] = {"per": per, "mean": mean, "n": n}
            L.append(f"  refit {tk} {h}: pole error on D-203's C clips {per[0]:.0f}/{per[1]:.0f}/{per[2]:.0f} ({mean:.1f})")
    L.append("  (D-220 / D-221 on their kept C clips: L about 60.4 / 61.3, L+F 35.9 / 34.1)")
    L.append("")
    L.append("Median |cents| against the clips' formants, F1 / F2 / F3 (mean)")
    gold = {a: _points(a, TRUNKS[0])["gold"] for a in ARMS}  # the frames reach() fitted
    for a in ARMS:
        for tk in TRUNKS:
            pts = _points(a, tk)
            G = pts["gold"]
            row = {}
            for h in HEADS:
                P = d220._pool(d220._pole_rows, _rows_from_pred(pts[f"pred_{h}"]))
                row[f"derived ({h})"] = _stat(d220._cents_err(P[:, :3], G))
            row["model's readings"] = _stat(d220._cents_err(pts["read"], G))
            res[f"{a}|{tk}"] = {k: {"per": v[0], "mean": v[1], "n": v[2]} for k, v in row.items()}
            rk = "model's readings"
            L.append(f"  K-{a:5s} {d220.TRUNKS[tk]:18s} n {row[rk][2]:5d}: " + "; ".join(
                f"{k} {v[0][0]:.0f}/{v[0][1]:.0f}/{v[0][2]:.0f} ({v[1]:.1f})" for k, v in row.items()))
    L.append("  (D-221, uncoupled tube clips, L+F: about 25 cents mean)")
    L.append("")
    L.append(f"Reachability floor: the closest tube shape to each frame's labelled F1-F3 (fitted through E1, "
             f"{N_STARTS} starts x 2 constriction states, {N_STEPS} steps), scored with the exact tube.poles")
    for a in ARMS:
        z = np.load(CACHE / f"reach_{a}.npz")
        P = d220._pool(d220._pole_rows, _rows_from_x(z["x"]))
        e = d220._cents_err(P[:, :3], gold[a])
        per, mean, n = _stat(e)
        ok = np.all(np.isfinite(e), 1)
        unreach = np.any(e[ok] > UNREACH_C, 1)
        sp = 1200 * np.log2(gold[a][ok, 2] / gold[a][ok, 1])
        bands = [(0, 300), (300, 600), (600, 10 ** 6)]
        by = [(b, float(unreach[(sp >= b[0]) & (sp < b[1])].mean()) if np.any((sp >= b[0]) & (sp < b[1])) else np.nan,
               int(np.sum((sp >= b[0]) & (sp < b[1])))) for b in bands]
        res[f"reach|{a}"] = {"per": per, "mean": mean, "n": n, "unreachable_share": float(unreach.mean()),
                             "by_f2f3_spacing_cents": [[list(b), s, c] for b, s, c in by],
                             "emu_fit_median_cents": float(np.median(z["emu_cents"]))}
        L.append(f"  K-{a:5s} n {n}: {per[0]:.1f}/{per[1]:.1f}/{per[2]:.1f} ({mean:.1f}); frames over {UNREACH_C:.0f} c on "
                 f"some formant: {unreach.mean():.3f}; by F2-F3 spacing (cents) " + ", ".join(
                     f"{b[0]}-{b[1] if b[1] < 10 ** 6 else 'up'}: {s:.3f} (n {c})" for b, s, c in by))
    L.append("")
    lf = {a: np.mean([res[f"{a}|{tk}"]["derived (LF)"]["mean"] for tk in TRUNKS]) for a in ARMS}
    ratio = lf["free"] / lf["story"]
    floor = res["reach|free"]["mean"]
    if ratio <= 1.25 and floor <= 15:
        reading = "derived formants can count on every clip in T2"
    elif floor > 15:
        reading = (f"the cascade's own formants aren't all reachable by the tube (floor {floor:.1f} c; "
                   f"{res['reach|free']['unreachable_share']:.1%} of frames over {UNREACH_C:.0f} c): count derived "
                   "formants on tube clips only, or add a correction head")
    else:
        reading = "reachable, but the head misreads cascade audio (ratio over 1.25): a retrain on the mix may fix it"
    res["reading"] = {"lf_free": lf["free"], "lf_story": lf["story"], "ratio": ratio, "floor_free": floor, "text": reading}
    L.append(f"READING (stated at registration): K-free L+F {lf['free']:.1f} c against K-story {lf['story']:.1f} c "
             f"(ratio {ratio:.2f}, bar 1.25); K-free reachability floor {floor:.1f} c (bar 15): {reading}")
    txt = "\n".join(L)
    print(txt)
    (REP / "d222.txt").write_text(txt + "\n", encoding="utf-8")
    json.dump(res, open(REP / "d222.json", "w"), indent=1, default=_plain)


if __name__ == "__main__":
    {"render": render, "heads": heads, "features": features, "reach": reach, "report": report}[sys.argv[1]]()
