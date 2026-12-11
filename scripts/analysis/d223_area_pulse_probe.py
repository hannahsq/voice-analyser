r"""D-223 (A2): an area-pulse probe on frozen trunks, judged on re-rendered coupled audio. See decisions.md D-223.

    python d223_area_pulse_probe.py render     (CPU, a process pool: D-209-style 1 s clips, training (seed 5223) and
                                                evaluation (seed 5224); per clip the audio and the convention label, and on
                                                evaluation clips the floor's re-render misfit)
    python d223_area_pulse_probe.py features   (GPU, short bursts: each trunk's per-frame h, D-203's frame rule)
    python d223_area_pulse_probe.py heads      (GPU: one probe per trunk; clip estimates on the evaluation clips)
    python d223_area_pulse_probe.py score      (CPU, a process pool: re-render the null and each trunk's estimates)
    python d223_area_pulse_probe.py report

The convention (D-210): D-209's exact inversion at the nominal lung pressure (7,750 dyn/cm^2), the level whose peak area
is nearest `d202.nominal_glottis(L)`'s. The label is that member's period-synchronous cycle (0.3-0.85 s, 200 bins),
rotated so its minimum comes first, normalised to its peak, resampled to 128 points. Every re-render (floor, null,
estimate) uses the clip's true tract and glottis geometry at the nominal pressure, its true f0, and the label's own peak
area (the absolute scale is out of scope).
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "scripts/analysis"
sys.path.insert(0, str(HERE))
CACHE = Path(os.environ.get("D223_CACHE", ROOT / "cache/d223"))  # smoke tests set another
REP = Path(os.environ.get("D223_REP", ROOT / "reports/analysis/d223"))
SETS = {"train": (int(os.environ.get("D223_SEED_TRAIN", 5223)), int(os.environ.get("D223_NTRAIN", 6000))), "eval": (int(os.environ.get("D223_SEED_EVAL", 5224)), int(os.environ.get("D223_NEVAL", 1500)))}
WORKERS = int(os.environ.get("D223_WORKERS", "24"))
TRUNKS = {"bi1": "d211_bi_s1_b20k", "bi2": "d211_bi_s2_b20k", "v31": "d040_5b_s2_b20k"}
DECIDE = ("bi1", "bi2")
CKPT = {k: ROOT / "runs" / r / ("ckpt_020000.pt" if r.startswith("d040") else "ckpt_last.pt") for k, r in TRUNKS.items()}
FS = 16000.0
DUR = 1.0
NOMINAL_P = 7750.0
WIN = (0.15, 0.85)  # inversion window
MEAS = (0.3, 0.85)  # cycle average and misfit
LEVELS = np.exp(np.linspace(np.log(0.2), np.log(5.0), 80))
BINS, NPT = 200, 128
FMAX = 5000.0
BANDS = ((0.0, 1000.0), (1000.0, 2500.0), (2500.0, 5000.0))
F0_EDGES = (80.0, 80.0 * 7.5 ** (1 / 3), 80.0 * 7.5 ** (2 / 3), 600.0)  # log thirds of 80-600 Hz
L_EDGES = (10.0, 10.0 + 10 / 3, 10.0 + 20 / 3, 20.0)
FADE = 0.02  # s, raised-cosine fade in and out on the audio the trunk hears only
HEAD_SEED = 223
STD_EPS = 1e-3
N_PC = 48  # amendment 1: the deciding estimate is projected onto the training labels' 48 leading components
N_BOOT = 1000


def _d9(seed: int):
    import d209_area_ambiguity as d9
    d9.SEED, d9.DUR = seed, DUR
    assert d9.FS == FS
    return d9


# ---------------------------------------------------------------- pulse helpers

def harm_db(y, f0, t0=MEAS[0], t1=MEAS[1]):
    """Harmonic amplitudes (dB) below FMAX over a whole number of periods in [t0, t1); and the harmonics' frequencies."""
    n0, n1 = int(t0 * FS), int(t1 * FS)
    per = FS / f0
    n1 = n0 + int(np.floor((n1 - n0) / per) * per)
    t = np.arange(n0, n1) / FS
    hs = np.arange(1, int(FMAX / f0) + 1) * f0
    A = np.abs(np.exp(-2j * np.pi * np.outer(hs, t)) @ y[n0:n1])
    return 20 * np.log10(A + 1e-12), hs


def misfit(y, yh, f0) -> dict:
    """RMS over harmonics below 5 kHz of the dB difference, its mean removed (gain matched); and by band (the same
    gain, each band's RMS)."""
    if not np.all(np.isfinite(yh)):
        return {"all": np.inf, **{f"b{i}": np.inf for i in range(len(BANDS))}}
    a, hs = harm_db(yh, f0)
    b, _ = harm_db(y, f0)
    d = a - b
    d = d - d.mean()
    out = {"all": float(np.sqrt(np.mean(d ** 2)))}
    for i, (lo, hi) in enumerate(BANDS):
        m = (hs >= lo) & (hs < hi)
        out[f"b{i}"] = float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else np.nan
    return out


def cycle(a, f0):
    """Period-synchronous average of an area over MEAS (a covers WIN)."""
    n0, n1 = int(MEAS[0] * FS), int(MEAS[1] * FS)
    x = a[n0 - int(WIN[0] * FS): n1 - int(WIN[0] * FS)]
    ph = (f0 * (np.arange(n0, n1) / FS)) % 1.0
    k = np.minimum((ph * BINS).astype(int), BINS - 1)
    return np.bincount(k, x, BINS) / np.maximum(np.bincount(k, None, BINS), 1)


def resample(cy, npt=NPT):
    return np.interp(np.linspace(0, len(cy), npt, endpoint=False), np.arange(len(cy) + 1), np.r_[cy, cy[0]])


def area_from(c, f0, n, peak):
    """A periodic area at f0 from one cycle c (any number of points), scaled to the given peak."""
    c = np.maximum(np.asarray(c, float), 0.0)
    ph = (f0 * np.arange(n) / FS) % 1.0
    a = np.interp(ph * len(c), np.arange(len(c) + 1), np.r_[c, c[0]])
    return a / max(c.max(), 1e-12) * peak


def _geom(d9, d):
    """The clip's tract responses and glottis (as `make_clip`), the glottis at the nominal pressure."""
    from voice_analyser_synth.synth import coupling, tube
    from voice_analyser_synth.synth import interactive as isrc
    L = d["L"]
    shape = tube.build_shape(d["q1"], d["q2"], L, area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
    g = coupling.sample_glottis(np.random.default_rng(d["glottis_rng"]), L)
    resp = isrc.tract_responses(shape, FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
    return resp, replace(g, pressure=NOMINAL_P)


def rerender(area, resp, gN, n):
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL
    c = n // CTRL + 1
    return isrc.render(area, [resp], np.zeros(c, np.int64), np.zeros(c), gN, CTRL, FS, True)["pressure"][:n]


# ---------------------------------------------------------------- render

def _clip(args):
    which, i = args
    seed = SETS[which][0]
    out = CACHE / which / f"{i:05d}.npz"
    if out.exists():
        return
    d9 = _d9(seed)
    from d202_resynth_source import nominal_glottis
    d = d9._draw(i)
    area, y, resp, g, shape = d9.make_clip(d)
    n = len(y)
    info = {"f0": d["f0"], "L": d["L"], "family": d9.FAMILIES.index(d["family"]), "true_p": g.pressure}
    if not np.all(np.isfinite(y)):
        np.savez(out, valid=False, why="render", **info)
        return
    ug = d9.glottal_flow(y, resp)
    sl = slice(int(WIN[0] * FS), int(WIN[1] * FS))
    nom = nominal_glottis(d["L"]).peak_area_cm2
    best = None
    for lv in LEVELS:
        a = d9.invert(ug * lv, resp, g, NOMINAL_P, sl)
        if np.all(np.isfinite(a)) and (best is None or abs(a.max() - nom) < abs(best[1].max() - nom)):
            best = (lv, a)
    if best is None:
        np.savez(out, valid=False, why="no member", **info)
        return
    lv, a = best
    cy = cycle(a, d["f0"])
    rot = int(np.argmin(cy))
    m = d9.measures(cy, rot)
    cyr = np.roll(cy, -rot)
    peak = float(cyr.max())
    lab = resample(cyr / peak)
    rec = dict(valid=True, audio=y.astype(np.float32), label=lab.astype(np.float32), peak=peak, level=lv, nominal=nom,
               member_peak=float(a.max()), oq=m["oq"], close=m["close"], sq=m["sq"], gap=m["gap"], **info)
    if which == "eval":
        _, gN = _geom(d9, d)
        mf = misfit(y, rerender(area_from(lab, d["f0"], n, peak), resp, gN, n), d["f0"])
        rec.update({f"floor_{k}": v for k, v in mf.items()})
    np.savez(out, **rec)


def render():
    jobs = []
    for which, (_, n) in SETS.items():
        (CACHE / which).mkdir(parents=True, exist_ok=True)
        jobs += [(which, i) for i in range(n) if not (CACHE / which / f"{i:05d}.npz").exists()]
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, _ in enumerate(ex.map(_clip, jobs, chunksize=4)):
            if (k + 1) % 500 == 0:
                print(f"render: {k + 1} / {len(jobs)}", flush=True)
    for which, (_, n) in SETS.items():
        v = [bool(np.load(CACHE / which / f"{i:05d}.npz")["valid"]) for i in range(n)]
        print(f"render {which}: {n} clips, {n - sum(v)} without a valid member", flush=True)


def _meta(which) -> dict:
    p = CACHE / f"meta_{which}.npz"
    if p.exists():
        return dict(np.load(p))
    n = SETS[which][1]
    keys = ("valid", "f0", "L", "family", "peak", "oq", "close", "sq", "gap", "level", "nominal", "member_peak")
    rows = [np.load(CACHE / which / f"{i:05d}.npz") for i in range(n)]
    out = {k: np.array([float(r[k]) if k in r else np.nan for r in rows]) for k in keys}
    out["valid"] = out["valid"].astype(bool)
    out["label"] = np.stack([r["label"] if bool(r["valid"]) else np.full(NPT, np.nan, np.float32) for r in rows])
    if which == "eval":
        for k in ("all",) + tuple(f"b{i}" for i in range(len(BANDS))):
            out[f"floor_{k}"] = np.array([float(r[f"floor_{k}"]) if bool(r["valid"]) else np.nan for r in rows])
    np.savez(p, **out)
    return out


# ---------------------------------------------------------------- features

def _featfile(which, tk):
    return CACHE / f"feat_{which}_{tk}.npz"


def features():
    import torch
    d203 = _d203()
    d45 = _mod("d045_discriminator")
    from vocal_analysis.device import DeviceConfig, setup_device
    from vocal_analysis.synth.channel import ChannelConfig, augment
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    nf_ = int(FADE * FS)
    fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(nf_) / nf_)
    lo, hi = int(WIN[0] * 100), int(WIN[1] * 100)  # frames (10 ms hop) inside the inversion window

    def audio(which, j):
        x = np.load(CACHE / which / f"{j:05d}.npz")["audio"].astype(np.float64)
        x[:nf_] *= fade
        x[-nf_:] *= fade[::-1]
        return augment(x, np.random.default_rng([SETS[which][0], j]), channel, np.ones(len(x), bool),
                       codec_stream=False)[0]

    for tk in TRUNKS:
        todo = [w for w in SETS if not _featfile(w, tk).exists()]
        if not todo:
            continue
        m = d203.V31(CKPT[tk], dev)
        for w in todo:
            meta = _meta(w)
            n = SETS[w][1]
            H, off, nf = [], [0], np.zeros(n, int)
            for j in range(n):
                if meta["valid"][j]:
                    r = m.file(audio(w, j).astype(np.float32))
                    ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
                    ok[:lo] = False
                    ok[hi:] = False
                    nf[j] = ok.sum()
                    if ok.any():
                        H.append(r["h"][ok].astype(np.float16))
                off.append(off[-1] + nf[j])
            np.savez(_featfile(w, tk), h=np.concatenate(H), off=np.array(off), n=nf)
            print(f"features {tk} {w}: {n} clips, {int(((nf == 0) & meta['valid']).sum())} valid without frames, "
                  f"{off[-1]} frames", flush=True)
        del m
        torch.cuda.empty_cache()


def _mod(name):
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _d203():
    return _mod("d203_tract_probe")


# ---------------------------------------------------------------- heads

def _targets(meta):
    return np.concatenate([meta["label"].astype(float), meta["oq"][:, None], meta["close"][:, None]], 1)


def _frames(which, tk, clips, Y):
    z = np.load(_featfile(which, tk))
    off = z["off"]
    sel = np.concatenate([np.arange(off[j], off[j + 1]) for j in clips])
    cid = np.concatenate([np.full(off[j + 1] - off[j], j) for j in clips])
    return z["h"][sel], Y[cid], cid


def heads():
    import torch
    from vocal_analysis.device import DeviceConfig, setup_device
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    mt, me = _meta("train"), _meta("eval")
    Yt = _targets(mt)
    mu, V = _pcs(mt)
    for tk in TRUNKS:
        outp = CACHE / f"head_{tk}.npz"
        if outp.exists():
            continue
        nfr = np.load(_featfile("train", tk))["n"]
        keep = np.flatnonzero(mt["valid"] & (nfr > 0) & np.all(np.isfinite(Yt), 1))
        rng = np.random.default_rng(HEAD_SEED)
        hold = np.zeros(len(mt["valid"]), bool)
        hold[rng.choice(keep, len(keep) // 10, replace=False)] = True
        tr_c, va_c = keep[~hold[keep]], keep[hold[keep]]
        Xtr, Ytr, _ = _frames("train", tk, tr_c, Yt)
        Xva, Yva, _ = _frames("train", tk, va_c, Yt)
        mx, sx = Xtr.astype(np.float32).mean(0), Xtr.astype(np.float32).std(0) + 1e-6
        my, sy = Ytr.mean(0), Ytr.std(0) + STD_EPS

        def T(x, m, s):
            return torch.from_numpy(((x.astype(np.float32) - m) / s).astype(np.float32)).to(dev)
        xt, yt, xv, yv = T(Xtr, mx, sx), T(Ytr, my, sy), T(Xva, mx, sx), T(Yva, my, sy)
        torch.manual_seed(HEAD_SEED)
        net = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                                  torch.nn.Linear(256, Yt.shape[1])).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        best, best_state, wait, log = np.inf, None, 0, []
        g = torch.Generator(device="cpu").manual_seed(HEAD_SEED)
        for ep in range(100):
            net.train()
            perm = torch.randperm(len(xt), generator=g).to(dev)
            for i in range(0, len(xt), 4096):
                b = perm[i:i + 4096]
                loss = torch.nn.functional.mse_loss(net(xt[b]), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.inference_mode():
                vl = float(sum(torch.nn.functional.mse_loss(net(xv[i:i + 65536]), yv[i:i + 65536], reduction="sum")
                               for i in range(0, len(xv), 65536)) / yv.numel())
            log.append(vl)
            if vl < best - 1e-5:
                best, wait = vl, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= 5:
                    break
        net.load_state_dict(best_state)
        net.eval()
        z = np.load(_featfile("eval", tk))
        off = z["off"]
        with torch.inference_mode():
            x = torch.from_numpy(((z["h"].astype(np.float32) - mx) / sx).astype(np.float32)).to(dev)
            P = torch.cat([net(x[i:i + 65536]) for i in range(0, len(x), 65536)]).cpu().numpy() * sy + my
        est = np.full((len(off) - 1, Yt.shape[1]), np.nan)
        for j in range(len(off) - 1):
            if off[j + 1] > off[j]:
                est[j] = P[off[j]:off[j + 1]].mean(0)
        np.savez(outp, est=est, est_pc=_project(est[:, :NPT], mu, V), n_pc=len(V), val_loss=np.array(log), epochs=len(log), n_train=len(Xtr), n_clips=len(tr_c))
        print(f"head {tk}: {len(log)} epochs, best val loss {best:.4f}, {len(Xtr)} frames from {len(tr_c)} clips",
              flush=True)
        del xt, yt, xv, yv, net
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- score

def _null_pulse():
    mt = _meta("train")
    return np.nanmean(mt["label"][mt["valid"]].astype(float), 0)


def _pcs(mt):
    """The training labels' mean and N_PC leading components."""
    X = mt["label"][mt["valid"]].astype(float)
    mu = X.mean(0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    k = min(N_PC, len(Vt))
    return mu, Vt[:k]


def _project(E, mu, V):
    return (E - mu) @ V.T @ V + mu


def _score_one(args):
    i, pulses = args
    out = CACHE / "score" / f"{i:05d}.json"
    if out.exists():
        return
    d9 = _d9(SETS["eval"][0])
    d = d9._draw(i)
    z = np.load(CACHE / "eval" / f"{i:05d}.npz")
    y, peak = z["audio"].astype(np.float64), float(z["peak"])
    resp, gN = _geom(d9, d)
    n = len(y)
    res = {}
    for k, c in pulses.items():
        if c is None or not np.all(np.isfinite(c)) or np.max(c) <= 0:
            res[k] = None
            continue
        res[k] = misfit(y, rerender(area_from(c, d["f0"], n, peak), resp, gN, n), d["f0"])
    out.write_text(json.dumps(res))


def score():
    me = _meta("eval")
    null = _null_pulse()
    np.save(CACHE / "null_pulse.npy", null)
    est = {tk: np.load(CACHE / f"head_{tk}.npz")["est"] for tk in TRUNKS}
    est_pc = {tk: np.load(CACHE / f"head_{tk}.npz")["est_pc"] for tk in TRUNKS}
    mu, V = _pcs(_meta("train"))
    lab_pc = _project(np.nan_to_num(me["label"].astype(float)), mu, V)
    (CACHE / "score").mkdir(exist_ok=True)
    jobs = []
    for i in np.flatnonzero(me["valid"]):
        p = {"null": null, "floor_pc": lab_pc[i]}
        for tk in TRUNKS:
            for k, e in ((tk, est_pc[tk][i]), (f"{tk}_raw", est[tk][i, :NPT])):
                p[k] = e if np.all(np.isfinite(e)) else None
        jobs.append((int(i), p))
    jobs = [j for j in jobs if not (CACHE / "score" / f"{j[0]:05d}.json").exists()]
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, _ in enumerate(ex.map(_score_one, jobs, chunksize=4)):
            if (k + 1) % 250 == 0:
                print(f"score: {k + 1} / {len(jobs)}", flush=True)
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def _r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return float(1 - np.sum((y[m] - p[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))


def _spearman(a, b):
    from scipy.stats import spearmanr
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m])[0]) if m.sum() > 2 else np.nan


def _med(x):
    x = np.where(np.isnan(x), np.inf, x)  # a failed re-render or no estimate counts as the worst
    return float(np.median(x)) if len(x) else np.nan


def _boot_med(x, rng):
    x = np.where(np.isnan(x), np.inf, x)
    b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def report():
    REP.mkdir(parents=True, exist_ok=True)
    mt, me = _meta("train"), _meta("eval")
    ids = np.flatnonzero(me["valid"])
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}
    bandk = ("all",) + tuple(f"b{i}" for i in range(len(BANDS)))

    def col(k, b="all"):
        return np.array([S[i][k][b] if S[i].get(k) is not None else np.nan for i in ids])
    floor = {b: me[f"floor_{b}"][ids] for b in bandk}
    nullm = {b: col("null", b) for b in bandk}
    fam, f0, L = me["family"][ids].astype(int), me["f0"][ids], me["L"][ids]
    rng = np.random.default_rng([HEAD_SEED, 1])
    fam_names = ("Rosenberg", "LF-derived", "CHIMERA")
    J = {"n_train": int(len(mt["valid"])), "n_eval": int(len(me["valid"])),
         "dropped_train": int((~mt["valid"]).sum()), "dropped_eval": int((~me["valid"]).sum()),
         "floor_median": _med(floor["all"]), "null_median": _med(nullm["all"]), "trunks": {}}
    fpc = col("floor_pc")
    J["floor_pc_median"] = _med(fpc)
    bar = (J["floor_median"] + J["null_median"]) / 2
    J["bar"] = bar
    L_ = [f"D-223 (A2): the area-pulse probe. Training clips {J['n_train']} (seed {SETS['train'][0]}), {J['dropped_train']} "
          f"without a valid member; evaluation clips {J['n_eval']} (seed {SETS['eval'][0]}), {J['dropped_eval']} without.",
          "Misfit: RMS over harmonics below 5 kHz of the dB difference from the clip's audio, gain matched, 0.3-0.85 s; "
          "medians over the evaluation clips, a failed re-render or missing estimate counted as the worst.", "",
          f"Floor (the 128-point label re-rendered): median {J['floor_median']:.2f} dB "
          f"(95 % {_boot_med(floor['all'], rng)}); 90th {np.percentile(floor['all'], 90):.2f}",
          f"Null (the training labels' mean pulse): median {J['null_median']:.2f} dB "
          f"(95 % {_boot_med(nullm['all'], rng)}); 90th {np.nanpercentile(nullm['all'], 90):.2f}",
          f"Bar (halfway): {bar:.2f} dB",
          f"Reported: the label projected onto the same components re-renders at median {J['floor_pc_median']:.2f} dB, "
          f"90th {np.nanpercentile(fpc, 90):.2f}", ""]
    pass_all = True
    for tk in TRUNKS:
        h = np.load(CACHE / f"head_{tk}.npz")
        est = h["est"][ids]
        epc = h["est_pc"][ids]
        mis = {b: col(tk, b) for b in bandk}
        raw = col(f"{tk}_raw")
        lab = me["label"][ids].astype(float)
        lerr = np.sqrt(np.mean((np.maximum(epc, 0) / np.maximum(np.nanmax(epc, 1, keepdims=True), 1e-12) - lab) ** 2, 1))
        r_oq, r_cl = _r2(me["oq"][ids], est[:, NPT]), _r2(me["close"][ids], est[:, NPT + 1])
        md = _med(mis["all"])
        reads = bool(md <= bar and r_oq >= 0.6)
        if tk in DECIDE:
            pass_all &= reads
        T = {"epochs": int(h["epochs"]), "n_train_frames": int(h["n_train"]), "missing": int(np.isnan(est[:, 0]).sum()),
             "failed_rerender": int(np.sum(~np.isfinite(mis["all"]) & np.isfinite(est[:, 0]))),
             "median": md, "ci": _boot_med(mis["all"], rng), "p90": float(np.nanpercentile(mis["all"], 90)),
             "r2_oq": r_oq, "r2_close": r_cl,
             "raw_median": _med(raw), "raw_p90": float(np.nanpercentile(raw, 90)), "n_pc": int(h["n_pc"]),
             "reads": reads,
             "frac_of_gap": float((J["null_median"] - md) / (J["null_median"] - J["floor_median"]))}
        # reported: how well the label error tracks the re-render misfit
        fin = np.isfinite(mis["all"]) & np.isfinite(lerr)
        small = lerr <= np.median(lerr[fin])
        large = mis["all"] > bar
        T["track"] = {"spearman_all": _spearman(lerr, mis["all"]),
                      **{f"spearman_b{i}": _spearman(lerr, mis[f"b{i}"]) for i in range(len(BANDS))},
                      "share_small_err_large_misfit": float(np.mean(small[fin] & large[fin])),
                      "share_of_large_misfit_with_small_err": float(np.sum(small[fin] & large[fin]) / max(np.sum(large[fin]), 1)),
                      "by_f0": [], "label_err_median": float(np.median(lerr[fin]))}
        for a, b in zip(F0_EDGES[:-1], F0_EDGES[1:]):
            m = fin & (f0 >= a) & (f0 < b + 1e-9)
            T["track"]["by_f0"].append({"f0": [a, b], "n": int(m.sum()), "spearman": _spearman(lerr[m], mis["all"][m]),
                                        "share_small_err_large_misfit": float(np.mean(small[m] & large[m])) if m.any() else None})
        T["bands"] = {f"b{i}": {"est": _med(mis[f"b{i}"]), "floor": _med(floor[f"b{i}"]), "null": _med(nullm[f"b{i}"])}
                      for i in range(len(BANDS))}
        T["by_family"] = [{"family": fam_names[k], "n": int((fam == k).sum()), "est": _med(mis["all"][fam == k]),
                           "floor": _med(floor["all"][fam == k]), "null": _med(nullm["all"][fam == k]),
                           "r2_oq": _r2(me["oq"][ids][fam == k], est[fam == k, NPT])} for k in range(3)]
        T["by_f0"] = [{"f0": [a, b], "n": int(m.sum()), "est": _med(mis["all"][m]), "floor": _med(floor["all"][m]),
                       "null": _med(nullm["all"][m])}
                      for a, b in zip(F0_EDGES[:-1], F0_EDGES[1:]) for m in [(f0 >= a) & (f0 < b + 1e-9)]]
        T["by_L"] = [{"L": [a, b], "n": int(m.sum()), "est": _med(mis["all"][m]), "floor": _med(floor["all"][m]),
                      "null": _med(nullm["all"][m])}
                     for a, b in zip(L_EDGES[:-1], L_EDGES[1:]) for m in [(L >= a) & (L < b + 1e-9)]]
        J["trunks"][tk] = T
        tag = "decides" if tk in DECIDE else "reported"
        L_ += [f"{tk} ({TRUNKS[tk]}, {tag}): {T['epochs']} epochs, {T['n_train_frames']} training frames; "
               f"{T['missing']} evaluation clips without frames, {T['failed_rerender']} failed re-renders",
               f"  misfit median {md:.2f} dB (95 % {T['ci']}), 90th {T['p90']:.2f}; {T['frac_of_gap']:.2f} of the way "
               f"from the null to the floor (estimate projected onto the labels' {T['n_pc']} leading components; "
               f"unprojected, reported: median {T['raw_median']:.2f}, 90th {T['raw_p90']:.2f})",
               f"  R^2 open quotient {r_oq:.3f}, closing slope {r_cl:.3f}; {'READS' if reads else 'does not read'} the pulse "
               f"(misfit <= {bar:.2f} and open quotient R^2 >= 0.6)",
               "  by band (median dB, estimate / floor / null): " + "; ".join(
                   f"{int(BANDS[i][0])}-{int(BANDS[i][1])} Hz {v['est']:.2f} / {v['floor']:.2f} / {v['null']:.2f}"
                   for i, v in enumerate(T["bands"].values())),
               "  by family: " + "; ".join(f"{r['family']} (n {r['n']}) {r['est']:.2f} / {r['floor']:.2f} / {r['null']:.2f}, "
                                           f"OQ R^2 {r['r2_oq']:.2f}" for r in T["by_family"]),
               "  by f0: " + "; ".join(f"{r['f0'][0]:.0f}-{r['f0'][1]:.0f} Hz (n {r['n']}) {r['est']:.2f} / {r['floor']:.2f} / "
                                       f"{r['null']:.2f}" for r in T["by_f0"]),
               "  by length: " + "; ".join(f"{r['L'][0]:.1f}-{r['L'][1]:.1f} cm (n {r['n']}) {r['est']:.2f} / "
                                           f"{r['floor']:.2f} / {r['null']:.2f}" for r in T["by_L"]),
               f"  label error (RMS over the 128 normalised points) against misfit: Spearman {T['track']['spearman_all']:.2f} "
               f"(bands: " + ", ".join(f"{T['track'][f'spearman_b{i}']:.2f}" for i in range(len(BANDS))) + "); "
               f"clips with a label error at most the median ({T['track']['label_err_median']:.3f}) but a misfit over the "
               f"bar: {100 * T['track']['share_small_err_large_misfit']:.1f} % of clips, "
               f"{100 * T['track']['share_of_large_misfit_with_small_err']:.1f} % of those over the bar",
               "  by f0: " + "; ".join(f"{r['f0'][0]:.0f}-{r['f0'][1]:.0f} Hz Spearman {r['spearman']:.2f}, "
                                       f"small error / large misfit {100 * (r['share_small_err_large_misfit'] or 0):.1f} %"
                                       for r in T["track"]["by_f0"]), ""]
    J["reads"] = pass_all
    L_ += [f"RULE (B+I seeds 1 and 2): {'READS the pulse -> A3 trains a pulse head' if pass_all else 'does NOT read the pulse -> A3 trains it with the trunk unfrozen, as a branch'}"]
    (REP / "d223.txt").write_text("\n".join(L_) + "\n", encoding="utf-8")
    (REP / "d223.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    {"render": render, "features": features, "heads": heads, "score": score, "report": report}[sys.argv[1]]()
