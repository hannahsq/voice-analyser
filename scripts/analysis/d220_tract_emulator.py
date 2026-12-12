r"""D-220: closed formants derived from a tract head on B+I's frozen trunk. See decisions.md D-220.

    python d220_tract_emulator.py labels      (CPU: the full tract parameters of D-218's training clips and D-203's
                                               evaluation clips, recovered without rendering, checked against their labels)
    python d220_tract_emulator.py emudata     (CPU: E1's draws and their closed poles)
    python d220_tract_emulator.py emutrain    (GPU, short bursts: E1, and its bar)
    python d220_tract_emulator.py heads       (GPU: arm L, arm L+F at four lambdas, the shuffle null, per trunk)
    python d220_tract_emulator.py report      (CPU: lambda, separability, pole errors, the rule)
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("D220_CACHE", ROOT / "cache/d220"))  # smoke tests set another
REP = Path(os.environ.get("D220_REP", ROOT / "reports/analysis/d220"))
SEED = 5220
N_EMU = int(os.environ.get("D220_NEMU", 1_000_000))  # registered: 1,000,000 and 50,000
N_TEST = int(os.environ.get("D220_NTEST", 50_000))
WORKERS = int(os.environ.get("D220_WORKERS", 12))
SETS = {  # which: (clip directory, render seed, speaker draws)
    "train": (ROOT / "cache/d218/train", 5218, int(os.environ.get("D220_NSPK_TRAIN", 5000))),
    "eval": (ROOT / "cache/d203", 5203, int(os.environ.get("D220_NSPK_EVAL", 2500))),
}
TRUNKS = {"bi1": "d211_bi_s1_b20k", "bi2": "d211_bi_s2_b20k", "v31": "d040_5b_s2_b20k"}
DECIDE_SEEDS = ("bi1", "bi2")
READINGS = {"bi1": ROOT / "cache/d211/feat_d211_bi_s1_b20k_{a}.npz", "bi2": ROOT / "cache/d211/feat_d211_bi_s2_b20k_{a}.npz",
            "v31": ROOT / "cache/d203/feat_s2_{a}.npz"}
LAMBDAS = (0.1, 0.3, 1.0, 3.0)
BAR_MED, BAR_P99 = 3.0, 30.0
BAR_R2, BAR_AUC, BAR_CEIL, BAR_GAIN, BAR_KEEP = 0.20, 0.75, 0.10, 0.20, 0.02
N_BOOT = 2000
USE_E1 = os.environ.get("D220_USE_E1") == "1"  # D-221: the formant arm runs whatever E1's bar said
HEAD_SEED = 218  # D-218's
NULL_SEED = 220
N_SEC = 44
COS_I = (np.arange(N_SEC) + 0.5) / N_SEC
COS_B = np.stack([np.cos(np.pi * k * COS_I) for k in range(1, 5)], 1)  # (44, 4)
ABSENT = {"lc": 28.0, "rc": 8.0, "lsc": 0.0, "acr": 1.0}
# E1's inputs, in order
EMU_IN = ("q1", "q2", "Ln", "lratio", "c1", "c2", "c3", "c4", "las", "lper", "pg", "pm", "con", "lc", "rc", "lsc", "acr")
D218_T = ("q1", "q2", "L", "phar", "oral", "pg", "pm", "epi")
NEW_T = ("Ln", "lratio", "c1", "c2", "c3", "c4", "las", "lper")
CON_T = ("lc", "rc", "lsc", "acr")
OUT_T = D218_T + NEW_T + ("con",) + CON_T  # 21 head outputs; con is a logit
SEP = {"warp": ("c1", "c2", "c3", "c4"), "area scale": ("las",), "perimeter": ("lper",)}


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


def _fmax():
    from voice_analyser_synth.synth import tract
    return float(tract.F_MAX_HZ)


def _shape(p: dict):
    """build_shape from a parameter dict in E1's terms."""
    from voice_analyser_synth.synth import tube
    con = None
    if p["con"] > 0.5:
        con = {"lc": float(p["lc"]), "rc": float(p["rc"]), "sc": float(np.exp(p["lsc"])),
               "ac": float(p["acr"] * np.exp(p["las"]))}
    return tube.build_shape(float(p["q1"]), float(p["q2"]), float(p["Ln"]), pharynx_ratio=float(np.exp(p["lratio"])),
                            area_scale=float(np.exp(p["las"])), omega_warp=np.exp(COS_B @ np.array([p[f"c{k}"] for k in range(1, 5)], float)),
                            constrict=con, pg=float(p["pg"]), pm=float(p["pm"]), perimeter_factor=float(np.exp(p["lper"])))


def _poles4(shape, fmax):
    from voice_analyser_synth.synth import tube
    f, _ = tube.poles(shape, fmax)
    out = np.full(4, np.nan)
    out[:min(4, len(f))] = f[:4]
    return out


# ---------------------------------------------------------------- labels

class _Stop(Exception):
    pass


def _lab_one(args):
    which, k = args
    from voice_analyser_synth.synth import sampler, tube
    d203 = _mod("d203_tract_probe")
    _, seed, _ = SETS[which]
    cfg = d203._cfgs()["C"]
    orig = tube.sample_target
    got = {}

    def grab(rng, spk, n_poles, f_max_hz, p_constrict=0.15, **kw):
        got.update(spk=spk, n_poles=n_poles, f_max_hz=f_max_hz, p_constrict=p_constrict, q_draw=kw.get("q_draw"),
                   min_area=kw.get("min_area_cm2", 0.1))  # D-249: the prior's minimum area (0.1 before)
        raise _Stop

    tube.sample_target = grab
    try:
        sampler.generate(k, cfg, seed, labels=False)
    except _Stop:
        pass
    finally:
        tube.sample_target = orig
    spk = got["spk"]
    lw = np.log(spk.omega_warp)
    c, *_ = np.linalg.lstsq(COS_B, lw, rcond=None)
    wres = float(np.max(np.abs(COS_B @ c - lw)))
    rows = []
    for t in (0, 1):
        _, _, info = orig(np.random.default_rng([seed, k, 203, t]), spk, got["n_poles"], got["f_max_hz"],
                          got["p_constrict"], q_draw=got["q_draw"], min_area_cm2=got["min_area"])
        shape = sampler._target_shape(spk, info)
        con = info.get("constrict")
        rows.append({
            "q1": info["q1"], "q2": info["q2"], "Ln": spk.length_cm, "lratio": float(np.log(spk.pharynx_ratio)),
            "c1": c[0], "c2": c[1], "c3": c[2], "c4": c[3], "las": float(np.log(spk.area_scale)),
            "lper": float(np.log(spk.perimeter_factor)), "pg": info["pg_cm"], "pm": info["pm_cm"],
            "con": float(con is not None),
            "lc": con["lc"] if con else ABSENT["lc"], "rc": con["rc"] if con else ABSENT["rc"],
            "lsc": float(np.log(con["sc"])) if con else ABSENT["lsc"],
            "acr": con["ac"] / spk.area_scale if con else ABSENT["acr"],
            "chk_L": float(shape.lengths.sum()), "chk_phar": float(shape.lengths[:22].sum()),
            "chk_epi": float(shape.areas[:6].mean()), "warp_resid": wres,
        })
    return k, rows


def labels():
    CACHE.mkdir(parents=True, exist_ok=True)
    for which, (cdir, _, nspk) in SETS.items():
        out = CACHE / f"labels_{which}.npz"
        if out.exists():
            continue
        with ProcessPoolExecutor(WORKERS) as ex:
            res = dict(ex.map(_lab_one, [(which, k) for k in range(nspk)], chunksize=8))
        rows = [res[k][t] for k in range(nspk) for t in (0, 1)]
        d = {key: np.array([r[key] for r in rows], float) for key in rows[0]}
        old = [dict(np.load(cdir / "labels" / f"{j:05d}.npz")) for j in range(2 * nspk)]
        worst = {}
        for mine, theirs in (("q1", "q1"), ("q2", "q2"), ("chk_L", "L"), ("chk_phar", "phar"), ("pg", "pg"), ("pm", "pm"),
                             ("chk_epi", "epi"), ("Ln", "length_cm")):
            ref = np.array([float(o[theirs]) for o in old])
            worst[theirs] = float(np.nanmax(np.abs(d[mine] - ref)))
        con_ok = bool(np.all(d["con"] == np.array([float(bool(o["constrict"])) for o in old])))
        print(f"labels {which}: {len(rows)} clips; worst |difference| from the stored labels: "
              + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()) + f"; constriction flags match: {con_ok}; "
              f"warp fit residual max {d['warp_resid'].max():.1e}", flush=True)
        if max(worst.values()) > 1e-9 or not con_ok or d["warp_resid"].max() > 1e-9:
            raise SystemExit(f"FAILED: recovered {which} labels don't match the stored ones (registered check)")
        np.savez(out, **d)


# ---------------------------------------------------------------- E1's draws

def _draw(rng):
    from voice_analyser_synth.synth import tube
    q1lo, q1hi = tube.Q1_RANGE
    q2lo, q2hi = tube.Q2_RANGE
    w1, w2 = 0.1 * (q1hi - q1lo), 0.1 * (q2hi - q2lo)
    L = rng.uniform(9.5, 20.5)
    rel = L / tube.STORY_LENGTH_CM
    c = rng.normal(0.0, 0.066, 4)
    warp = np.exp(COS_B @ c)
    for _ in range(1000):
        q1, q2 = rng.uniform(q1lo - w1, q1hi + w1), rng.uniform(q2lo - w2, q2hi + w2)
        if tube.vowel_areas(q1, q2, tube.OMEGA * warp).min() >= 0.1:
            break
    lratio = rng.uniform(-0.06, 0.66) * np.log(rel) + rng.normal(0.0, 0.06)
    las = 2 * np.log(rel) + rng.uniform(np.log(0.75) - 0.06, np.log(1.33) + 0.06)
    lper = rng.uniform(-0.06, np.log(1.8) + 0.06)
    pg = rng.uniform(-0.55, 0.55) * rel if rng.random() < 0.5 else 0.0
    pm = rng.uniform(-0.4, 1.1) * rel if rng.random() < 0.5 else 0.0
    p = {"q1": q1, "q2": q2, "Ln": L, "lratio": lratio, "c1": c[0], "c2": c[1], "c3": c[2], "c4": c[3], "las": las,
         "lper": lper, "pg": pg, "pm": pm, "con": 0.0, **ABSENT}
    if rng.random() < 0.5:
        p.update(con=1.0, lc=rng.uniform(13, 43), rc=rng.uniform(3.5, 12.5),
                 lsc=rng.uniform(np.log(1 / 3) - 0.1, np.log(3) + 0.1), acr=rng.uniform(0.12, 0.85))
    return p


def _emu_chunk(args):
    part, ci, n = args
    rng = np.random.default_rng([SEED, part, ci])
    fmax = _fmax()
    X, Y, fail = [], [], 0
    for _ in range(n):
        p = _draw(rng)
        try:
            f = _poles4(_shape(p), fmax)
        except (RuntimeError, ValueError, FloatingPointError):
            fail += 1
            continue
        X.append([p[k] for k in EMU_IN])
        Y.append(f)
    return np.array(X, np.float64).reshape(-1, len(EMU_IN)), np.array(Y).reshape(-1, 4), fail


def emudata():
    CACHE.mkdir(parents=True, exist_ok=True)
    for part, (name, n) in enumerate((("train", N_EMU), ("test", N_TEST))):
        out = CACHE / f"emu_{name}.npz"
        if out.exists():
            continue
        size = 500
        jobs = [(part, ci, min(size, n - ci * size)) for ci in range((n + size - 1) // size)]
        with ProcessPoolExecutor(WORKERS) as ex:
            res = list(ex.map(_emu_chunk, jobs))
        X = np.concatenate([r[0] for r in res])
        Y = np.concatenate([r[1] for r in res])
        fail = sum(r[2] for r in res)
        np.savez(out, X=X, F=Y, failed=fail)
        print(f"emu {name}: {len(X)} draws, {fail} failed, valid poles per draw {np.isfinite(Y).sum(1).mean():.2f}", flush=True)


# ---------------------------------------------------------------- E1

def _dev():
    from vocal_analysis.device import DeviceConfig, setup_device
    return setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))


def _emu_net(torch):
    layers, d = [], len(EMU_IN)
    for _ in range(5):
        layers += [torch.nn.Linear(d, 512), torch.nn.SiLU()]
        d = 512
    layers.append(torch.nn.Linear(d, 8))
    return torch.nn.Sequential(*layers)


class Emu:
    """E1 frozen: x (n, 17) in E1's terms -> log2(F / 1 kHz) (n, 4) and validity logits (n, 4)."""

    def __init__(self, dev):
        import torch
        z = torch.load(CACHE / "emu.pt", map_location="cpu", weights_only=False)
        self.net = _emu_net(torch).to(dev)
        self.net.load_state_dict(z["state"])
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.mx = torch.tensor(z["mx"], dtype=torch.float32, device=dev)
        self.sx = torch.tensor(z["sx"], dtype=torch.float32, device=dev)
        self.my = torch.tensor(z["my"], dtype=torch.float32, device=dev)
        self.sy = torch.tensor(z["sy"], dtype=torch.float32, device=dev)

    def __call__(self, x):
        o = self.net((x - self.mx) / self.sx)
        return o[:, :4] * self.sy + self.my, o[:, 4:]


def _emu_load(name):
    """E1's draws without failed pole searches: a non-positive pole is a failure, as an exception is (D-220)."""
    z = np.load(CACHE / f"emu_{name}.npz")
    X, F = z["X"], z["F"]
    bad = np.any(np.isfinite(F) & (F <= 0), 1)
    return X[~bad], F[~bad], int(z["failed"]) + int(bad.sum()), int(bad.sum())


def _cents_err(F, Y):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1200 * np.abs(np.log2(F / Y))


def emutrain():
    import torch
    out = CACHE / "emu.pt"
    if not out.exists():
        dev = _dev()
        X, F, _, nbad = _emu_load("train")
        X = X.astype(np.float32)
        print(f"emu: {nbad} training draws with a non-positive pole dropped", flush=True)
        V = np.isfinite(F)
        Y = np.where(V, np.log2(np.where(V, F, 1000.0) / 1000.0), 0.0).astype(np.float32)
        mx, sx = X.mean(0), X.std(0) + 1e-6
        my = np.array([Y[V[:, i], i].mean() for i in range(4)], np.float32)
        sy = np.array([Y[V[:, i], i].std() for i in range(4)], np.float32)
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(X))
        nv = len(X) // 20
        va, tr = perm[:nv], perm[nv:]
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
        xt, yt, vt = T((X[tr] - mx) / sx), T((Y[tr] - my) / sy), T(V[tr].astype(np.float32))
        xv, yv, vv = T((X[va] - mx) / sx), T((Y[va] - my) / sy), T(V[va].astype(np.float32))
        torch.manual_seed(SEED)
        net = _emu_net(torch).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=2)

        def loss_fn(o, y, v):
            mse = ((o[:, :4] - y) ** 2 * v).sum() / v.sum().clamp(min=1)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(o[:, 4:], v)
            return mse + bce

        best, best_state, wait = np.inf, None, 0
        g = torch.Generator(device="cpu").manual_seed(SEED)
        for ep in range(200):
            net.train()
            p = torch.randperm(len(xt), generator=g).to(dev)
            for i in range(0, len(xt), 4096):
                b = p[i:i + 4096]
                loss = loss_fn(net(xt[b]), yt[b], vt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.inference_mode():
                vl = float(sum(loss_fn(net(xv[i:i + 65536]), yv[i:i + 65536], vv[i:i + 65536]) * len(xv[i:i + 65536])
                               for i in range(0, len(xv), 65536)) / len(xv))
            sched.step(vl)
            print(f"emu epoch {ep}: val loss {vl:.6f}", flush=True)
            if vl < best - 1e-7:
                best, wait = vl, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= 5:
                    break
        torch.save({"state": best_state, "mx": mx, "sx": sx, "my": my, "sy": sy, "epochs": ep + 1, "best": best}, out)
        del xt, yt, vt, xv, yv, vv, net
        torch.cuda.empty_cache()
    _emu_bar()


def _emu_predict(X, dev):
    import torch
    emu = Emu(dev)
    outs = []
    with torch.inference_mode():
        for i in range(0, len(X), 65536):
            lf, vl = emu(torch.from_numpy(X[i:i + 65536].astype(np.float32)).to(dev))
            outs.append(np.where(vl.cpu().numpy() > 0, 1000.0 * 2 ** lf.cpu().numpy(), np.nan))
    return np.concatenate(outs)


def _emu_bar():
    out = CACHE / "emu_bar.json"
    if out.exists():
        return
    dev = _dev()
    res = {}
    Xt, Ft, _, nbt = _emu_load("test")
    res["test_nonpositive_dropped"] = nbt
    sets = {"held-out draws": (Xt, Ft)}
    le = np.load(CACHE / "labels_eval.npz")
    d203 = _mod("d218_tract_head")
    lab = d203._labels(SETS["eval"][0], len(le["q1"]))
    sets["D-203's true shapes"] = (np.stack([le[k] for k in EMU_IN], 1), lab["F"][:, :4])
    passed = True
    for name, (X, F) in sets.items():
        P = _emu_predict(X, dev)
        e = _cents_err(P, F)
        r = {}
        for i in range(4):
            both = np.isfinite(e[:, i])
            r[f"F{i + 1}"] = {"median": float(np.median(e[both, i])), "p99": float(np.percentile(e[both, i], 99)),
                              "n": int(both.sum()),
                              "validity_agree": float(np.mean(np.isfinite(P[:, i]) == np.isfinite(F[:, i])))}
            passed &= r[f"F{i + 1}"]["median"] <= BAR_MED and r[f"F{i + 1}"]["p99"] <= BAR_P99
        res[name] = r
        if name == "D-203's true shapes":
            np.save(CACHE / "emu_eval_err.npy", e)
    res["passes"] = bool(passed)
    json.dump(res, open(out, "w"), indent=1, default=_plain)
    print("E1 bar: " + json.dumps(res, default=_plain), flush=True)


# ---------------------------------------------------------------- heads

def _ext(lab218: dict, ext: dict) -> dict:
    """D-218's label dict with the recovered parameters added (same clip order)."""
    out = dict(lab218)
    for k in NEW_T + ("con",) + CON_T:
        out[k] = ext[k]
    return out


def _frames(d218, which, tk, clips, lab):
    """Frames of the given clips from arms C and U: h, OUT_T targets, closed F1-F4, clip id."""
    X, Y, F, C = [], [], [], []
    for a in ("C", "U"):
        z = np.load(d218._featfile(which, tk, a))
        off = z["off"]
        h = z["h"]
        sel = np.concatenate([np.arange(off[j], off[j + 1]) for j in clips])
        cid = np.concatenate([np.full(off[j + 1] - off[j], j) for j in clips])
        X.append(h[sel])
        Y.append(np.stack([lab[t].astype(float)[cid] for t in OUT_T], 1))
        F.append(lab["F"][cid, :4].astype(float))
        C.append(cid)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(F), np.concatenate(C)


def _fit(dev, Xtr, Ytr, Ftr, Xva, Yva, Fva, lam, emu):
    """One head: label loss (+ lam x the closed-pole loss through E1). Returns the net and standardisation."""
    import torch
    ci, ki = OUT_T.index("con"), [OUT_T.index(t) for t in CON_T]
    cont = [i for i in range(len(OUT_T)) if i != ci and i not in ki]
    mx, sx = Xtr.astype(np.float32).mean(0), Xtr.astype(np.float32).std(0) + 1e-6
    my, sy = Ytr.mean(0), Ytr.std(0) + 1e-9
    my[ci], sy[ci] = 0.0, 1.0
    con_tr = Ytr[:, ci] > 0.5
    my[ki], sy[ki] = Ytr[con_tr][:, ki].mean(0), Ytr[con_tr][:, ki].std(0) + 1e-9
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)  # noqa: E731
    xt, yt, xv, yv = T((Xtr - mx) / sx), T((Ytr - my) / sy), T((Xva - mx) / sx), T((Yva - my) / sy)
    yt[:, ci], yv[:, ci] = T(Ytr[:, ci]), T(Yva[:, ci])
    ft, fv = T(np.where(np.isfinite(Ftr), Ftr, 0.0)), T(np.where(np.isfinite(Fva), Fva, 0.0))
    my_t, sy_t = T(my), T(sy)
    emu_idx = {t: OUT_T.index(t) for t in EMU_IN if t in OUT_T}

    def losses(o, y, f):
        mse = (o[:, cont] - y[:, cont]) ** 2
        m = y[:, ci:ci + 1]
        cmse = ((o[:, ki] - y[:, ki]) ** 2 * m).sum(0) / m.sum().clamp(min=1)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(o[:, ci], y[:, ci])
        lab_l = (mse.mean(0).sum() + cmse.sum() + bce) / len(OUT_T)
        if emu is None:
            return lab_l, lab_l
        raw = o * sy_t + my_t
        p = torch.sigmoid(o[:, ci])
        cols = [raw[:, emu_idx[t]] if t in emu_idx else None for t in EMU_IN]
        ones, zeros = torch.ones_like(p), torch.zeros_like(p)

        def x_with(con):
            xs = []
            for t, col in zip(EMU_IN, cols):
                if t == "con":
                    xs.append(ones if con else zeros)
                elif t in CON_T and not con:
                    xs.append(torch.full_like(p, ABSENT[t]))
                else:
                    xs.append(col)
            return torch.stack(xs, 1)
        lf1, _ = emu(x_with(True))
        lf0, _ = emu(x_with(False))
        lf = p[:, None] * lf1 + (1 - p[:, None]) * lf0
        valid = f > 0
        tgt = torch.log2(torch.where(valid, f, torch.ones_like(f)) / 1000.0)
        fl = (12.0 * (lf - tgt).abs() * valid).sum(1) / valid.sum(1).clamp(min=1)  # cents / 100 = semitones
        fl = fl.mean()
        return lab_l + lam * fl, lab_l

    torch.manual_seed(HEAD_SEED)
    net = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, len(OUT_T))).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    best, best_state, wait, log = np.inf, None, 0, []
    g = torch.Generator(device="cpu").manual_seed(HEAD_SEED)
    for ep in range(100):
        net.train()
        perm = torch.randperm(len(xt), generator=g).to(dev)
        for i in range(0, len(xt), 4096):
            b = perm[i:i + 4096]
            loss, _ = losses(net(xt[b]), yt[b], ft[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            tot = 0.0
            for i in range(0, len(xv), 65536):
                lt, _ = losses(net(xv[i:i + 65536]), yv[i:i + 65536], fv[i:i + 65536])
                tot += float(lt) * len(xv[i:i + 65536])
            vl = tot / len(xv)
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
    del xt, yt, xv, yv, ft, fv
    return net, mx, sx, my, sy, log


def _clip_means(net, mx, sx, my, sy, X, C, ids, dev):
    """Per clip: the mean of its frames' outputs (the presence as the mean probability)."""
    import torch
    with torch.inference_mode():
        x = torch.from_numpy(((X - mx) / sx).astype(np.float32)).to(dev)
        o = torch.cat([net(x[i:i + 65536]) for i in range(0, len(x), 65536)]).cpu().numpy()
    ci = OUT_T.index("con")
    raw = o * sy + my
    raw[:, ci] = 1 / (1 + np.exp(-o[:, ci]))
    order = np.argsort(C, kind="stable")
    Cs, Rs = C[order], raw[order]
    starts = np.searchsorted(Cs, ids)
    ends = np.searchsorted(Cs, ids, side="right")
    return np.stack([Rs[s:e].mean(0) if e > s else np.full(len(OUT_T), np.nan) for s, e in zip(starts, ends)])


def heads():
    import torch
    d218 = _mod("d218_tract_head")
    dev = _dev()
    lab = _ext(d218._labels(d218.TRAIN, d218.N_TRAIN), dict(np.load(CACHE / "labels_train.npz")))
    lab_e = _ext(d218._labels(d218.D203, d218.N_EVAL), dict(np.load(CACHE / "labels_eval.npz")))
    tr_c, va_c = d218._split(lab)
    bar = json.load(open(CACHE / "emu_bar.json"))
    emu = Emu(dev) if (bar["passes"] or USE_E1) else None
    eval_ids = np.arange(len(lab_e["q1"]))
    for tk in TRUNKS:
        Xtr, Ytr, Ftr, _ = _frames(d218, "train", tk, tr_c, lab)
        Xva, Yva, Fva, Cva = _frames(d218, "train", tk, va_c, lab)
        arms = [("L", 0.0)] + ([(f"LF{lam:g}", lam) for lam in LAMBDAS] if emu is not None else []) + [("null", 0.0)]
        for name, lam in arms:
            outp = CACHE / f"head_{tk}_{name}.npz"
            if outp.exists():
                continue
            Y = Ytr
            if name == "null":  # labels permuted across training clips (a clip's frames keep one label)
                _, _, _, Ctr = _frames(d218, "train", tk, tr_c, lab)
                rng = np.random.default_rng(NULL_SEED)
                perm = dict(zip(tr_c.tolist(), rng.permutation(tr_c).tolist()))
                src = np.array([perm[c] for c in Ctr])
                Y = np.stack([lab[t].astype(float)[src] for t in OUT_T], 1)
            net, mx, sx, my, sy, log = _fit(dev, Xtr, Y, Ftr, Xva, Yva, Fva, lam, emu if lam > 0 else None)
            out = {"val_loss": np.array(log), "va_ids": va_c,
                   "va": _clip_means(net, mx, sx, my, sy, Xva, Cva, va_c, dev)}
            for a in ("C", "U"):
                z = np.load(d218._featfile("eval", tk, a))
                off = z["off"]
                C = np.repeat(np.arange(len(off) - 1), np.diff(off))
                out[f"eval_{a}"] = _clip_means(net, mx, sx, my, sy, z["h"], C, eval_ids, dev)
            np.savez(outp, **out)
            print(f"head {tk} {name}: {len(log)} epochs, best val loss {min(log):.4f}", flush=True)
            del net
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- report

def _pole_rows(rows):
    fmax = _fmax()
    out = []
    for p in rows:
        try:
            out.append(_poles4(_shape(p), fmax))
        except (RuntimeError, ValueError, FloatingPointError):
            out.append(np.full(4, np.nan))
    return np.array(out)


def _pole_rows_d219(rows):
    from voice_analyser_synth.synth import tube
    fmax = _fmax()
    out = []
    for q1, q2, L, ph in rows:
        try:
            if not (np.isfinite([q1, q2, L, ph]).all() and 0 < ph < L):
                raise ValueError
            out.append(_poles4(tube.build_shape(q1, q2, L, pharynx_ratio=ph / (L - ph)), fmax))
        except (RuntimeError, ValueError, FloatingPointError):
            out.append(np.full(4, np.nan))
    return np.array(out)


def _pool(fn, rows):
    if len(rows) == 0:
        return np.zeros((0, 4))
    chunks = [rows[i:i + 100] for i in range(0, len(rows), 100)]
    with ProcessPoolExecutor(WORKERS) as ex:
        return np.concatenate(list(ex.map(fn, chunks)))


def _params(M):
    """Rows of E1-term dicts from clip-mean head outputs (constriction where p > 0.5)."""
    ix = {t: i for i, t in enumerate(OUT_T)}
    rows = []
    for m in M:
        p = {t: float(m[ix[t]]) for t in EMU_IN if t in ix}
        p["con"] = float(m[ix["con"]] > 0.5)
        rows.append(p)
    return rows


def _err3(P, F):
    e = _cents_err(P[:, :3], F[:, :3])
    return e


def _stat(e):
    """Mean over F1-F3 of the per-formant medians (rows with all three finite)."""
    ok = np.all(np.isfinite(e), 1)
    return float(np.mean([np.median(e[ok, i]) for i in range(3)])), ok


def _r2(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 3:
        return np.nan
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(np.unique(y[ok])) == 2 else np.nan


def report():
    d218 = _mod("d218_tract_head")
    d203 = _mod("d203_tract_probe")
    REP.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    L = ["D-220: closed formants derived from a tract head on B+I's frozen trunk (E1, H1b)", ""]
    bar = json.load(open(CACHE / "emu_bar.json"))
    res["E1"] = bar
    em = torch_load_meta()
    L.append(f"E1 ({em['epochs']} epochs): " + ("PASSES" if bar["passes"] else "FAILS") +
             f" the bar (median <= {BAR_MED:g} c and 99th percentile <= {BAR_P99:g} c on each of F1-F4, both sets)")
    for name in ("held-out draws", "D-203's true shapes"):
        L.append(f"  {name:20s} " + "; ".join(f"F{i} median {bar[name][f'F{i}']['median']:.2f} c, 99th {bar[name][f'F{i}']['p99']:.1f} c, "
                                             f"validity agrees {bar[name][f'F{i}']['validity_agree']:.4f}" for i in range(1, 5)))
    Xd, _, nf, nb = _emu_load("train")
    L.append(f"  E1's draws: {len(Xd)} training, {nf} failed pole searches dropped ({nb} of them a non-positive pole)")
    if USE_E1:
        t = bar["D-203's true shapes"]
        ok3 = all(t[f"F{i}"]["median"] <= BAR_MED and t[f"F{i}"]["p99"] <= BAR_P99 for i in range(1, 5))
        L.append(f"D-221: the formant arm runs with E1 as trained; E1's bar on D-203's true shapes only: "
                 + ("passes" if ok3 else "FAILS"))
        res["E1_bar_eval_shapes"] = ok3
    L.append("")

    # evaluation clips (D-218's filter) and validation clips
    lab_e = _ext(d218._labels(d218.D203, d218.N_EVAL), dict(np.load(CACHE / "labels_eval.npz")))
    ok = (lab_e["residual"] <= d203.RESIDUAL_MAX) & np.all(np.isfinite(lab_e["F"][:, :4]), 1)
    ok &= np.all(np.isfinite(lab_e["Fa"][:, :4]) & np.isfinite(lab_e["Ba"][:, :4]), 1)
    for tk in TRUNKS:
        for a in ("C", "U"):
            ok &= np.load(d218._featfile("eval", tk, a))["n"][:len(ok)] > 0
    keep = np.flatnonzero(ok)
    g = keep // 2
    Fe = lab_e["F"][keep, :4].astype(float)
    lab_t = _ext(d218._labels(d218.TRAIN, d218.N_TRAIN), dict(np.load(CACHE / "labels_train.npz")))
    L.append(f"Evaluation clips kept: {len(keep)} of {len(lab_e['q1'])}; constricted targets {lab_e['con'][keep].mean():.3f}")
    emu_floor = np.load(CACHE / "emu_eval_err.npy")[keep, :3]
    res["E1_floor"] = _stat(emu_floor)[0]
    L.append(f"E1's floor on these clips' true shapes (mean over F1-F3 of median |cents|): {res['E1_floor']:.2f}")
    L.append("")

    H = {(tk, arm): dict(np.load(CACHE / f"head_{tk}_{arm}.npz")) for tk in TRUNKS
         for arm in ["L", "null"] + ([f"LF{lam:g}" for lam in LAMBDAS] if (bar["passes"] or USE_E1) else [])}
    ix = {t: i for i, t in enumerate(OUT_T)}

    # lambda on the early-stopping clips
    chosen = {}
    if bar["passes"] or USE_E1:
        L.append("Lambda (early-stopping clips, C and U frames together): exact-pole error (mean over F1-F3 of medians, "
                 "against the closed poles) and q1 / q2 / pharynx R^2 against arm L's")
        for tk in TRUNKS:
            va = H[(tk, "L")]["va_ids"]
            Fv = lab_t["F"][va, :4].astype(float)
            base = H[(tk, "L")]["va"]
            r2b = {t: _r2(lab_t[t][va].astype(float), base[:, ix[t]]) for t in ("q1", "q2", "phar")}
            eb = _stat(_err3(_pool(_pole_rows, _params(base)), Fv))[0]
            line = [f"L err {eb:.1f}"]
            best = None
            for lam in LAMBDAS:
                m = H[(tk, f"LF{lam:g}")]["va"]
                r2 = {t: _r2(lab_t[t][va].astype(float), m[:, ix[t]]) for t in ("q1", "q2", "phar")}
                e = _stat(_err3(_pool(_pole_rows, _params(m)), Fv))[0]
                okk = all(r2[t] >= r2b[t] - BAR_KEEP for t in r2)
                line.append(f"{lam:g}: err {e:.1f}, R^2 " + "/".join(f"{r2[t]:.3f}" for t in r2) + ("" if okk else " (drops)"))
                if okk and (best is None or e < best[1]):
                    best = (lam, e)
            chosen[tk] = best[0] if best else None
            L.append(f"  {TRUNKS[tk]:18s} " + "; ".join(line) + f"  -> lambda {chosen[tk]}")
        res["lambda"] = chosen
        L.append("")

    # separability
    Xs = {"C": d203.design(lab_e["Fa"][keep, :4], lab_e["Ba"][keep, :4]), "U": d203.design(lab_e["F"][keep, :4], lab_e["B"][keep, :4])}
    con = lab_e["con"][keep] > 0.5
    L.append("Separability (arm L; ceiling from the audio's exact formants and bandwidths out of fold, ridge and trees; "
             "null the shuffle head). Constriction parameters on constricted targets only")
    sep_cache: dict = {}
    targets = list(NEW_T) + ["lc", "acr"]
    for a in ("C", "U"):
        for t in targets:
            m = con if t in ("lc", "acr") else np.ones(len(keep), bool)
            y = lab_e[t][keep].astype(float)
            sep_cache[(t, a)] = _r2(y[m], d203.oof(Xs[a][m], y[m], g[m], models=("ridge", "trees")))
        sep_cache[("con", a)] = _auc(con.astype(int), d203.oof(Xs[a], con.astype(float), g, models=("ridge", "trees")))
    sep: dict = {}
    for tk in TRUNKS:
        for a in ("C", "U"):
            M, N0 = H[(tk, "L")][f"eval_{a}"][keep], H[(tk, "null")][f"eval_{a}"][keep]
            r = {}
            for t in targets:
                m = con if t in ("lc", "acr") else np.ones(len(keep), bool)
                y = lab_e[t][keep].astype(float)
                r[t] = {"head": _r2(y[m], M[m, ix[t]]), "ceiling": sep_cache[(t, a)], "null": _r2(y[m], N0[m, ix[t]])}
            r["con"] = {"head": _auc(con.astype(int), M[:, ix["con"]]), "ceiling": sep_cache[("con", a)],
                        "null": _auc(con.astype(int), N0[:, ix["con"]])}
            sep[(tk, a)] = r
            res[f"sep|{tk}|{a}"] = r
            L.append(f"  {TRUNKS[tk]:18s} {a}: " + "; ".join(
                f"{t} {r[t]['head']:.2f} (ceil {r[t]['ceiling']:.2f}, null {r[t]['null']:.2f})" for t in targets + ["con"]))
    L.append("")

    # pole errors
    L.append("Pole error against the true closed poles (exact tube.poles of the predicted shape; median |cents| F1 / F2 / F3; "
             "stat = their mean)")
    pe: dict = {}
    for tk in TRUNKS:
        for a in ("C", "U"):
            arms = {"L": H[(tk, "L")][f"eval_{a}"][keep]}
            if chosen.get(tk) is not None:
                arms["L+F"] = H[(tk, f"LF{chosen[tk]:g}")][f"eval_{a}"][keep]
            P = {name: _pool(_pole_rows, _params(M)) for name, M in arms.items()}
            M = arms["L"]
            P["D-219 shape"] = _pool(_pole_rows_d219, [tuple(r) for r in M[:, [ix["q1"], ix["q2"], ix["L"], ix["phar"]]]])
            zr = np.load(str(READINGS[tk]).format(a=a))
            rd = np.full((max(len(lab_e["q1"]), int(zr["ids"].max()) + 1), 4), np.nan)
            rd[zr["ids"]] = zr["F"]
            P["model's readings"] = rd[keep]
            row = {}
            for name, PP in P.items():
                e = _err3(PP, Fe)
                s, okr = _stat(e)
                row[name] = {"stat": s, "per": [float(np.median(e[okr, i])) for i in range(3)], "n": int(okr.sum()), "e": e}
            pe[(tk, a)] = row
            L.append(f"  {TRUNKS[tk]:18s} {a}: " + "; ".join(
                f"{n} {v['per'][0]:.0f}/{v['per'][1]:.0f}/{v['per'][2]:.0f} ({v['stat']:.1f})" for n, v in row.items()))
            res[f"poles|{tk}|{a}"] = {n: {k: v[k] for k in ("stat", "per", "n")} for n, v in row.items()}
    L.append("")

    # kept: q1, q2, pharynx R^2 against D-218's head
    L.append("Kept: R^2 of q1 / q2 / pharynx on C (D-218's head, arm L, arm L+F)")
    kept: dict = {}
    for tk in TRUNKS:
        z = np.load(ROOT / f"cache/d218/head_{tk}.npz")
        d = d218._clip_means(z["frames_C"], z["off_C"], keep)
        r = {"D-218": [_r2(lab_e[t][keep].astype(float), d[:, d218.TARGETS.index(t)]) for t in ("q1", "q2", "phar")],
             "L": [_r2(lab_e[t][keep].astype(float), H[(tk, "L")]["eval_C"][keep, ix[t]]) for t in ("q1", "q2", "phar")]}
        if chosen.get(tk) is not None:
            r["L+F"] = [_r2(lab_e[t][keep].astype(float), H[(tk, f"LF{chosen[tk]:g}")]["eval_C"][keep, ix[t]])
                        for t in ("q1", "q2", "phar")]
        kept[tk] = r
        res[f"kept|{tk}"] = r
        L.append(f"  {TRUNKS[tk]:18s} " + "; ".join(f"{n} " + "/".join(f"{v:.3f}" for v in vals) for n, vals in r.items()))
    L.append("")

    # rule
    rng = np.random.default_rng(220)
    L.append(f"Rule (B+I seeds, on C; U reported). (a) recovered: R^2 >= {BAR_R2} (AUC >= {BAR_AUC}) and within {BAR_CEIL} "
             f"of the ceiling; partly: >= the floor only. (b) L+F's stat >= {BAR_GAIN:.0%} below L's, each seed's paired "
             f"bootstrap interval ({N_BOOT} draws over speaker draws) below 0, q1 / q2 / pharynx R^2 within {BAR_KEEP} of L's")
    verdict_a: dict = {}
    verdict_b: dict = {}
    for a in ("C", "U"):
        for tk in TRUNKS:
            r = sep[(tk, a)]
            va: dict = {}
            for grp, ts in list(SEP.items()) + [("constriction", ("con",))]:
                head = float(np.mean([r[t]["head"] for t in ts]))
                ceil = float(np.mean([r[t]["ceiling"] for t in ts]))
                floor = BAR_AUC if grp == "constriction" else BAR_R2
                va[grp] = ("recovered" if head >= floor and head >= ceil - BAR_CEIL else "partly" if head >= floor else "not",
                           head, ceil)
            verdict_a[(tk, a)] = va
            res[f"a|{tk}|{a}"] = va
            vb = None
            if chosen.get(tk) is not None:
                eL, eF = pe[(tk, a)]["L"]["e"], pe[(tk, a)]["L+F"]["e"]
                okb = np.all(np.isfinite(eL), 1) & np.all(np.isfinite(eF), 1)
                sL, sF = _stat(eL[okb])[0], _stat(eF[okb])[0]
                spk = np.unique(g[okb])
                gi = {s: np.flatnonzero(g[okb] == s) for s in spk}
                diffs = []
                for _ in range(N_BOOT):
                    idx = np.concatenate([gi[s] for s in rng.choice(spk, len(spk))])
                    diffs.append(_stat(eF[okb][idx])[0] - _stat(eL[okb][idx])[0])
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                gain = 1 - sF / sL
                kp = all(kept[tk]["L+F"][i] >= kept[tk]["L"][i] - BAR_KEEP for i in range(3)) if a == "C" else None
                holds = gain >= BAR_GAIN and hi < 0 and (kp if kp is not None else True)
                vb = {"L": sL, "L+F": sF, "gain": gain, "ci": [float(lo), float(hi)], "kept": kp, "holds": bool(holds)}
            verdict_b[(tk, a)] = vb
            res[f"b|{tk}|{a}"] = vb
            L.append(f"  {TRUNKS[tk]:18s} {a}: (a) " + ", ".join(f"{k} {v[0]} ({v[1]:.2f} vs ceiling {v[2]:.2f})" for k, v in va.items())
                     + ("; (b) not run" if vb is None else
                        f"; (b) L {vb['L']:.1f} -> L+F {vb['L+F']:.1f} c ({vb['gain']:+.0%}), interval [{vb['ci'][0]:+.1f}, "
                        f"{vb['ci'][1]:+.1f}]" + ("" if vb['kept'] is None else f", shape kept {vb['kept']}") + f": {'holds' if vb['holds'] else 'fails'}"))
    L.append("")
    a_out = {grp: ("recovered" if all(verdict_a[(tk, "C")][grp][0] == "recovered" for tk in DECIDE_SEEDS) else
                   "partly" if all(verdict_a[(tk, "C")][grp][0] in ("recovered", "partly") for tk in DECIDE_SEEDS) else "not")
             for grp in list(SEP) + ["constriction"]}
    b_out = all(verdict_b[(tk, "C")] is not None and verdict_b[(tk, "C")]["holds"] for tk in DECIDE_SEEDS)
    res["outcome"] = {"a": a_out, "b": b_out}
    L.append("OUTCOME (both B+I seeds, C): (a) " + ", ".join(f"{k} {v}" for k, v in a_out.items()) +
             f"; (b) formant gradients help: {'HOLDS' if b_out else 'does not hold' if (bar['passes'] or USE_E1) else 'not run (E1 failed its bar)'}")
    txt = "\n".join(L)
    print(txt)
    stem = "d221" if USE_E1 else "d220"
    (REP / f"{stem}.txt").write_text(txt + "\n", encoding="utf-8")
    json.dump({k: v for k, v in res.items()}, open(REP / f"{stem}.json", "w"), indent=1, default=_plain)


def torch_load_meta():
    import torch
    z = torch.load(CACHE / "emu.pt", map_location="cpu", weights_only=False)
    return {"epochs": int(z["epochs"]), "best": float(z["best"])}


if __name__ == "__main__":
    {"labels": labels, "emudata": emudata, "emutrain": emutrain, "heads": heads, "report": report}[sys.argv[1]]()
