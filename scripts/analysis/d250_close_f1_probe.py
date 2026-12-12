r"""D-250: do B+I's frozen trunk features carry close-vowel F1, or is the tract head the bottleneck?

Readers trained per frame on D-249's training frames (its split, early stopping on its held-out speakers) to
predict log2 F1-F3 directly (the clip's closed poles):
  R  MLP 128-256-256-3 on the trunk's h (the tract head's size)
  W  MLP 128-512-512-512-3 on h (capacity)
  S  MLP 129-256-256-3 on a plain log spectrum (1024-sample Hann window, 0-2 kHz, same augmented audio), no trunk
and H, D-249's tract head (F1-F3 as the exact closed poles of its clip-mean shape), all scored on fresh
close-prior clips (D-203's renderer, D-249's prior, seed 5250, 2,000 speaker draws).

    python scripts/analysis/d250_close_f1_probe.py render|features|spectra|train|score|report
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
C50 = Path(os.environ.get("D250_CACHE", ROOT / "cache/d250"))
REP = Path(os.environ.get("D250_REP", ROOT / "reports/analysis/d250"))
C49 = ROOT / "cache/d249"
os.environ["D249_CACHE"] = str(C50)
os.environ["D249_REP"] = str(REP)
os.environ["D203_SEED"] = os.environ.get("D250_SEED", "5250")
os.environ["D249_NSPK"] = os.environ.get("D250_NSPK", "2000")
os.environ["D218_NTRAIN"] = str(2 * int(os.environ["D249_NSPK"]))
sys.path.insert(0, str(ROOT / "scripts/analysis"))

import numpy as np  # noqa: E402

import d249_close_prior as D  # noqa: E402

d218, d220 = D.d218, D.d220
N_FRESH = int(os.environ["D218_NTRAIN"])
N49 = int(os.environ.get("D250_N49", 10000))
SEEDS = (250, 251)
ARMS = ("R", "W", "S")
WIN, FMAX = 1024, 2000.0
NB = int(FMAX / (16000 / WIN)) + 1  # 129 bins
EPOCHS = int(os.environ.get("D250_EPOCHS", 100))
WORKERS = int(os.environ.get("D250_WORKERS", 20))


# ---------------------------------------------------------------- data

def render():
    D.render()


def features():
    D.features()


def _channel():
    import importlib.util
    spec = importlib.util.spec_from_file_location("d045", ROOT / "scripts/analysis/d045_discriminator.py")
    d45 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d45)
    from vocal_analysis.synth.channel import ChannelConfig
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    return ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})


_CH = None


def _spec_one(args):
    """The clip's audio as the trunk heard it (D-218's augmentation, seed 5218), log spectra of its voiced frames."""
    global _CH
    from vocal_analysis.synth.channel import augment
    path, j = args
    if _CH is None:
        _CH = _channel()
    p = Path(path)
    if not p.exists():
        return np.zeros((0, NB), np.float16)
    z = np.load(p)
    x, voiced = z["audio"], z["voiced"]
    mask = np.pad(np.repeat(voiced, 160), (0, max(0, len(x) - 160 * len(voiced))))[: len(x)]
    y = augment(x.astype(np.float64), np.random.default_rng([5218, j]), _CH, mask, codec_stream=False)[0]
    y = np.pad(y, (WIN // 2, WIN // 2))
    w = np.hanning(WIN)
    fr = [k for k in range(len(voiced)) if voiced[k] and 160 * k + WIN <= len(y)]
    if not fr:
        return np.zeros((0, NB), np.float16)
    S = np.abs(np.fft.rfft(np.stack([y[160 * k:160 * k + WIN] * w for k in fr]), axis=1))[:, :NB]
    L = 20 * np.log10(S + 1e-9)
    return (L - L.max(1, keepdims=True)).astype(np.float16)  # level-free


def _specfile(which, a):
    return C50 / f"spec_{which}_{a}.npz"


def spectra():
    sets = {"d249": (C49 / "train", N49), "fresh": (C50 / "train", N_FRESH)}
    for w, (out, n) in sets.items():
        for a in ("C", "U"):
            f = _specfile(w, a)
            if f.exists():
                continue
            jobs = [(str(out / "clips" / a / f"{j:05d}.npz"), j) for j in range(n)]
            with ProcessPoolExecutor(WORKERS) as ex:
                R = list(ex.map(_spec_one, jobs, chunksize=20))
            nf = np.array([len(r) for r in R])
            np.savez(f, h=np.concatenate(R), off=np.concatenate([[0], np.cumsum(nf)]), n=nf)
            print(f"spectra {w} {a}: {n} clips, {int((nf == 0).sum())} without frames, {nf.sum()} frames", flush=True)


def _featpath(which, inp, a):
    if inp == "spec":
        return _specfile(which, a)
    return (C49 if which == "d249" else C50) / f"feat_train_{inp}_{a}.npz"


def _frames(which, inp, clips, F):
    X, Y, C = [], [], []
    for a in ("C", "U"):
        z = np.load(_featpath(which, inp, a))
        off = z["off"]
        sel = np.concatenate([np.arange(off[j], off[j + 1]) for j in clips])
        cid = np.concatenate([np.full(off[j + 1] - off[j], j) for j in clips])
        X.append(z["h"][sel])
        C.append(cid)
        Y.append(np.log2(F[cid, :3] / 1000.0))
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32), np.concatenate(C)


def _F(out, n):
    return d218._labels(out, n)["F"][:, :3].astype(float)


def _d249_split():
    lab = d220._ext(d218._labels(C49 / "train", N49), dict(np.load(C49 / "d220" / "labels_train.npz")))
    tr, va = d218._split(lab)
    F = lab["F"][:, :3].astype(float)
    ok = np.all(np.isfinite(F) & (F > 0), 1)
    return [j for j in tr if ok[j]], [j for j in va if ok[j]], F


# ---------------------------------------------------------------- readers

def _net(arm, din):
    import torch
    nn = torch.nn
    if arm == "W":
        return nn.Sequential(nn.Linear(din, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512),
                             nn.ReLU(), nn.Linear(512, 3))
    return nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 3))


def _fit(arm, Xtr, Ytr, Xva, Yva, seed, dev):
    """D-220's head loop: Adam 1e-3, batch 4096, early stopping (patience 5) on the held-out speakers; loss in cents."""
    import torch
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-6
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)  # noqa: E731
    xt, yt, xv, yv = T((Xtr - mx) / sx), T(Ytr), T((Xva - mx) / sx), T(Yva)
    torch.manual_seed(seed)
    net = _net(arm, Xtr.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, state, wait, log = np.inf, None, 0, []
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(xt), generator=g).to(dev)
        for i in range(0, len(xt), 4096):
            b = perm[i:i + 4096]
            loss = 1200 * (net(xt[b]) - yt[b]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            vl = float(sum(1200 * (net(xv[i:i + 65536]) - yv[i:i + 65536]).abs().sum() for i in range(0, len(xv), 65536))
                       / (3 * len(xv)))
        log.append(vl)
        if vl < best - 1e-3:
            best, wait, state = vl, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 5:
                break
    net.load_state_dict(state)
    net.eval()
    return net, mx, sx, log


def train():
    import torch
    dev = d220._dev()
    out = C50 / "readers"
    out.mkdir(parents=True, exist_ok=True)
    tr, va, F = _d249_split()
    combos = [(a, tk) for a in ("R", "W") for tk in D.TRUNKS] + [("S", "spec")]
    for arm, inp in combos:
        todo = [s for s in SEEDS if not (out / f"{arm}_{inp}_s{s}.pt").exists()]
        if not todo:
            continue
        Xtr, Ytr, _ = _frames("d249", inp, tr, F)
        Xva, Yva, _ = _frames("d249", inp, va, F)
        for s in todo:
            net, mx, sx, log = _fit(arm, Xtr, Ytr, Xva, Yva, s, dev)
            torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mx": mx, "sx": sx, "din": Xtr.shape[1],
                        "epochs": len(log), "best": min(log)}, out / f"{arm}_{inp}_s{s}.pt")
            print(f"reader {arm} {inp} seed {s}: {len(log)} epochs, held-out {min(log):.1f} cents", flush=True)
        del Xtr, Ytr, Xva, Yva
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- scoring

def _clip_mean(P, C, n):
    M = np.full((n, P.shape[1]), np.nan)
    order = np.argsort(C, kind="stable")
    Cs, Ps = C[order], P[order]
    u, st = np.unique(Cs, return_index=True)
    for k, s, e in zip(u, st, np.append(st[1:], len(Cs))):
        M[k] = Ps[s:e].mean(0)
    return M


def score():
    import importlib.util
    import torch
    F = _F(C50 / "train", N_FRESH)
    ok = np.all(np.isfinite(F) & (F > 0), 1)
    clips = [j for j in range(N_FRESH) if ok[j]]
    res = {"F": F.tolist()}
    for arm, inp in [(a, tk) for a in ("R", "W") for tk in D.TRUNKS] + [("S", "spec")]:
        X, _, C = _frames("fresh", inp, clips, F)
        for s in SEEDS:
            z = torch.load(C50 / "readers" / f"{arm}_{inp}_s{s}.pt", map_location="cpu", weights_only=False)
            net = _net(arm, z["din"])
            net.load_state_dict(z["state"])
            net.eval()
            with torch.inference_mode():
                x = torch.from_numpy(((X - z["mx"]) / z["sx"]).astype(np.float32))
                P = torch.cat([net(x[i:i + 65536]) for i in range(0, len(x), 65536)]).numpy()
            res[f"{arm}_{inp}_s{s}"] = (1000 * 2 ** _clip_mean(P, C, N_FRESH)).tolist()
            print(f"scored {arm} {inp} seed {s}", flush=True)
    spec = importlib.util.spec_from_file_location("d222m", ROOT / "scripts/analysis/d222_cascade_derived.py")
    os.environ["D222_CACHE"] = str(C49 / "d222")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for tk in D.TRUNKS:
        X, _, C = _frames("fresh", tk, clips, F)
        raw = m._apply(*m._load_head(tk, "LF", "cpu"), X, "cpu")
        M = _clip_mean(raw.astype(float), C, N_FRESH)
        good = np.all(np.isfinite(M), 1)
        with ProcessPoolExecutor(WORKERS) as ex:
            P = np.array(list(ex.map(D._poles_row, d220._params(M[good]), chunksize=20)))
        Pf = np.full((N_FRESH, 3), np.nan)
        Pf[good] = P[:, :3]
        res[f"H_{tk}"] = Pf.tolist()
        print(f"scored H {tk}", flush=True)
    REP.mkdir(parents=True, exist_ok=True)
    (C50 / "scores.json").write_text(json.dumps(res))


# ---------------------------------------------------------------- report

def _subsets(F):
    return {"i-like": (F[:, 0] < 350) & (F[:, 1] > 1900), "u-like": (F[:, 0] < 400) & (F[:, 1] < 1000),
            "all": np.ones(len(F), bool)}


def _boot(err, spk, rng, B=2000):
    """Median |cents| and a 95 % interval, resampling speaker draws."""
    if len(err) == 0:
        return np.nan, np.nan, np.nan
    u = np.unique(spk)
    idx = {s: np.flatnonzero(spk == s) for s in u}
    med = []
    for _ in range(B):
        pick = np.concatenate([idx[s] for s in rng.choice(u, len(u))])
        med.append(np.median(err[pick]))
    return float(np.median(err)), float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def report():
    S = json.loads((C50 / "scores.json").read_text())
    F = np.array(S["F"])
    sub = _subsets(F)
    spk = np.arange(len(F)) // 2
    rng = np.random.default_rng(250)
    L, out = [], {"n": {k: int(v.sum()) for k, v in sub.items()}}
    L.append(f"D-250: close-vowel formants read from B+I's frozen features. Fresh close-prior clips (seed 5250); "
             f"n i-like {out['n']['i-like']}, u-like {out['n']['u-like']}, all {out['n']['all']}.")
    L.append("Median |error| in cents against the true closed poles (95 % over speaker draws); signed median in brackets.")

    def errs(P):
        return 1200 * np.log2(np.asarray(P, float) / F)

    rows = {}
    for tk in D.TRUNKS:
        rows[f"H {tk}"] = [errs(S[f"H_{tk}"])]
        for a in ("R", "W"):
            rows[f"{a} {tk}"] = [errs(S[f"{a}_{tk}_s{s}"]) for s in SEEDS]
    rows["S spec"] = [errs(S[f"S_spec_s{s}"]) for s in SEEDS]
    for name, E in rows.items():
        out[name] = {}
        for sname, m in sub.items():
            for fi in range(3):
                vals = []
                for e in E:
                    ok = m & np.isfinite(e[:, fi])
                    vals.append((_boot(np.abs(e[ok, fi]), spk[ok], rng), float(np.median(e[ok, fi]))))
                med = float(np.mean([v[0][0] for v in vals]))
                lo = float(np.mean([v[0][1] for v in vals]))
                hi = float(np.mean([v[0][2] for v in vals]))
                sg = float(np.mean([v[1] for v in vals]))
                seeds = [round(v[0][0], 1) for v in vals]
                out[name][f"{sname} F{fi + 1}"] = {"median_abs": med, "lo": lo, "hi": hi, "signed": sg, "seeds": seeds}
        L.append(f"{name}: " + "; ".join(
            f"{sn} F1 {out[name][f'{sn} F1']['median_abs']:.0f} [{out[name][f'{sn} F1']['lo']:.0f}, "
            f"{out[name][f'{sn} F1']['hi']:.0f}] ({out[name][f'{sn} F1']['signed']:+.0f}), "
            f"F2 {out[name][f'{sn} F2']['median_abs']:.0f}, F3 {out[name][f'{sn} F3']['median_abs']:.0f}"
            for sn in sub) + f"; seeds (i-like F1) {out[name]['i-like F1']['seeds']}")
    # rule (i-like F1, per trunk; S is trunk-free)
    s_i = out["S spec"]["i-like F1"]["median_abs"]
    verdicts = {}
    for tk in D.TRUNKS:
        h = out[f"H {tk}"]["i-like F1"]["median_abs"]
        best = min(out[f"R {tk}"]["i-like F1"]["median_abs"], out[f"W {tk}"]["i-like F1"]["median_abs"])
        if best <= 90 and best <= 0.5 * h:
            v = "carries"
        elif best > 0.75 * h and s_i <= 0.5 * best:
            v = "loses"
        elif best > 0.75 * h and s_i > 0.75 * h:
            v = "neither"
        else:
            v = "unclear"
        verdicts[tk] = {"H": h, "best_RW": best, "S": s_i, "verdict": v}
        L.append(f"{tk}: H {h:.0f}, best of R/W {best:.0f}, S {s_i:.0f} cents -> {v}")
    vs = {v["verdict"] for v in verdicts.values()}
    overall = vs.pop() if len(vs) == 1 else "trunks disagree"
    L.append(f"Verdict (both trunks): {overall}")
    out["verdicts"], out["overall"] = verdicts, overall
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "d250.json").write_text(json.dumps(out, indent=1))
    (REP / "d250.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"render": render, "features": features, "spectra": spectra, "train": train, "score": score,
     "report": report}[sys.argv[1]]()
