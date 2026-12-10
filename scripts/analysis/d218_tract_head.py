r"""D-218: a per-frame tract-shape head (H1) on frozen trunks. See decisions.md D-218.

    (render: d203_tract_probe.py render cache/d218/train with D203_SEED=5218 D203_N=5000 D203_NK=0; see chains/d218.sh)
    python d218_tract_head.py features        (GPU, short bursts: each trunk's per-frame h on the training clips
                                               (cache/d218/train) and on D-203's clips (cache/d203), arms C and U)
    python d218_tract_head.py heads           (GPU: one head per trunk, early stopping on 10 % of training speaker draws)
    python d218_tract_head.py report          (CPU: the rule, against D-211's ridge (2a) and the ceiling (2b*))

Frames: those the trunk calls voiced and sonorant with f0 > 0 (D-203's rule). Channel augmentation: teacher v3's, D-203's
draw [5059, j] on D-203's clips (as D-203 and D-211), [5218, j] on the training clips.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("D218_CACHE", ROOT / "cache/d218"))  # smoke tests set another
TRAIN = CACHE / "train"
D203 = ROOT / "cache/d203"
REP = Path(os.environ.get("D218_REP", ROOT / "reports/analysis/d218"))
N_TRAIN = int(os.environ.get("D218_NTRAIN", 5000 * 2))  # registered: 10,000 (smoke tests set fewer)
N_EVAL = int(os.environ.get("D218_NEVAL", 2500 * 2))
TRUNKS = {"bi1": "d211_bi_s1_b20k", "bi2": "d211_bi_s2_b20k", "b1": "d211_b_s1_b20k", "b2": "d211_b_s2_b20k",
          "v31": "d040_5b_s2_b20k"}
CKPT = {k: ROOT / "runs" / r / ("ckpt_020000.pt" if r.startswith("d040") else "ckpt_last.pt") for k, r in TRUNKS.items()}
TARGETS = ("q1", "q2", "L", "phar", "oral", "pg", "pm", "epi")
DECIDE = ("q1", "q2", "phar")
BAR_CEIL, BAR_GAIN = 0.05, 0.05
N_BOOT = 1000
HEAD_SEED = 218


def _mod(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/analysis/{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    sys.path.insert(0, str(ROOT / "scripts/analysis"))
    spec.loader.exec_module(m)
    return m


def _labels(out: Path, n: int) -> dict:
    rows = [dict(np.load(out / "labels" / f"{j:05d}.npz")) for j in range(n)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def _featfile(which: str, trunk: str, arm: str) -> Path:
    return CACHE / f"feat_{which}_{trunk}_{arm}.npz"


# ---------------------------------------------------------------- features

def features():
    import torch

    d203 = _mod("d203_tract_probe")
    d45 = _mod("d045_discriminator")
    from vocal_analysis.device import DeviceConfig, setup_device
    from vocal_analysis.synth.channel import ChannelConfig, augment
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    sets = {"train": (TRAIN, N_TRAIN, 5218), "eval": (D203, N_EVAL, 5059)}

    def audio(out, j, seed, arm):
        z = np.load(out / "clips" / arm / f"{j:05d}.npz")
        x, voiced = z["audio"], z["voiced"]
        mask = np.pad(np.repeat(voiced, 160), (0, max(0, len(x) - 160 * len(voiced))))[: len(x)]
        return augment(x.astype(np.float64), np.random.default_rng([seed, j]), channel, mask, codec_stream=False)[0]

    for tk in TRUNKS:
        todo = [(w, a) for w in sets for a in ("C", "U") if not _featfile(w, tk, a).exists()]
        if not todo:
            continue
        m = d203.V31(CKPT[tk], dev)
        for w, a in todo:
            out, n, seed = sets[w]
            H, off, nf = [], [0], np.zeros(n, int)
            for j in range(n):
                p = out / "clips" / a / f"{j:05d}.npz"
                if p.exists():
                    r = m.file(audio(out, j, seed, a).astype(np.float32))
                    ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
                    nf[j] = ok.sum()
                    if ok.any():
                        H.append(r["h"][ok].astype(np.float16))
                off.append(off[-1] + nf[j])
            np.savez(_featfile(w, tk, a), h=np.concatenate(H), off=np.array(off), n=nf)
            print(f"features {tk} {w} {a}: {n} clips, {int((nf == 0).sum())} without frames, {off[-1]} frames", flush=True)
        del m
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- heads

def _train_keep(lab) -> np.ndarray:
    ok = lab["residual"] <= 0.01
    for t in TARGETS:
        ok &= np.isfinite(lab[t].astype(float))
    return ok


def _frames(which, tk, clips, lab):
    """Frames of the given clips from arms C and U: h, the clip's targets, the clip id and arm."""
    X, Y, C, A = [], [], [], []
    for ai, a in enumerate(("C", "U")):
        z = np.load(_featfile(which, tk, a))
        off = z["off"]
        sel = np.concatenate([np.arange(off[j], off[j + 1]) for j in clips]) if len(clips) else np.zeros(0, int)
        cid = np.concatenate([np.full(off[j + 1] - off[j], j) for j in clips])
        X.append(z["h"][sel])
        Y.append(np.stack([lab[t].astype(float)[cid] for t in TARGETS], 1))
        C.append(cid)
        A.append(np.full(len(cid), ai))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(C), np.concatenate(A)


def _split(lab):
    """Training clips and early-stopping clips (10 % of speaker draws held out, HEAD_SEED)."""
    keep = np.flatnonzero(_train_keep(lab))
    rng = np.random.default_rng(HEAD_SEED)
    spk = np.unique(keep // 2)
    hold = set(rng.choice(spk, len(spk) // 10, replace=False).tolist())
    return np.array([j for j in keep if j // 2 not in hold]), np.array([j for j in keep if j // 2 in hold])


def fit(tk, dev, lab, tr_c, va_c) -> dict:
    """D-218's head for trunk tk (also used by D-219, which keeps the weights): net (eval mode), standardisation,
    validation-loss log."""
    import torch
    Xtr, Ytr, _, _ = _frames("train", tk, tr_c, lab)
    Xva, Yva, _, _ = _frames("train", tk, va_c, lab)
    mx, sx = Xtr.astype(np.float32).mean(0), Xtr.astype(np.float32).std(0) + 1e-6
    my, sy = Ytr.mean(0), Ytr.std(0)

    def T(x, m, s):
        return torch.from_numpy(((x.astype(np.float32) - m) / s).astype(np.float32)).to(dev)
    xt, yt, xv, yv = T(Xtr, mx, sx), T(Ytr, my, sy), T(Xva, mx, sx), T(Yva, my, sy)
    torch.manual_seed(HEAD_SEED)
    net = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, len(TARGETS))).to(dev)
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
    del xt, yt, xv, yv
    return {"net": net, "mx": mx, "sx": sx, "my": my, "sy": sy, "log": log, "best": best, "n_train": len(Xtr)}


def predict(h, net, mx, sx, my, sy, dev) -> np.ndarray:
    import torch
    with torch.inference_mode():
        x = torch.from_numpy(((h.astype(np.float32) - mx) / sx).astype(np.float32)).to(dev)
        return torch.cat([net(x[i:i + 65536]) for i in range(0, len(x), 65536)]).cpu().numpy() * sy + my


def heads():
    import torch
    from vocal_analysis.device import DeviceConfig, setup_device
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    lab = _labels(TRAIN, N_TRAIN)
    tr_c, va_c = _split(lab)
    for tk in TRUNKS:
        outp = CACHE / f"head_{tk}.npz"
        if outp.exists():
            continue
        f = fit(tk, dev, lab, tr_c, va_c)
        net, log, best = f["net"], f["log"], f["best"]
        preds = {}
        for a in ("C", "U"):
            z = np.load(_featfile("eval", tk, a))
            pe = predict(z["h"], net, f["mx"], f["sx"], f["my"], f["sy"], dev)
            preds[f"frames_{a}"] = pe.astype(np.float32)
            preds[f"off_{a}"] = z["off"]
        np.savez(outp, val_loss=np.array(log), epochs=len(log), **preds)
        print(f"head {tk}: {len(log)} epochs, best val loss {best:.4f}, {f['n_train']} train frames", flush=True)
        del f, net
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- report

def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def _clip_means(frames, off, ids):
    return np.stack([frames[off[j]:off[j + 1]].mean(0) for j in ids])


def report():
    d203 = _mod("d203_tract_probe")
    lab = _labels(D203, N_EVAL)
    ok = (lab["residual"] <= d203.RESIDUAL_MAX) & np.all(np.isfinite(lab["F"][:, :4]), 1)
    ok &= np.all(np.isfinite(lab["Fa"][:, :4]) & np.isfinite(lab["Ba"][:, :4]), 1)
    H = {(tk, a): np.load(_featfile("eval", tk, a)) for tk in TRUNKS for a in ("C", "U")}
    P = {tk: np.load(CACHE / f"head_{tk}.npz") for tk in TRUNKS}
    for (tk, a), z in H.items():
        ok &= z["n"] > 0
    keep = np.flatnonzero(ok)
    g = keep // 2
    y = {t: lab[t][keep].astype(float) for t in TARGETS}
    head = {(tk, a): _clip_means(P[tk][f"frames_{a}"], P[tk][f"off_{a}"], keep) for tk in TRUNKS for a in ("C", "U")}
    hmean = {(tk, a): _clip_means(H[(tk, a)]["h"].astype(np.float32), H[(tk, a)]["off"], keep) for tk in TRUNKS for a in ("C", "U")}
    Xs = {"C": d203.design(lab["Fa"][keep, :4], lab["Ba"][keep, :4]), "U": d203.design(lab["F"][keep, :4], lab["B"][keep, :4])}
    ceil = {(t, a): d203.oof(Xs[a], y[t], g) for t in TARGETS for a in ("C", "U")}
    ridge = {(tk, t, a): d203.oof(hmean[(tk, a)], y[t], g) for tk in TRUNKS for t in DECIDE for a in ("C", "U")}
    ti = {t: i for i, t in enumerate(TARGETS)}
    boots = list(d203._speaker_boot(g, np.random.default_rng([5218, 1]), N_BOOT))
    r2 = d203._r2
    res = {"n_clips": int(len(keep)), "epochs": {tk: int(P[tk]["epochs"]) for tk in TRUNKS}}
    L = [f"D-218: a per-frame tract-shape head on frozen trunks; D-203's clips ({len(keep)} kept per arm, both arms with "
         "frames from every trunk); R^2 per target, clip mean of the head's frame outputs", ""]
    L.append("Head epochs (early stopping): " + ", ".join(f"{TRUNKS[tk]} {int(P[tk]['epochs'])}" for tk in TRUNKS))
    L += ["", "Deciding targets, arm C (U): head | ridge on clip-mean h (D-211's 2a) | ceiling 2b* (true acoustic formants "
          "on C, closed poles on U)"]
    for t in DECIDE:
        L.append(f"  {t}: ceiling C {r2(y[t], ceil[(t, 'C')]):.3f} (U {r2(y[t], ceil[(t, 'U')]):.3f})")
        for tk in TRUNKS:
            hc, hu = r2(y[t], head[(tk, 'C')][:, ti[t]]), r2(y[t], head[(tk, 'U')][:, ti[t]])
            rc, ru = r2(y[t], ridge[(tk, t, 'C')]), r2(y[t], ridge[(tk, t, 'U')])
            res[f"{tk}|{t}"] = {"head_C": hc, "head_U": hu, "ridge_C": rc, "ridge_U": ru}
            L.append(f"    {TRUNKS[tk]:18s} head {hc:.3f} ({hu:.3f})  ridge {rc:.3f} ({ru:.3f})")
    # rule
    L += ["", f"Rule: (a) H1 works: head R^2 on C >= ceiling - {BAR_CEIL} on >= 2 of {', '.join(DECIDE)}, both B+I seeds;",
          f"      (b) interaction helps: B+I head - B head (same seed) on C >= {BAR_GAIN}, 95 % interval above 0, on >= 2, both seeds"]
    works, helps = {}, {}
    for s in (1, 2):
        bi, b = f"bi{s}", f"b{s}"
        nw, nh, rows = 0, 0, []
        for t in DECIDE:
            k = ti[t]

            def gap(ix):
                return r2(y[t][ix], head[(bi, 'C')][ix, k]) - r2(y[t][ix], ceil[(t, 'C')][ix])

            def gain(ix):
                return r2(y[t][ix], head[(bi, 'C')][ix, k]) - r2(y[t][ix], head[(b, 'C')][ix, k])
            al = np.arange(len(keep))
            ge, gl, gh = gap(al), *np.percentile([gap(ix) for ix in boots], [2.5, 97.5])
            de, dl, dh = gain(al), *np.percentile([gain(ix) for ix in boots], [2.5, 97.5])
            nw += ge >= -BAR_CEIL
            nh += de >= BAR_GAIN and dl > 0
            res[f"rule|s{s}|{t}"] = {"head_minus_ceiling": [float(ge), float(gl), float(gh)], "bi_minus_b": [float(de), float(dl), float(dh)]}
            rows.append(f"{t}: head - ceiling {ge:+.3f} [{gl:+.3f}, {gh:+.3f}], B+I - B {de:+.3f} [{dl:+.3f}, {dh:+.3f}]")
        works[s], helps[s] = nw >= 2, nh >= 2
        L.append(f"  seed {s}: " + "; ".join(rows) + f" -> works {works[s]}, helps {helps[s]}")
    w, h = all(works.values()), all(helps.values())
    mixed = len(set(works.values())) > 1 or len(set(helps.values())) > 1
    if mixed:
        out = "MIXED across seeds: reported, Hannah's call"
    elif w and h:
        out = "BOTH HOLD: a tract head goes into T2's retrain design as a candidate output"
    elif w:
        out = "H1 WORKS, NO INTERACTION GAIN: a tract head is worth adding as a structural prior tied to the formants"
    elif h:
        out = "INTERACTION HELPS BUT H1 SHORT OF THE CEILING: mixed by the rule, Hannah's call"
    else:
        out = "H1 FAILS: the head needs more than a frozen trunk (fine-tuning or T2's retrain), recorded for T2's design"
    res["outcome"] = {"works": works, "helps": helps, "text": out}
    L.append("DECISION: " + out)
    # reported
    L += ["", "Reported: every target, head R^2 on C (U) per trunk; ceiling"]
    for t in TARGETS:
        L.append(f"  {t:5s} ceiling {r2(y[t], ceil[(t, 'C')]):.3f} ({r2(y[t], ceil[(t, 'U')]):.3f})  " + "  ".join(
            f"{tk} {r2(y[t], head[(tk, 'C')][:, ti[t]]):.3f} ({r2(y[t], head[(tk, 'U')][:, ti[t]]):.3f})" for tk in TRUNKS))
    f0 = lab["f0"][keep]
    L += ["", "Reported: deciding targets by f0 band, head R^2 on C per trunk"]
    for lo, hi in d203.F0_BANDS:
        m = (f0 >= lo) & (f0 < hi)
        L.append(f"  f0 {lo}-{hi} ({int(m.sum())} clips): " + "; ".join(
            f"{t} " + " ".join(f"{tk} {r2(y[t][m], head[(tk, 'C')][m, ti[t]]):.2f}" for tk in TRUNKS) for t in DECIDE))
    L += ["", "Reported: per-frame R^2 (frame outputs against the clip's constant label; what S1 would inherit), C (U)"]
    for tk in TRUNKS:
        row = []
        for t in DECIDE:
            vals = []
            for a in ("C", "U"):
                fr, off = P[tk][f"frames_{a}"], P[tk][f"off_{a}"]
                yy = np.concatenate([np.full(off[j + 1] - off[j], lab[t][j]) for j in keep]).astype(float)
                pp = np.concatenate([fr[off[j]:off[j + 1], ti[t]] for j in keep])
                vals.append(r2(yy, pp))
            res[f"frame|{tk}|{t}"] = vals
            row.append(f"{t} {vals[0]:.3f} ({vals[1]:.3f})")
        L.append(f"  {TRUNKS[tk]:18s} " + "  ".join(row))
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "d218.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d218.json").write_text(json.dumps(res, indent=1, default=_plain), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    CACHE.mkdir(parents=True, exist_ok=True)
    {"features": features, "heads": heads, "report": report}[sys.argv[1]]()
