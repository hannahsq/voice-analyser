"""D-162: would knowing the anatomical tract length stop the formant heads dropping F2? An oracle on frozen features.

Frozen encoder output h (`Teacher.enc`) of each trunk on train_v2w: the first 3000 training clips (heads' training
frames) and the 2000 validation clips (scored). Fresh read-out heads (D-081 B's form: LayerNorm -> 256 -> GELU ->
256 -> GELU, then 4 x FORMANT_AXIS bins), trained with the model's formant loss (`heatmap_ce`, mean over F1-F4) on
sonorant frames, decoded as the model decodes (`bins.decode`). Variants: h; h + the clip's true aVTL (log2 cm);
h + a shuffled aVTL (another clip's, the null); h + the trunk's own aVTL head pooled over the clip (median of
`vtl_mu` over the clip's sonorant frames: the clip-context estimate). Head seeds 1 and 2.

    python scripts/analysis/d162_vtl_oracle.py features TRUNK      -> cache/d162/<trunk>_{train,val}.npz
    python scripts/analysis/d162_vtl_oracle.py fit TRUNK           -> cache/d162/fit_<trunk>.npz
    python scripts/analysis/d162_vtl_oracle.py report              -> reports/analysis/d162/d162.{txt,json}
    python scripts/analysis/d162_vtl_oracle.py smoke               (mechanics only: 20 clips, 20 steps; nothing written)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FLAT = ROOT / "data/synth/train_v2w/flat"
CACHE = ROOT / "cache/d162"
REP = ROOT / "reports/analysis/d162"
TRUNKS = {"5b_s1": "runs/d040_5b_s1_b20k/ckpt_last.pt", "5b_s2": "runs/d040_5b_s2_b20k/ckpt_last.pt",
          "z_s1": "runs/d161_zero_s1/ckpt_last.pt", "z_s2": "runs/d161_zero_s2/ckpt_last.pt"}
DECIDING = ("5b_s1", "5b_s2")
N_TRAIN, VAL0, VAL1 = 3000, 98000, 100000
STEPS, BATCH, LR = 4000, 8192, 1e-3
SEEDS = (1, 2)
VARIANTS = ("h", "h+aVTL", "h+aVTL shuffled", "h+aVTL pooled")
HARD_F0, HARD_B2 = 150.0, 250.0
ROOM, CUT = 0.02, 0.8
N_BOOT = 1000


def _ids(split, smoke=False):
    ids = np.arange(N_TRAIN) if split == "train" else np.arange(VAL0, VAL1)
    return ids[:20] if smoke else ids


def _extract(trunk, split, smoke=False):
    import torch

    from vocal_analysis.features.vqt import TorchVQT
    from vocal_analysis.models.infer import decode_outputs, load_teacher

    torch.set_num_threads(6)
    dev = torch.device(os.environ.get("VA_DEVICE", "cpu"))
    md = load_teacher(str(ROOT / TRUNKS[trunk]), dev)[0]
    cap = {}
    md.enc.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))  # (B, T, d)
    vq = TorchVQT(dev)
    a = np.load(FLAT / "audio.npy", mmap_mode="r")
    ao, fo = np.load(FLAT / "audio_offsets.npy"), np.load(FLAT / "frame_offsets.npy")
    lab = {k: np.load(FLAT / f"label_{k}.npy", mmap_mode="r") for k in ("formants", "bandwidths", "f0", "voiced", "sonorant")}
    length = np.load(FLAT / "clip_length_cm.npy")
    acc = {k: [] for k in ("h", "clip", "F", "B", "f0", "voiced", "Fm", "avtl", "pooled")}
    with torch.inference_mode():
        for i in _ids(split, smoke):
            y = np.asarray(a[ao[i]:ao[i + 1]], np.float32) / 32768.0
            n = int(fo[i + 1] - fo[i])
            out = md(vq.log_power(torch.from_numpy(y)[None].to(dev), len(y) // 160 + 1))
            h = cap["h"][0, :n].float().cpu().numpy()
            r = decode_outputs({k: v[0].float().cpu().numpy() for k, v in out.items()})
            F = np.asarray(lab["formants"][fo[i]:fo[i] + n, :4], float)
            son = np.asarray(lab["sonorant"][fo[i]:fo[i] + n]) > 0.5
            keep = son & np.all(np.isfinite(F) & (F > 0), 1)
            if not keep.any():
                continue
            vm = r["vtl_log2cm"][:n]
            acc["h"].append(h[keep].astype(np.float16))
            acc["clip"].append(np.full(keep.sum(), i, np.int32))
            acc["F"].append(F[keep].astype(np.float32))
            acc["B"].append(np.asarray(lab["bandwidths"][fo[i]:fo[i] + n, :4], np.float32)[keep])
            acc["f0"].append(np.asarray(lab["f0"][fo[i]:fo[i] + n], np.float32)[keep])
            acc["voiced"].append(np.asarray(lab["voiced"][fo[i]:fo[i] + n])[keep] > 0.5)
            acc["Fm"].append(r["formants"][:n, :4][keep].astype(np.float32))
            acc["avtl"].append(np.full(keep.sum(), np.log2(length[i]), np.float32))
            acc["pooled"].append(np.full(keep.sum(), np.median(vm[son]), np.float32))
    return {k: np.concatenate(v) for k, v in acc.items()}


def cmd_features(trunk):
    CACHE.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        out = CACHE / f"{trunk}_{split}.npz"
        if not out.exists():
            np.savez(out, **_extract(trunk, split))
            print(trunk, split, flush=True)


def _inputs(z, variant, rng_seed=162):
    """The oracle column for a variant (None for h). The shuffled aVTL permutes clips' lengths among the split's clips."""
    if variant == "h":
        return None
    if variant == "h+aVTL":
        return z["avtl"]
    if variant == "h+aVTL pooled":
        return z["pooled"]
    clips, inv = np.unique(z["clip"], return_inverse=True)
    per = np.zeros(len(clips), np.float32)
    per[inv] = z["avtl"]
    return np.random.default_rng(rng_seed).permutation(per)[inv]


def _fit(xt, yt, xv, seed, steps=STEPS):
    import torch
    from torch import nn

    from vocal_analysis.models.bins import FORMANT_AXIS, decode
    from vocal_analysis.train.losses import heatmap_ce

    torch.set_num_threads(6)
    dev = torch.device(os.environ.get("VA_DEVICE", "cpu"))
    nb = FORMANT_AXIS.n_bins
    mu, sd = xt.mean(0), xt.std(0) + 1e-6
    Xt = torch.from_numpy(((xt - mu) / sd).astype(np.float32)).to(dev)
    Yt = torch.from_numpy(yt.astype(np.float32)).to(dev)
    Xv = torch.from_numpy(((xv - mu) / sd).astype(np.float32)).to(dev)
    torch.manual_seed(seed)
    d = xt.shape[1]
    head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 4 * nb)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.075)
    g = torch.Generator().manual_seed(seed)
    ones = torch.ones(BATCH, dtype=torch.bool, device=dev)
    for _ in range(steps):
        i = torch.randint(len(Yt), (BATCH,), generator=g).to(dev)
        lg = head(Xt[i]).view(BATCH, 4, nb)
        loss = sum(heatmap_ce(lg[:, n], Yt[i, n], ones, FORMANT_AXIS) for n in range(4)) / 4
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.inference_mode():
        out = []
        for j in range(0, len(Xv), 16384):
            p = torch.softmax(head(Xv[j:j + 16384]).view(-1, 4, nb).float(), -1).cpu().numpy()
            out.append(decode(p, FORMANT_AXIS)[0])
    return np.concatenate(out).astype(np.float32)


def cmd_fit(trunk, smoke=False):
    out = CACHE / f"fit_{trunk}.npz"
    if out.exists() and not smoke:
        return
    if smoke:
        zt, zv = _extract(trunk, "train", True), _extract(trunk, "val", True)
    else:
        zt, zv = dict(np.load(CACHE / f"{trunk}_train.npz")), dict(np.load(CACHE / f"{trunk}_val.npz"))
    ht, hv = zt["h"].astype(np.float32), zv["h"].astype(np.float32)
    res = {}
    for v in VARIANTS:
        ct, cv = _inputs(zt, v), _inputs(zv, v)
        xt = ht if ct is None else np.column_stack([ht, ct])
        xv = hv if cv is None else np.column_stack([hv, cv])
        for s in SEEDS:
            res[f"{v}|{s}"] = _fit(xt, zt["F"], xv, s, 20 if smoke else STEPS)
            print(trunk, v, s, flush=True)
    if smoke:
        print("smoke: shapes", {k: v.shape for k, v in res.items()}, "val frames", len(hv), "finite", float(np.isfinite(res["h|1"]).mean()))
        return
    np.savez(out, **res)


def _fail(Fp, F):
    return np.abs(np.log(Fp[:, 1] / F[:, 2])) < np.abs(np.log(Fp[:, 1] / F[:, 1]))


def cmd_report():
    lines = ["D-162: frozen-feature oracle, the anatomical tract length (aVTL) as an extra input to fresh formant heads.",
             f"train_v2w: heads trained on the first {N_TRAIN} training clips' sonorant frames, scored on the {VAL1 - VAL0} validation clips.",
             f"Dropped F2: the read F2 nearer the true F3 than the true F2. Hard cell: voiced, label f0 <= {HARD_F0:g} Hz, label B2 >= {HARD_B2:g} Hz.",
             "Cells: seed mean (head seeds 1 / 2); differences against h with a 95 % bootstrap over validation clips (seed means).", ""]
    res = {}
    rng = np.random.default_rng(0)
    for trunk in TRUNKS:
        p = CACHE / f"fit_{trunk}.npz"
        if not p.exists():
            continue
        z, P = np.load(CACHE / f"{trunk}_val.npz"), np.load(p)
        F, B, f0, vo, clip = z["F"].astype(float), z["B"].astype(float), z["f0"].astype(float), z["voiced"], z["clip"]
        hard = vo & np.isfinite(f0) & (f0 <= HARD_F0) & (B[:, 1] >= HARD_B2)
        cl, inv = np.unique(clip, return_inverse=True)
        nh = np.bincount(inv, hard, len(cl))
        boot = rng.integers(0, len(cl), (N_BOOT, len(cl)))
        row = {"frames": int(len(F)), "hard_frames": int(hard.sum()), "variants": {}}
        own = _fail(z["Fm"].astype(float), F)
        row["own"] = {"hard": float(own[hard].mean()), "all": float(own.mean())}
        lines.append(f"  trunk {trunk} ({TRUNKS[trunk]}): {len(F)} frames, {int(hard.sum())} in the hard cell; the trunk's own read-out drops F2 on "
                     f"{own[hard].mean():.3f} of hard frames ({own.mean():.4f} of all)")
        fails = {}
        for v in VARIANTS:
            per = {s: _fail(P[f"{v}|{s}"].astype(float), F) for s in SEEDS}
            fh = {s: float(per[s][hard].mean()) for s in SEEDS}
            fa = {s: float(per[s].mean()) for s in SEEDS}
            mae = np.mean([np.nanmean(np.abs(P[f"{v}|{s}"].astype(float) - F), 0) for s in SEEDS], 0)
            fails[v] = np.mean([per[s] for s in SEEDS], 0)
            row["variants"][v] = {"hard": float(np.mean(list(fh.values()))), "hard_by_seed": fh, "spread": abs(fh[1] - fh[2]),
                                  "all": float(np.mean(list(fa.values()))), "mae": mae.tolist()}
        base = row["variants"]["h"]
        cnt_h = np.bincount(inv, fails["h"] * hard, len(cl))
        for v in VARIANTS:
            r = row["variants"][v]
            if v != "h":
                cnt = np.bincount(inv, fails[v] * hard, len(cl))
                d = (cnt[boot].sum(1) - cnt_h[boot].sum(1)) / np.maximum(nh[boot].sum(1), 1)
                r["minus_h"] = [r["hard"] - base["hard"], *map(float, np.percentile(d, [2.5, 97.5]))]
            lines.append(f"    {v:16s} hard {r['hard']:.3f} ({r['hard_by_seed'][1]:.3f} / {r['hard_by_seed'][2]:.3f}); all {r['all']:.4f}; "
                         f"MAE F1-F4 " + " ".join(f"{x:.1f}" for x in r["mae"]) + " Hz" +
                         (f"; minus h {r['minus_h'][0]:+.3f} [{r['minus_h'][1]:+.3f}, {r['minus_h'][2]:+.3f}]" if v != "h" else ""))
        a, sh, po = (row["variants"][k] for k in ("h+aVTL", "h+aVTL shuffled", "h+aVTL pooled"))
        spread = max(r["spread"] for r in row["variants"].values())
        room = base["hard"] >= ROOM
        helps = room and a["hard"] <= CUT * base["hard"] and a["minus_h"][2] < 0 and abs(a["minus_h"][0]) > 3 * spread \
            and not sh["minus_h"][2] < 0
        gain = base["hard"] - a["hard"]
        row["room"], row["helps"] = room, helps
        row["pooled_share"] = float((base["hard"] - po["hard"]) / gain) if gain > 0 else None
        lines.append(f"    room (h >= {ROOM:g}): {'yes' if room else 'NO'}; aVTL helps (<= {CUT:g} x h, interval below 0, beyond 3 x the seed spread "
                     f"{spread:.3f}, shuffled not below h): {'YES' if helps else 'no'}; share of the gain kept by the pooled estimate: "
                     + (f"{row['pooled_share']:.2f}" if row["pooled_share"] is not None else "n/a"))
        lines.append("")
        res[trunk] = row
    dec = [res[t] for t in DECIDING if t in res]
    if len(dec) < 2:
        reading = "INCOMPLETE"
    elif not all(r["room"] for r in dec):
        reading = "NO ROOM: the fresh heads on a deciding trunk rarely drop F2; uninformative"
    elif all(r["helps"] for r in dec):
        reading = "aVTL HELPS"
    elif not any(r["helps"] for r in dec):
        reading = "aVTL DOES NOT HELP"
    else:
        reading = "MIXED: reported, Hannah decides"
    lines.append(f"Reading (registered, trunks {', '.join(DECIDING)}): {reading}")
    res["reading"] = reading
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "d162.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (REP / "d162.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "features":
        cmd_features(sys.argv[2])
    elif cmd == "fit":
        cmd_fit(sys.argv[2])
    elif cmd == "smoke":
        cmd_fit("5b_s1", smoke=True)
    else:
        cmd_report()
