r"""D-242: is the tract still within the bar when the trunk hears the training channel?

D-241 with teacher v3's channel augmentation on the trunk's input (the config the trunk trained with, as D-223's and
D-224's augmented features), for all four versions of D-223's evaluation draws. The channel is drawn from
[D-223's eval seed, clip] exactly as D-224's `Haug`, so each draw's four versions hear the same channel (the draw
depends only on the generator and the length). Stationary states are D-224's `Haug`; the moving clips get a new trunk
pass (GPU). The re-render target stays the clean clip: only the tract estimate hears the channel.

  python scripts/analysis/d242_augmented_tract.py trunk    # GPU: clip-mean h of the augmented moving clips
  python scripts/analysis/d242_augmented_tract.py score    # CPU, pooled: per-clip misfits (D-241's _one)
  python scripts/analysis/d242_augmented_tract.py report   # reports/analysis/d242/d242.{txt,json}
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d236_moving_f0 as D36  # noqa: E402
import d241_moving_tract as D41  # noqa: E402

CACHE = Path(os.environ.get("D242_CACHE", ROOT / "cache/d242"))
REP = Path(os.environ.get("D242_REP", ROOT / "reports/analysis/d242"))
SMOKE_N = int(os.environ["D242_SMOKE_N"]) if os.environ.get("D242_SMOKE_N") else None
D41.CACHE, D41.REP, D41.SMOKE_N = CACHE, REP, SMOKE_N
D41.D240_STAT = {"bi1": 2.88, "bi2": 2.81}
D241_PT = {  # D-241's PT medians (unaugmented), reported beside
    "bi1": {"stationary": 2.45, "vibrato": 1.53, "drift": 1.57, "fast": 1.87},
    "bi2": {"stationary": 2.30, "vibrato": 1.47, "drift": 1.55, "fast": 1.74}}


def _channel():
    import d045_discriminator as d45
    from vocal_analysis.synth.channel import ChannelConfig
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    return ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})


def _aug(x, j, channel):
    """D-224's augmented input: fade, then the channel from [eval seed, j]."""
    from vocal_analysis.synth.channel import augment
    nf_ = int(P.FADE * P.FS)
    fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(nf_) / nf_)
    x = np.asarray(x, np.float64).copy()
    x[:nf_] *= fade
    x[-nf_:] *= fade[::-1]
    y, par = augment(x, np.random.default_rng([P.SETS["eval"][0], j]), channel, np.ones(len(x), bool), codec_stream=False)
    return y.astype(np.float32), par


def trunk():
    import torch
    from vocal_analysis.device import DeviceConfig, setup_device
    d203 = P._d203()
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    channel = _channel()
    lo, hi = int(P.WIN[0] * 100), int(P.WIN[1] * 100)
    n = P.SETS["eval"][1]
    ids = D41._ids()
    CACHE.mkdir(parents=True, exist_ok=True)
    # the channel each clip heard (identical for every version), and a check against D-224's Haug on stationary
    chf = CACHE / "channel.json"
    if not chf.exists():
        rows = {}
        for j in ids:
            x = np.load(P.CACHE / "eval" / f"{j:05d}.npz")["audio"]
            _, par = _aug(x, j, channel)
            rows[j] = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in par.items()}
        chf.write_text(json.dumps(rows))
    for kind in D36.KINDS:
        out = CACHE / f"trunk_{kind}.npz"
        if out.exists():
            continue
        R = {}
        for tk in D41.TRUNKS:
            m = d203.V31(P.CKPT[tk], dev)
            t0 = time.time()
            h = np.full((n, 128), np.nan, np.float32)
            for j in ids:
                x, _, _ = D36._clip(kind, j)
                xa, _ = _aug(x, j, channel)
                r = m.file(xa)
                ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
                ok[:lo] = False
                ok[hi:] = False
                if ok.any():
                    h[j] = r["h"][ok].mean(0)
            if kind == D36.KINDS[0]:  # the pass reproduces D-224's Haug on a few stationary clips
                z24 = np.load(ROOT / "cache/d224/feat_eval.npz")[f"Haug_{tk}"]
                diffs = []
                for j in ids[:8]:
                    xa, _ = _aug(np.load(P.CACHE / "eval" / f"{j:05d}.npz")["audio"], j, channel)
                    r = m.file(xa)
                    ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
                    ok[:lo] = False
                    ok[hi:] = False
                    if ok.any():
                        diffs.append(float(np.max(np.abs(r["h"][ok].mean(0) - z24[j]))))
                print(f"check {tk}: max |h - D-224 Haug| over 8 stationary clips {max(diffs):.2e}", flush=True)
                R[f"check_{tk}"] = np.array(max(diffs))
            del m
            torch.cuda.empty_cache()
            print(f"{kind} {tk}: {int(np.isfinite(h[:, 0]).sum())} clips with frames ({time.time() - t0:.0f} s)", flush=True)
            R[f"h_{tk}"] = h
        np.savez(out, **R)


def _states():
    ids = D41._ids()
    z24 = np.load(ROOT / "cache/d224/feat_eval.npz")
    S = {("stationary", tk): z24[f"Haug_{tk}"][ids] for tk in D41.TRUNKS}
    for kind in D36.KINDS:
        z = np.load(CACHE / f"trunk_{kind}.npz")
        for tk in D41.TRUNKS:
            S[(kind, tk)] = z[f"h_{tk}"][ids]
    return S


D41._states = _states


def report():
    """D-241's report (renamed d242), then D-241's figures beside it and a breakdown by channel component."""
    D41.report()
    for ext in ("txt", "json"):
        (REP / f"d241.{ext}").replace(REP / f"d242.{ext}")
    ids = D41._ids()
    S = [json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids]
    ch = json.loads((CACHE / "channel.json").read_text())
    C = [ch[str(i)] for i in ids]
    J = json.loads((REP / "d242.json").read_text())
    L = ["", "Beside D-241 (unaugmented), PT median: augmented (D-241)"]
    for tk in D41.TRUNKS:
        L.append(f"  {tk}: " + "; ".join(f"{v} {J['arms'][f'{v}|{tk}_PT']['all'][0]:.2f} ({D241_PT[tk][v]:.2f})"
                                         for v in D41.VERSIONS))
    groups = {"clean (no channel)": lambda c: bool(c.get("clean")), "reverb": lambda c: "t60_s" in c,
              "noise": lambda c: any(k.startswith(("snr", "noise")) for k in c), "high-pass": lambda c: "highpass_hz" in c,
              "high-pass >= 150 Hz": lambda c: c.get("highpass_hz", 0) >= 150, "low-pass": lambda c: "lowpass_hz" in c,
              "eq": lambda c: any(k.startswith("eq") for k in c), "codec": lambda c: any(k.startswith("codec") for k in c),
              "phone": lambda c: any(k.startswith("phone") for k in c), "clip": lambda c: any(k.startswith("clip") for k in c)}
    L.append("\nPT misfit (median) with / without each channel component, drift and stationary, per trunk (n with):")
    for name, fn in groups.items():
        fired = np.array([fn(c) for c in C])
        if fired.all() or not fired.any():
            continue
        parts = []
        for tk in D41.TRUNKS:
            for v in ("drift", "stationary"):
                m = np.array([r[v][f"{tk}_PT"]["all"] if r[v].get(f"{tk}_PT") else np.nan for r in S])
                parts.append(f"{tk} {v} {np.nanmedian(m[fired]):.2f} / {np.nanmedian(m[~fired]):.2f}")
        L.append(f"  {name} ({int(fired.sum())}): " + "; ".join(parts))
    J["channel_keys"] = sorted({k for c in C for k in c})
    (REP / "d242.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    txt = (REP / "d242.txt").read_text(encoding="utf-8").replace("D-241:", "D-242 (teacher v3's channel on the trunk's input; D-241's design):", 1).replace("on clip-mean h, unaugmented)", "on clip-mean h, with teacher v3's channel)", 1)
    (REP / "d242.txt").write_text(txt + "\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"trunk": trunk, "score": D41.score, "report": report}[sys.argv[1]]()
