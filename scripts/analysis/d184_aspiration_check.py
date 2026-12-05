r"""Exploratory check after D-184 (no model, nothing decided; considering.md, *Aspiration and D-170's measures*): how much
of KL's murmur-against-vowel level and bands on D-170's measure comes from the aspiration, and how far a flow-following
aspiration could move them.

    python d184_aspiration_check.py render     (CPU: D-170's held-out KL clips again, components kept, into cache/d184)
    python d184_aspiration_check.py bc         (CPU: the Re-gated noise's murmur/vowel power from D-184's 0.12 mm glottis)
    python d184_aspiration_check.py measure OUT_DIR

Variants of the same clips, all scaled by the clip's own gain (as KL sets do), measured by D-177's `measure170`
(D-170's level and four bands, murmur minus vowel, per place; frames as D-176):
- `as_is`: the clip as rendered (checked against D-170's cache);
- `voiced`: the aspiration removed throughout;
- `mur0`: the aspiration removed in closure frames only (the most a flow-following aspiration could do);
- `kl_flow`: the aspiration scaled per frame by (U_rms / U_rms,vowel)^2, from KL's own glottal flow (Re-gated noise
  grows about as U^2 well above the threshold), the clip's open voiced frames as the reference;
- `bc_flow`: the aspiration in closure frames scaled by the Re-gated noise's murmur/vowel amplitude ratio per place, from
  D-180's three-mass glottis with D-184's 0.12 mm gap (D-182's utterance, D-183's settings).
Changes between closure and open frames are ramped over one frame (10 ms).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

CACHE = Path("cache/d184")
SPLIT, N_CLIPS, SEED = "val", 120, 1702
PLACES = ("m", "n", "ng")
HOP = 160
RE_C = 1200.0


def _mods():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d170_murmur_probe as d70
    import d177_level as d7

    return d70, d7


def _clip(i):
    from dataclasses import replace

    from voice_analyser_synth.synth import kl, kl_set

    got = {}
    orig = kl.render

    def spy(*a, **k):
        r = orig(*a, **k)
        if k.get("flow") is None and "ug" not in got:
            got["ug"] = r["ug"]
        return r

    kl_set.kl.render = spy
    try:
        place = PLACES[i % 3]
        cfg = replace(kl_set.KLSetConfig(), p_murmur_target=0.5, murmur_places=(place,))
        c = kl_set.generate(i, cfg, seed=SEED, keep_components=True)
    finally:
        kl_set.kl.render = orig
    comp = c.components
    g = c.meta["gain"]
    asp = comp.get("aspiration", np.zeros_like(comp["total"])) * g
    L = c.labels
    n = len(L["t"])
    return dict(total=(comp["total"] * g).astype(np.float32), asp=asp.astype(np.float32),
                ug=np.asarray(got["ug"], np.float32)[:len(asp)], voiced=L["voiced"].astype(bool),
                closure=L.get("closure", np.zeros(n, bool)).astype(bool), port=np.asarray(L.get("port_cm2", np.zeros(n)), np.float32),
                place=PLACES.index(place), hnr=float(c.meta["hnr_db"] or np.nan))


def render():
    from concurrent.futures import ProcessPoolExecutor

    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "kl_val_components.npz"
    if out.exists():
        return
    with ProcessPoolExecutor(int(os.environ.get("D184_WORKERS", "8"))) as ex:
        res = list(ex.map(_clip, range(N_CLIPS), chunksize=2))
    np.savez(out, **{k: np.concatenate([r[k] for r in res]) for k in ("total", "asp", "ug", "voiced", "closure", "port")},
             a_off=np.cumsum([0] + [len(r["total"]) for r in res]), f_off=np.cumsum([0] + [len(r["voiced"]) for r in res]),
             place=np.array([r["place"] for r in res]), hnr=np.array([r["hnr"] for r in res]))
    print("rendered", N_CLIPS, flush=True)


def bc():
    """Per place, the Re-gated noise's murmur/vowel RMS ratio in D-184's 0.12 mm arm (Re ~ 2|U| / (L nu))."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d184_gap as g
    from voice_analyser_synth.synth import bodycover as bc

    arm = json.loads(Path("reports/analysis/d184/d184_arm_0.12_0.json").read_text(encoding="utf-8"))
    nu = bc.MU / bc.RHO
    ratios = {p: [] for p in PLACES}
    for r in arm["rows"]:
        if not r["oscillates"]:
            continue
        L = bc.rules(r["a_ct"], r["a_ta"], g.A_LC).L
        for p in PLACES:
            if not r["places"].get(p, {}).get("usable"):
                continue
            u = g._utt(p, r["p_kpa"], r["a_ct"], r["a_ta"], 0.12, False)["ug_internal"]
            re = 2.0 * np.abs(u) / (L * nu)
            amp = np.where(re > RE_C, re * re - RE_C * RE_C, 0.0)
            fs = g.FS_IN
            v, m = amp[int(0.1 * fs):int(0.25 * fs)], amp[int(0.40 * fs):int(0.55 * fs)]
            ratios[p].append(float(np.sqrt(np.mean(m ** 2) / np.mean(v ** 2))))
    out = {p: dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)), n=len(v))
           for p, v in ratios.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "bc_ratio.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out, flush=True)


def _ramp(mask_frames: np.ndarray, n_samples: int) -> np.ndarray:
    """A per-frame 0/1 mask as a per-sample curve, linear over one frame at each change."""
    x = np.interp(np.arange(n_samples) / HOP, np.arange(len(mask_frames)) + 0.5, mask_frames.astype(float))
    return x


def measure(out: Path):
    d70, d7 = _mods()
    z = dict(np.load(CACHE / "kl_val_components.npz"))
    ref = np.load(d70.CACHE / "kl_val.npz")
    rel = float(np.max(np.abs(z["total"] - ref["audio"])) / np.max(np.abs(ref["audio"]))) if len(ref["audio"]) == len(z["total"]) else np.nan
    bcr = json.loads((CACHE / "bc_ratio.json").read_text(encoding="utf-8"))
    v = {k: np.empty_like(z["total"]) for k in ("voiced_only", "mur0", "kl_flow", "bc_flow")}
    flow_drop = {p: [] for p in PLACES}
    for c in range(len(z["a_off"]) - 1):
        a0, a1 = z["a_off"][c], z["a_off"][c + 1]
        f0, f1 = z["f_off"][c], z["f_off"][c + 1]
        tot, asp, ug = z["total"][a0:a1], z["asp"][a0:a1], z["ug"][a0:a1]
        cl, vo, port = z["closure"][f0:f1], z["voiced"][f0:f1], z["port"][f0:f1]
        n = a1 - a0
        p = PLACES[int(z["place"][c])]
        base = tot - asp
        m = _ramp(cl, n)
        v["voiced_only"][a0:a1] = base
        v["mur0"][a0:a1] = base + asp * (1.0 - m)
        nf = len(cl)
        rms = np.array([np.sqrt(np.mean(ug[k * HOP:(k + 1) * HOP] ** 2)) if (k + 1) * HOP <= n else np.nan for k in range(nf)])
        vow = vo & ~cl & (port <= 0.05) & np.isfinite(rms)
        rv = np.median(rms[vow]) if vow.any() else np.nan
        gf = np.nan_to_num((rms / rv) ** 2, nan=1.0) if np.isfinite(rv) and rv > 0 else np.ones(nf)
        mur = vo & cl & np.isfinite(rms)
        if mur.any() and np.isfinite(rv):
            flow_drop[p].append(float(np.median(rms[mur]) / rv))
        v["kl_flow"][a0:a1] = base + asp * np.interp(np.arange(n) / HOP, np.arange(nf) + 0.5, gf)
        r = bcr[p]["median"]
        v["bc_flow"][a0:a1] = base + asp * (1.0 - m + m * r)
    z.update(v)
    z["audio"] = z["total"]
    res = {"as_is": d7.measure170(z, "audio")}
    for k in v:
        res[k] = d7.measure170(z, k)
    lines = ["Exploratory check after D-184: D-170's level and bands (40-300 / 300-1000 / 1000-3000 / 3000-8000 Hz), murmur minus "
             f"vowel, on D-170's {N_CLIPS} held-out KL clips (seed {SEED}), with the aspiration varied",
             f"  re-render against D-170's cache: max difference {rel:.1e} of the peak; clip HNR {np.nanmin(z['hnr']):.1f}-"
             f"{np.nanmax(z['hnr']):.1f} dB (median {np.nanmedian(z['hnr']):.1f})",
             "  KL's own glottal flow, murmur RMS / vowel RMS (median over clips): " + ", ".join(
                 f"/{p}/ {np.median(x):.3f}" for p, x in flow_drop.items() if x),
             "  D-184's 0.12 mm glottis, Re-gated noise murmur / vowel RMS (median [IQR]): " + ", ".join(
                 f"/{p}/ {bcr[p]['median']:.2f} [{bcr[p]['q25']:.2f}-{bcr[p]['q75']:.2f}]" for p in PLACES),
             "  Common Voice Korean (D-176, pooled): level -5.1, bands +5.0 / -3.1 / -3.0 / -4.2"]
    for k, r in res.items():
        lines.append(f"  {k}:")
        for p in PLACES:
            lines.append(f"    /{p}/ level {r[p]['level']:+.2f}, bands " + " / ".join(f"{x:+.2f}" for x in r[p]["bands"]))
    pooled = {k: float(np.mean([r[p]["level"] for p in PLACES])) for k, r in res.items()}
    lines.append("  mean over places, level: " + ", ".join(f"{k} {x:+.2f}" for k, x in pooled.items()))
    print("\n".join(lines), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "aspiration_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "aspiration_check.json").write_text(json.dumps(dict(results=res, rel=rel, flow_drop={p: x for p, x in flow_drop.items()},
                                                               bc=bcr), indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "render":
        render()
    elif cmd == "bc":
        bc()
    elif cmd == "measure" and len(sys.argv) == 3:
        measure(Path(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
