r"""D-185: D-179's dose step sized by the three-mass glottis's own response to a closure. During a closure, KL's
glottal area is scaled by the folds' murmur/vowel peak-area ratio from D-184's 0.12 mm arm (M1), against A1 (D-170)
and D-179's S1. See decisions.md D-185.

    python d185_mech.py render                (CPU: M1 into cache/d185; label check against D-170; area check)
    python d185_mech.py features              (GPU, VA_DEVICE=cuda: trunk output on M1's KL clips)
    python d185_mech.py probe OUT_DIR         (CPU: probes and the two rules)

The change is patched into each render worker (voice-analyser-synth is unchanged): `interactive.glottal_area_track`'s
`area` becomes A(t) (1 - c(t) (1 - r_place)), c D-179's closure profile (the clip's closure label from D-170's cache,
interpolated to the 1 ms control points, a 21 ms moving average), interpolated to the area's samples. `pulse` (the
aspiration's modulation), `va` and every random draw are unchanged.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

CACHE = Path("cache/d185")
D170 = Path("cache/d170")
PLACES = ("m", "n", "ng")
DOSE = {"m": 0.506, "n": 0.835, "ng": 0.805}  # D-184's 0.12 mm arm, peak area murmur / vowel (medians)
MARGIN_YES, MARGIN_NOT = 0.10, 0.05
KEEP, LOSE = 0.05, 0.10
ARM = "M1"

_CLOSURE = None
_RATIO = None
_SEEN = []


def _mod(name):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import importlib

    return importlib.import_module(name)


def patch_source():
    from voice_analyser_synth.synth import interactive

    f0 = interactive.glottal_area_track
    if getattr(f0, "_d185", False):
        return
    prof = _mod("d179_source").profile

    def track(traj, *a, **k):
        out = f0(traj, *a, **k)
        if _CLOSURE is not None:
            c = prof(_CLOSURE, len(traj.rd))
            n = len(out["area"])
            cs = np.interp(np.arange(n) * 1000.0 / k.get("fs", 16000.0), np.arange(len(c)), c)
            a0 = out["area"].copy()
            out = dict(out, area=out["area"] * (1.0 - cs * (1.0 - _RATIO)))
            _SEEN.append((a0, cs, out["area"]))
        return out

    track._d185 = True
    interactive.glottal_area_track = track


def _clip(args):
    global _CLOSURE, _RATIO
    from dataclasses import replace

    split, i, check = args
    patch_source()
    from voice_analyser_synth.synth import kl_set

    d = _mod("d170_murmur_probe")
    z = np.load(D170 / f"kl_{split}.npz")
    _CLOSURE = z["closure"][z["f_off"][i]: z["f_off"][i + 1]]
    place = PLACES[i % 3]
    _RATIO = DOSE[place]
    _SEEN.clear()
    cfg = replace(kl_set.KLSetConfig(), p_murmur_target=0.5, murmur_places=(place,))
    c = kl_set.generate(i, cfg, seed=d.SEEDS[split], keep_components=check)
    _CLOSURE = None
    L = c.labels
    n = len(L["t"])
    closure = L.get("closure", np.zeros(n, bool)).astype(bool)
    port = np.asarray(L.get("port_cm2", np.zeros(n)), np.float32)
    area_check = None
    if check and _SEEN:
        a0, cs, a1 = _SEEN[0]  # a1: the area as handed to KL
        mid = (cs > 0.999) & (a0 > 1e-4)
        area_check = dict(n=int(mid.sum()), ratio=float(np.median(a1[mid] / a0[mid])) if mid.any() else float("nan"),
                          dose=DOSE[place], place=place)
    return (c.audio.astype(np.float32), L["voiced"].astype(bool), closure, port, PLACES.index(place), len(_SEEN), area_check)


def render():
    from concurrent.futures import ProcessPoolExecutor

    d = _mod("d170_murmur_probe")
    out_dir = CACHE / ARM
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, n in d.N_CLIPS.items():
        out = out_dir / f"kl_{split}.npz"
        if out.exists():
            continue
        with ProcessPoolExecutor(int(os.environ.get("D185_WORKERS", "8"))) as ex:
            res = list(ex.map(_clip, [(split, i, False) for i in range(n)], chunksize=2))
        if any(r[5] != 1 for r in res):
            print("the patch was not applied exactly once per clip", flush=True)
            sys.exit(1)
        np.savez(out, audio=np.concatenate([r[0] for r in res]), a_off=np.cumsum([0] + [len(r[0]) for r in res]),
                 voiced=np.concatenate([r[1] for r in res]), closure=np.concatenate([r[2] for r in res]),
                 port=np.concatenate([r[3] for r in res]), f_off=np.cumsum([0] + [len(r[1]) for r in res]),
                 place=np.array([r[4] for r in res]))
        print(f"render {ARM} {split}: {n} clips", flush=True)
    if not (out_dir / "cv_labels.json").exists():
        shutil.copy(D170 / "cv_labels.json", out_dir / "cv_labels.json")
    if not (check_labels() and check_area()):
        sys.exit(1)


def check_labels() -> bool:
    ok = True
    for split in ("train", "val"):
        a, b = np.load(D170 / f"kl_{split}.npz"), np.load(CACHE / ARM / f"kl_{split}.npz")
        for k in ("a_off", "f_off", "place", "voiced", "closure", "port"):
            same = a[k].shape == b[k].shape and bool(np.array_equal(a[k], b[k]))
            ok &= same
            print(f"label check {ARM} {split} {k}: {'identical' if same else 'DIFFERENT'}", flush=True)
    print("label check:", "passed" if ok else "FAILED", flush=True)
    return ok


def check_area() -> bool:
    """On the first five fitting clips with voiced closure frames, the area in mid-closure samples is r_place times the
    unpatched draw's (within 1 %). Clips with no voiced closure frame (an unvoiced clip: the area is zero) are skipped
    and listed."""
    ok, lines, done, i = True, [], 0, -1
    z = np.load(D170 / "kl_train.npz")
    while done < 5:
        i += 1
        a, b = z["f_off"][i], z["f_off"][i + 1]
        if not (z["closure"][a:b] & z["voiced"][a:b]).any():
            lines.append(f"area check clip {i}: skipped, no voiced closure frame")
            continue
        done += 1
        r = _clip(("train", i, True))[6]
        good = r is not None and r["n"] > 0 and abs(r["ratio"] / r["dose"] - 1.0) <= 0.01
        ok &= good
        lines.append(f"area check clip {i} (/{r['place'] if r else '?'}/): " + (
            f"{r['n']} mid-closure samples, ratio {r['ratio']:.4f} against {r['dose']}" if r else "no closure") +
            f" -> {'ok' if good else 'FAILED'}")
    print("\n".join(lines) + f"\narea check: {'passed' if ok else 'FAILED'}", flush=True)
    (CACHE / "area_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ok


def features():
    d = _mod("d176_bright")
    d.CACHE = CACHE / ARM
    d.features()


def probe(out_dir: Path):
    d0, d6, d7 = _mod("d170_murmur_probe"), _mod("d176_bright"), _mod("d177_level")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"A1": json.loads(Path("reports/analysis/d170/d170.json").read_text(encoding="utf-8")),
           "S1": json.loads(Path("reports/analysis/d179/d179_s1_probe.json").read_text(encoding="utf-8"))}
    js = out_dir / "d185_m1_probe.json"
    if not js.exists():
        d0.CACHE = CACHE / ARM
        tmp = out_dir / "_probe"
        d0.probe(tmp)
        (tmp / "d170.txt").replace(out_dir / "d185_m1_probe.txt")
        (tmp / "d170.json").replace(js)
        tmp.rmdir()
    res[ARM] = json.loads(js.read_text(encoding="utf-8"))
    M = d0.MODELS
    t = {a: [res[a][m]["trunk"]["transfer_auc"] for m in M] for a in res}
    dA = [x - y for x, y in zip(t[ARM], t["A1"])]
    vA = ("the mechanical source helps" if all(x >= MARGIN_YES for x in dA) else "it doesn't" if all(x < MARGIN_NOT for x in dA)
          else "unclear")
    dS = [x - y for x, y in zip(t[ARM], t["S1"])]
    vS = "it keeps S1's gain" if all(x >= -KEEP for x in dS) else "it loses it" if all(x <= -LOSE for x in dS) else "unclear"
    lines = ["D-185: transfer AUC (trunk, KL-fitted probe on Common Voice), per seed " + " / ".join(M),
             "Checks: labels identical to D-170's; area scaled by the dose in mid-closure (render step; cache/d185/area_check.txt)"]
    for a in ("A1", "S1", ARM):
        r = [res[a][m]["trunk"] for m in M]
        lines.append(f"  {a}: " + " / ".join(f"{x['transfer_auc']:.3f} [{x['transfer_ci'][0]:.3f}, {x['transfer_ci'][1]:.3f}]" for x in r)
                     + "; KL held-out " + " / ".join(f"{x['kl_auc']:.3f}" for x in r)
                     + "; input transfer " + " / ".join(f"{res[a][m]['input']['transfer_auc']:.3f}" for m in M))
    lines.append(f"M1 - A1: {', '.join(f'{x:+.3f}' for x in dA)} -> {vA}")
    lines.append(f"M1 - S1: {', '.join(f'{x:+.3f}' for x in dS)} -> {vS}")
    q2 = "yes" if all(x >= 0.85 for x in t[ARM]) else "no" if all(x < 0.70 for x in t[ARM]) else "partly"
    lines.append(f"D-170's Q2 on M1 (reported): {q2}")
    ms = {}
    for a, path in (("A1", D170), ("S1", Path("cache/d179/S1")), (ARM, CACHE / ARM)):
        z = dict(np.load(path / "kl_train.npz"))
        ms[a] = dict(d170=d7.measure170(z), fujimura=d6.measure(z))
    for p in PLACES:
        lines.append(f"/{p}/ (fitting clips; reported): " + "; ".join(
            f"{a} level {ms[a]['d170'][p]['level']:+.1f} bands {np.round(ms[a]['d170'][p]['bands'], 1).tolist()} "
            f"Fujimura {np.round(ms[a]['fujimura'][p]['bands'], 1).tolist()}" for a in ms))
    print("\n".join(lines))
    (out_dir / "d185.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "d185.json").write_text(json.dumps(dict(transfer=t, m1_a1=dict(diff=dA, verdict=vA), m1_s1=dict(diff=dS, verdict=vS),
                                                       measures=ms, dose=DOSE), indent=1), encoding="utf-8")
    _mod("d178_dang").reverse(out_dir, (ARM,), CACHE, "d185")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "render":
        render()
    elif cmd == "features":
        features()
    elif cmd == "probe" and len(sys.argv) == 3:
        probe(Path(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
