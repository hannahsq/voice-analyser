r"""D-179: KL's source during a closure (Rd moved to RD_MAX on closure frames), on its own (S1 against A1; S5, band
levels held at A5's, against A5) and with D-178's nose as a 2 x 2 factor (DS1 against D1; DS5 against D5), with the
interaction on the d' scale. See decisions.md D-179.

    python d179_source.py render                  (CPU: S1 and DS1 into cache/d179; label check against D-170)
    python d179_source.py calib PRIVATE_DIR       (CPU: S5's and DS5's filters, D-178's D5 procedure; gate)
    python d179_source.py features                (GPU, VA_DEVICE=cuda: trunk output on the four arms' KL clips)
    python d179_source.py probe PRIVATE_DIR OUT_DIR   (CPU: probes, the rule, the interaction; no private values)

The source change is patched into each render worker (voice-analyser-synth is unchanged): `interactive.glottal_area_track`
gets Rd'(t) = Rd(t) + c(t) (RD_MAX - Rd(t)), c the clip's closure label (D-170's cached labels, which every arm shares:
D-178's check), interpolated from its 10 ms frames to the 1 ms control points and smoothed by a 21 ms moving average.
No random draw changes; the `rd` label stays as drawn.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

CACHE = Path("cache/d179")
D170 = Path("cache/d170")
D178 = Path("cache/d178")
PLACES = ("m", "n", "ng")
RENDERED = {"S1": False, "DS1": True}  # arm: with Dang's nose
FILTERED = {"S5": "S1", "DS5": "DS1"}
ARMS = ("S1", "S5", "DS1", "DS5")
MARGIN_MATTERS, MARGIN_NOT = 0.10, 0.05
I_MORE, I_ADD = 0.4, 0.2
RAMP = 21  # control points (1 ms) in the moving average
CAP_NEAR = 0.1

_CLOSURE = None  # the current clip's closure labels (10 ms frames), set per clip in the worker


def _here():
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def _mod(name):
    _here()
    import importlib

    return importlib.import_module(name)


def profile(closure: np.ndarray, n: int) -> np.ndarray:
    c = np.interp(np.arange(n), np.arange(len(closure)) * 10.0, closure.astype(float))
    h = RAMP // 2
    return np.convolve(np.pad(c, h, mode="edge"), np.ones(RAMP) / RAMP, mode="valid")


def patch_source():
    from dataclasses import replace

    from voice_analyser_synth.synth import interactive
    from voice_analyser_synth.synth.glottal import RD_MAX

    f0 = interactive.glottal_area_track
    if getattr(f0, "_d179", False):
        return

    def track(traj, *a, **k):
        if _CLOSURE is not None:
            c = profile(_CLOSURE, len(traj.rd))
            traj = replace(traj, rd=traj.rd + c * (RD_MAX - traj.rd))
        return f0(traj, *a, **k)

    track._d179 = True
    interactive.glottal_area_track = track  # kl_set calls it through the module


# ----------------------------------------------------------------------------- render (CPU)


def _clip(args):
    global _CLOSURE
    from dataclasses import replace

    split, i, dang = args
    if dang:
        _mod("d178_dang").patch()
    patch_source()
    from voice_analyser_synth.synth import kl_set
    from voice_analyser_synth.synth.glottal import RD_MAX

    d = _mod("d170_murmur_probe")
    z = np.load(D170 / f"kl_{split}.npz")
    _CLOSURE = z["closure"][z["f_off"][i]: z["f_off"][i + 1]]
    place = PLACES[i % 3]
    cfg = replace(kl_set.KLSetConfig(), p_murmur_target=0.5, murmur_places=(place,))
    c = kl_set.generate(i, cfg, seed=d.SEEDS[split])
    _CLOSURE = None
    L = c.labels
    n = len(L["t"])
    closure = L.get("closure", np.zeros(n, bool)).astype(bool)
    port = np.asarray(L.get("port_cm2", np.zeros(n)), np.float32)
    near = int(np.sum(closure & (L["rd"] >= RD_MAX - CAP_NEAR)))
    return c.audio.astype(np.float32), L["voiced"].astype(bool), closure, port, PLACES.index(place), near, int(closure.sum())


def render():
    from concurrent.futures import ProcessPoolExecutor

    d = _mod("d170_murmur_probe")
    for arm, dang in RENDERED.items():
        out_dir = CACHE / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        for split, n in d.N_CLIPS.items():
            out = out_dir / f"kl_{split}.npz"
            if out.exists():
                continue
            with ProcessPoolExecutor(int(os.environ.get("D179_WORKERS", "12"))) as ex:
                res = list(ex.map(_clip, [(split, i, dang) for i in range(n)], chunksize=2))
            np.savez(out, audio=np.concatenate([r[0] for r in res]), a_off=np.cumsum([0] + [len(r[0]) for r in res]),
                     voiced=np.concatenate([r[1] for r in res]), closure=np.concatenate([r[2] for r in res]),
                     port=np.concatenate([r[3] for r in res]), f_off=np.cumsum([0] + [len(r[1]) for r in res]),
                     place=np.array([r[4] for r in res]), near_cap=np.array([r[5] for r in res]),
                     n_closed=np.array([r[6] for r in res]))
            print(f"render {arm} {split}: {n} clips", flush=True)
    if not check_labels():
        sys.exit(1)


def check_labels() -> bool:
    ok = True
    for arm in RENDERED:
        for split in ("train", "val"):
            a, b = np.load(D170 / f"kl_{split}.npz"), np.load(CACHE / arm / f"kl_{split}.npz")
            for k in ("a_off", "f_off", "place", "voiced", "closure", "port"):
                same = a[k].shape == b[k].shape and bool(np.array_equal(a[k], b[k]))
                ok &= same
                print(f"label check {arm} {split} {k}: {'identical' if same else 'DIFFERENT'}", flush=True)
    print("label check:", "passed" if ok else "FAILED", flush=True)
    return ok


# ----------------------------------------------------------------------------- filters (CPU)


def calib(priv: Path):
    """D-178's D5 procedure per filtered arm: D-176's band-shape step (Fujimura's targets; one step, one refinement)
    on the source arm's fitting clips, then D-177's level step to the private target (one step, one refinement);
    filter both splits; gate (Fujimura's bands within 1 dB, the level within 0.5 dB, per place)."""
    import shutil

    d6, d7, d8 = _mod("d176_bright"), _mod("d177_level"), _mod("d178_dang")
    fs = d6._fstft()
    tgt = json.loads((priv / "target.json").read_text(encoding="utf-8"))["target"]
    gains, gates = {}, {}
    for arm, src_arm in FILTERED.items():
        src = CACHE / src_arm
        z = dict(np.load(src / "kl_train.npz"))
        m0 = d6.measure(z)
        g = {p: dict(g=[t - m for t, m in zip(d6.TARGET[p], m0[p]["bands"])], const=0.0) for p in PLACES}
        z["f"] = d6._filter_all(z, g)
        m1 = d6.measure(z, "f")
        g = {p: dict(g=[gg + t - m for gg, t, m in zip(g[p]["g"], d6.TARGET[p], m1[p]["bands"])], const=0.0) for p in PLACES}
        for step in range(2):
            z["f"] = d7.filter_all(z, {p: d6.gain_db(fs, g[p]["g"], g[p]["const"]) for p in PLACES})
            m = d7.measure170(z, "f")
            for p in PLACES:
                g[p]["const"] += tgt[p]["level"] - m[p]["level"]
        gains[arm] = g
        out = CACHE / arm
        out.mkdir(parents=True, exist_ok=True)
        curves = {p: d6.gain_db(fs, g[p]["g"], g[p]["const"]) for p in PLACES}
        for split in ("train", "val"):
            zz = dict(np.load(src / f"kl_{split}.npz"))
            zz["audio"] = d7.filter_all(zz, curves)
            np.savez(out / f"kl_{split}.npz", **zz)
            if split == "train":
                m170, mf = d7.measure170(zz), d6.measure(zz)
        ok = {}
        for p in PLACES:
            lev_ok = abs(m170[p]["level"] - tgt[p]["level"]) <= d8.GATE_LEVEL
            band_ok = bool(np.all(np.abs(np.array(mf[p]["bands"]) - np.array(d6.TARGET[p])) <= d8.GATE_BAND))
            ok[p] = bool(lev_ok and band_ok)
        gates[arm] = dict(passed=all(ok.values()), per_place=ok, m170=m170, fujimura=mf)
        print(f"{arm}: gate {'passed' if gates[arm]['passed'] else 'FAILED'} " + " ".join(f"/{p}/ {'ok' if v else 'fail'}" for p, v in ok.items()), flush=True)
    for arm in ARMS:
        if not (CACHE / arm / "cv_labels.json").exists():
            shutil.copy(D170 / "cv_labels.json", CACHE / arm / "cv_labels.json")
    (priv / "d179_gains.json").write_text(json.dumps(gains, indent=1), encoding="utf-8")
    (priv / "d179_gate.json").write_text(json.dumps(gates, indent=1), encoding="utf-8")
    if not all(g["passed"] for g in gates.values()):
        sys.exit(1)


# ----------------------------------------------------------------------------- GPU and probes


def features():
    d = _mod("d176_bright")
    for arm in ARMS:
        d.CACHE = CACHE / arm
        d.features()


def _dprime(auc: float) -> float:
    from scipy.stats import norm

    return float(np.sqrt(2.0) * norm.ppf(auc))


def probe(priv: Path, out_dir: Path):
    d0, d6, d7 = _mod("d170_murmur_probe"), _mod("d176_bright"), _mod("d177_level")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"A1": json.loads(Path("reports/analysis/d170/d170.json").read_text(encoding="utf-8")),
           "A5": json.loads(Path("reports/analysis/d177/d177_a5_probe.json").read_text(encoding="utf-8")),
           "D1": json.loads(Path("reports/analysis/d178/d178_d1_probe.json").read_text(encoding="utf-8")),
           "D5": json.loads(Path("reports/analysis/d178/d178_d5_probe.json").read_text(encoding="utf-8"))}
    for arm in ARMS:
        js = out_dir / f"d179_{arm.lower()}_probe.json"
        if not js.exists():
            d0.CACHE = CACHE / arm
            tmp = out_dir / "_probe"
            d0.probe(tmp)
            (tmp / "d170.txt").replace(out_dir / f"d179_{arm.lower()}_probe.txt")
            (tmp / "d170.json").replace(js)
            tmp.rmdir()
        res[arm] = json.loads(js.read_text(encoding="utf-8"))
    gate = json.loads((priv / "d179_gate.json").read_text(encoding="utf-8"))
    M = d0.MODELS
    t = {a: [res[a][m]["trunk"]["transfer_auc"] for m in M] for a in res}

    def rule(new, old, yes):
        dv = [x - y for x, y in zip(t[new], t[old])]
        v = yes if all(x >= MARGIN_MATTERS for x in dv) else "it doesn't" if all(x < MARGIN_NOT for x in dv) else "unclear"
        return dict(diff=dv, verdict=v)

    verdicts = {"S1-A1": rule("S1", "A1", "the closure source helps"),
                "S5-A5": rule("S5", "A5", "the source matters inside the bands"),
                "DS1-D1": rule("DS1", "D1", "the closure source helps"),
                "DS5-D5": rule("DS5", "D5", "the source matters inside the bands")}
    inter = {}
    for tag, (a, dd, s, ds) in (("unfiltered", ("A1", "D1", "S1", "DS1")), ("filtered", ("A5", "D5", "S5", "DS5"))):
        I = [_dprime(t[ds][k]) - _dprime(t[dd][k]) - _dprime(t[s][k]) + _dprime(t[a][k]) for k in range(len(M))]
        v = ("more than additive" if all(x >= I_MORE for x in I) else "less than additive" if all(x <= -I_MORE for x in I)
             else "additive" if all(abs(x) < I_ADD for x in I) else "unclear")
        inter[tag] = dict(I=I, verdict=v)
    lines = ["D-179: transfer AUC (trunk, KL-fitted probe on Common Voice), per seed " + " / ".join(M),
             "Label check: passed (render step); gates (fitting clips; values private): "
             + ", ".join(f"{a} {'passed' if gate[a]['passed'] else 'FAILED'}" for a in FILTERED)]
    for a in ("A1", "D1", "S1", "DS1", "A5", "D5", "S5", "DS5"):
        r = [res[a][m]["trunk"] for m in M]
        lines.append(f"  {a}: " + " / ".join(f"{x['transfer_auc']:.3f} [{x['transfer_ci'][0]:.3f}, {x['transfer_ci'][1]:.3f}]" for x in r)
                     + "; d' " + " / ".join(f"{_dprime(x['transfer_auc']):+.2f}" for x in r)
                     + "; KL held-out " + " / ".join(f"{x['kl_auc']:.3f}" for x in r)
                     + "; input transfer " + " / ".join(f"{res[a][m]['input']['transfer_auc']:.3f}" for m in M))
    for k, v in verdicts.items():
        lines.append(f"{k}: {', '.join(f'{x:+.3f}' for x in v['diff'])} -> {v['verdict']}")
    for k, v in inter.items():
        lines.append(f"Interaction ({k}, d'): {', '.join(f'{x:+.2f}' for x in v['I'])} -> {v['verdict']}")
    for a in ARMS:
        q2 = "yes" if all(x >= 0.85 for x in t[a]) else "no" if all(x < 0.70 for x in t[a]) else "partly"
        lines.append(f"D-170's Q2 on {a} (reported): {q2}; {a} - A1: " + ", ".join(f"{x - y:+.3f}" for x, y in zip(t[a], t['A1'])))
    ms = {}
    for a, path in (("A1", D170), ("D1", D178 / "D1"), ("S1", CACHE / "S1"), ("DS1", CACHE / "DS1")):
        z = dict(np.load(path / "kl_train.npz"))
        ms[a] = dict(d170=d7.measure170(z), fujimura=d6.measure(z))
    for p in PLACES:
        lines.append(f"/{p}/ (fitting clips; reported): " + "; ".join(
            f"{a} level {ms[a]['d170'][p]['level']:+.1f} bands {np.round(ms[a]['d170'][p]['bands'], 1).tolist()} "
            f"Fujimura {np.round(ms[a]['fujimura'][p]['bands'], 1).tolist()}" for a in ms))
    z = np.load(CACHE / "S1" / "kl_train.npz")
    share = float(z["near_cap"].sum() / max(1, z["n_closed"].sum()))
    lines.append(f"Closure frames whose drawn Rd was already within {CAP_NEAR} of RD_MAX (S1 fitting clips): {share:.3f}")
    print("\n".join(lines))
    (out_dir / "d179.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "d179.json").write_text(json.dumps(dict(transfer=t, verdicts=verdicts, interaction=inter,
                                                       gate={a: gate[a]["passed"] for a in FILTERED}, measures=ms,
                                                       near_cap_share=share), indent=1), encoding="utf-8")
    _mod("d178_dang").reverse(out_dir, ARMS, CACHE, "d179")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "render":
        render()
    elif cmd == "calib":
        calib(Path(sys.argv[2]))
    elif cmd == "features":
        features()
    elif cmd == "probe":
        probe(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        print(__doc__)
        sys.exit(2)
