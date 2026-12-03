r"""D-176: is the brightness what keeps KL's murmurs from looking like real ones to v3.1's trunk? Current KL (A1, D-170
as run) against the same clips with a fixed gain curve on murmur frames (A4) that sets Fujimura's band shape and keeps
D-170's level. A control only: the filter never goes into KL or a training pool. See decisions.md D-176.

    python d176_bright.py calib [render|fit]   (CPU: gains per place; `render` = 120 clips of seed 1703 (attempt 1),
                                                `fit` = D-170's fitting clips (amendment 1, attempt 2))
    python d176_bright.py filter     (CPU: D-170's cached clips filtered into cache/d176)
    python d176_bright.py gate       (CPU: A4's fitting clips against the targets; exits 1 on failure)
    python d176_bright.py features   (GPU, VA_DEVICE=cuda: trunk output on A4's KL clips; Common Voice reused)
    python d176_bright.py probe OUT_DIR
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

CACHE = Path("cache/d176")
D170 = Path("cache/d170")
CAL_SEED, N_CAL = 1703, 120
PLACES = ("m", "n", "ng")
TOP = {"m": 2300.0, "n": 3000.0, "ng": 3000.0}
TARGET = {"m": (4.05, -4.15, 0.65), "n": (4.3, -2.1, -2.0)}
TARGET["ng"] = tuple((a + b) / 2 for a, b in zip(TARGET["m"], TARGET["n"]))
EDGES = (300.0, 1000.0)
SMOOTH_OCT = 1 / 3
NFFT, HOP, FS = 1024, 160, 16000
PORT_VOWEL = 0.05
GATE_BAND_DB, GATE_LEVEL_DB = 1.0, 0.5
VQT_BANDS = ((40, 300), (300, 1000), (1000, 3000), (3000, 8000))


def _d170():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d170_murmur_probe as d

    return d


# ----------------------------------------------------------------------------- the filter


def gain_db(f: np.ndarray, g: tuple, const: float = 0.0) -> np.ndarray:
    """Piecewise constant in Fujimura's three bands, linear in log frequency over a third of an octave at 300 and
    1000 Hz; the lowest band's gain below 100 Hz, the top band's above TOP."""
    lf = np.log2(np.maximum(f, 1.0))
    out = np.full(len(f), float(g[0]))
    for k, e in enumerate(EDGES):
        w = np.clip((lf - np.log2(e)) / SMOOTH_OCT + 0.5, 0.0, 1.0)
        out += w * (g[k + 1] - g[k])
    return out + const


def apply(audio: np.ndarray, closure: np.ndarray, gdb: np.ndarray) -> np.ndarray:
    """STFT (1024 points, 10 ms hop) gain on closure frames, 20 ms linear ramps at each change; overlap-add."""
    from scipy.signal import istft, stft

    _, _, X = stft(audio, FS, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary="zeros", padded=True)
    n = X.shape[1]
    w = np.zeros(n)
    c = closure.astype(float)[:n]
    w[: len(c)] = c
    w = np.convolve(np.pad(w, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    X = X * 10 ** (gdb[:, None] * w[None, :] / 20)
    _, y = istft(X, FS, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary=True)
    y = y[: len(audio)]
    return np.pad(y, (0, len(audio) - len(y))).astype(np.float32)


def _fstft():
    return np.fft.rfftfreq(NFFT, 1 / FS)


# ----------------------------------------------------------------------------- measuring (VQT input, CPU)


def _vqt(audio: np.ndarray, n: int) -> np.ndarray:
    import torch

    from vocal_analysis.features.vqt import TorchVQT

    vq = _vqt.vq = getattr(_vqt, "vq", None) or TorchVQT(torch.device("cpu"))
    with torch.inference_mode():
        return vq.log_power(torch.from_numpy(np.ascontiguousarray(audio, np.float32))[None], n)[0].numpy().T


def measure(z: dict, audio_key: str = "audio") -> dict:
    """Per place: Fujimura's bands (mean murmur dB spectrum minus mean vowel, on the VQT bins) and D-170's level
    (median frame-mean dB, murmur minus vowel). Murmurs: D-170's closed frames; vowels: its open voiced frames with
    port <= 0.05 cm^2."""
    import fujimura_check as fc
    from vocal_analysis.features.vqt import bin_frequencies

    d = _d170()
    f = bin_frequencies()
    fr = _frames_mask(z, d.EDGE)
    acc = {p: dict(mur=[], vow=[]) for p in PLACES}
    for c in range(len(z["a_off"]) - 1):
        a, b = z["f_off"][c], z["f_off"][c + 1]
        V = _vqt(z[audio_key][z["a_off"][c]: z["a_off"][c + 1]], b - a)
        use = fr[a:b]
        cl = z["closure"][a:b]
        vow = use & ~cl & (z["port"][a:b] <= PORT_VOWEL)
        mur = use & cl
        p = PLACES[int(z["place"][c])]
        acc[p]["mur"].append(V[mur]), acc[p]["vow"].append(V[vow])
    out = {}
    for p in PLACES:
        M, W = np.concatenate(acc[p]["mur"]), np.concatenate(acc[p]["vow"])
        diff = M.mean(0) - W.mean(0)
        out[p] = dict(bands=[float(x) for x in fc.bands(diff, f, TOP[p])],
                      level=float(np.median(M.mean(1)) - np.median(W.mean(1))), n_mur=int(len(M)), n_vow=int(len(W)))
    return out


def _frames_mask(z: dict, edge: int) -> np.ndarray:
    n = len(z["voiced"])
    cl = z["closure"]
    e = np.zeros(n, bool)
    for c in range(len(z["f_off"]) - 1):
        a, b = z["f_off"][c], z["f_off"][c + 1]
        for k in np.flatnonzero(np.diff(cl[a:b].astype(int)) != 0):
            e[a + max(0, k - edge + 1): a + min(b - a, k + edge + 1)] = True
    return z["voiced"] & ~e


def _filter_all(z: dict, gains: dict) -> np.ndarray:
    fs = _fstft()
    curves = {p: gain_db(fs, gains[p]["g"], gains[p].get("const", 0.0)) for p in gains}
    out = np.empty_like(z["audio"])
    for c in range(len(z["a_off"]) - 1):
        a, b = z["a_off"][c], z["a_off"][c + 1]
        fa, fb = z["f_off"][c], z["f_off"][c + 1]
        out[a:b] = apply(z["audio"][a:b], z["closure"][fa:fb], curves[PLACES[int(z["place"][c])]])
    return out


# ----------------------------------------------------------------------------- steps


def _cal_clip(i):
    from dataclasses import replace

    from voice_analyser_synth.synth import kl_set

    d = _d170()
    place = PLACES[i % 3]
    cfg = replace(kl_set.KLSetConfig(), p_murmur_target=0.5, murmur_places=(place,))
    c = kl_set.generate(i, cfg, seed=CAL_SEED)
    L = c.labels
    n = len(L["t"])
    return (c.audio.astype(np.float32), L["voiced"].astype(bool), L.get("closure", np.zeros(n, bool)).astype(bool),
            np.asarray(L.get("port_cm2", np.zeros(n)), np.float32), d.PLACES.index(place))


def calib(source: str = "render"):
    """Gains per place. `render`: a separate render (seed 1703; attempt 1). `fit`: D-170's 360 fitting clips
    (amendment 1, attempt 2)."""
    from concurrent.futures import ProcessPoolExecutor

    CACHE.mkdir(parents=True, exist_ok=True)
    cal = CACHE / "cal.npz" if source == "render" else D170 / "kl_train.npz"
    if not cal.exists():
        with ProcessPoolExecutor(int(os.environ.get("D176_WORKERS", "16"))) as ex:
            res = list(ex.map(_cal_clip, range(N_CAL), chunksize=2))
        np.savez(cal, audio=np.concatenate([r[0] for r in res]), a_off=np.cumsum([0] + [len(r[0]) for r in res]),
                 voiced=np.concatenate([r[1] for r in res]), closure=np.concatenate([r[2] for r in res]),
                 port=np.concatenate([r[3] for r in res]), f_off=np.cumsum([0] + [len(r[1]) for r in res]),
                 place=np.array([r[4] for r in res]))
        print(f"calibration render: {N_CAL} clips", flush=True)
    out = CACHE / "gains.json"
    if out.exists():
        return
    z = dict(np.load(cal))
    m0 = measure(z)
    log = {"m0": m0}
    g1 = {p: dict(g=[t - m for t, m in zip(TARGET[p], m0[p]["bands"])]) for p in PLACES}
    z["f1"] = _filter_all(z, g1)
    m1 = measure(z, "f1")
    g2 = {p: dict(g=[g + t - m for g, t, m in zip(g1[p]["g"], TARGET[p], m1[p]["bands"])]) for p in PLACES}
    z["f2"] = _filter_all(z, g2)
    m2 = measure(z, "f2")
    for p in PLACES:
        g2[p]["const"] = m0[p]["level"] - m2[p]["level"]
    z["f3"] = _filter_all(z, g2)
    m3 = measure(z, "f3")
    log.update(m1=m1, m2=m2, m3=m3, gains=g2, target=TARGET, source=source)
    out.write_text(json.dumps(log, indent=1), encoding="utf-8")
    for p in PLACES:
        print(f"/{p}/ target {TARGET[p]}; KL {m0[p]['bands']} level {m0[p]['level']:+.2f}; after one step {m1[p]['bands']}; "
              f"after refinement {m2[p]['bands']}; with level constant {m3[p]['bands']} level {m3[p]['level']:+.2f}; "
              f"gains {g2[p]}", flush=True)


def filter_clips():
    gains = json.loads((CACHE / "gains.json").read_text(encoding="utf-8"))["gains"]
    for split in ("train", "val"):
        out = CACHE / f"kl_{split}.npz"
        if out.exists():
            continue
        z = dict(np.load(D170 / f"kl_{split}.npz"))
        z["audio"] = _filter_all(z, gains)
        np.savez(out, **z)
        print(f"filtered {split}", flush=True)
    if not (CACHE / "cv_labels.json").exists():
        shutil.copy(D170 / "cv_labels.json", CACHE / "cv_labels.json")


def gate() -> bool:
    out = CACHE / "gate.json"
    a1 = measure(dict(np.load(D170 / "kl_train.npz")))
    a4 = measure(dict(np.load(CACHE / "kl_train.npz")))
    ok = True
    for p in PLACES:
        db = np.abs(np.array(a4[p]["bands"]) - np.array(TARGET[p]))
        dl = abs(a4[p]["level"] - a1[p]["level"])
        okp = bool(np.all(db <= GATE_BAND_DB) and dl <= GATE_LEVEL_DB)
        ok &= okp
        print(f"/{p}/ A1 {np.round(a1[p]['bands'], 2)} level {a1[p]['level']:+.2f} | A4 {np.round(a4[p]['bands'], 2)} "
              f"level {a4[p]['level']:+.2f} | target {np.round(TARGET[p], 2)} -> {'pass' if okp else 'FAIL'}", flush=True)
    # reported, deciding nothing: the held-out clips, filtered with the same gains but never used to fit them
    h1 = measure(dict(np.load(D170 / "kl_val.npz")))
    h4 = measure(dict(np.load(CACHE / "kl_val.npz")))
    for p in PLACES:
        print(f"  held-out /{p}/ A1 {np.round(h1[p]['bands'], 2)} level {h1[p]['level']:+.2f} | A4 {np.round(h4[p]['bands'], 2)} "
              f"level {h4[p]['level']:+.2f}", flush=True)
    out.write_text(json.dumps(dict(a1=a1, a4=a4, held_a1=h1, held_a4=h4, target=TARGET, passed=ok), indent=1), encoding="utf-8")
    print("gate:", "passed" if ok else "FAILED")
    return ok


def features():
    import torch

    from vocal_analysis.features.vqt import TorchVQT
    from vocal_analysis.models.infer import load_teacher

    d = _d170()
    dev = torch.device(os.environ.get("VA_DEVICE", "cpu"))
    vq = TorchVQT(dev)
    for name in d.MODELS:
        out = CACHE / f"feat_{name}.npz"
        if out.exists():
            continue
        model, _ = load_teacher(f"runs/{name}/ckpt_last.pt", dev)
        model.eval()
        got = {}
        model.enc.register_forward_hook(lambda m, i, o: got.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        keep_input = not (CACHE / "input.npz").exists()
        old = np.load(D170 / f"feat_{name}.npz")
        res = {k: old[k] for k in ("cv_h", "cv_vp")}
        inp = {}
        for split in d.N_CLIPS:
            z = np.load(CACHE / f"kl_{split}.npz")
            H, P, V = [], [], []
            for c in range(len(z["a_off"]) - 1):
                h, vp, v = d._frames(model, vq, z["audio"][z["a_off"][c]: z["a_off"][c + 1]], dev, got)
                m = z["f_off"][c + 1] - z["f_off"][c]
                t = min(m, len(h))
                pad = lambda a: np.concatenate([a[:t], np.full((m - t, *a.shape[1:]), np.nan, np.float32)])  # noqa: E731
                H.append(pad(h).astype(np.float16)), P.append(pad(vp)), V.append(pad(v).astype(np.float16))
            res[f"kl_{split}_h"], res[f"kl_{split}_vp"] = np.concatenate(H), np.concatenate(P)
            inp[f"kl_{split}_v"] = np.concatenate(V)
            print(f"{name} {split}: {len(H)} clips", flush=True)
        np.savez(out, **res)
        if keep_input:
            inp["cv_v"] = np.load(D170 / "input.npz")["cv_v"]
            np.savez(CACHE / "input.npz", **inp)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def probe(out_dir: Path):
    from vocal_analysis.features.vqt import bin_frequencies

    d = _d170()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_probe"
    d.CACHE = CACHE
    if not (out_dir / "d176_a4_probe.json").exists():
        d.probe(tmp)
        (tmp / "d170.txt").replace(out_dir / "d176_a4_probe.txt")
        (tmp / "d170.json").replace(out_dir / "d176_a4_probe.json")
        tmp.rmdir()
    a4 = json.loads((out_dir / "d176_a4_probe.json").read_text(encoding="utf-8"))
    a1 = json.loads(Path("reports/analysis/d170/d170.json").read_text(encoding="utf-8"))
    g = json.loads((CACHE / "gate.json").read_text(encoding="utf-8"))
    lines = ["D-176: A1 current KL (D-170 as run) against A4 (Fujimura's band shape on murmur frames, level kept)",
             "Gate (A4's fitting clips, Fujimura's bands on the VQT input; level re vowels):"]
    for p in PLACES:
        lines.append(f"  /{p}/ target {' '.join(f'{x:+.2f}' for x in TARGET[p])}; A1 {' '.join(f'{x:+.2f}' for x in g['a1'][p]['bands'])} "
                     f"(level {g['a1'][p]['level']:+.2f}); A4 {' '.join(f'{x:+.2f}' for x in g['a4'][p]['bands'])} (level {g['a4'][p]['level']:+.2f})")
    # reverse transfer and D-170's four VQT bands (post hoc measures, reported)
    tr_va = d._kl_frames("val")
    cv = json.loads((CACHE / "cv_labels.json").read_text(encoding="utf-8"))
    cls = np.concatenate([np.array(r["cls"], int) for r in cv])
    spk = np.concatenate([[r["speaker"]] * len(r["frames"]) for r in cv])
    inp4 = np.load(CACHE / "input.npz")
    diffs = {}
    for name in d.MODELS:
        t1, t4 = a1[name]["trunk"]["transfer_auc"], a4[name]["trunk"]["transfer_auc"]
        diffs[name] = t4 - t1
        F = np.load(CACHE / f"feat_{name}.npz")
        Xcv, Xva = F["cv_h"].astype(np.float32), F["kl_val_h"].astype(np.float32)
        ok = np.isfinite(Xcv).all(1) & (F["cv_vp"] > 0.5) & np.isin(cls, (0, 1))
        idx = np.sort(np.random.default_rng(5).choice(np.flatnonzero(ok), min(80000, int(ok.sum())), replace=False))
        m, _ = d._fit(Xcv[idx], (cls[idx] == 1).astype(int), spk[idx], Cs=(a4[name]["trunk"]["C"],))
        okv = tr_va["use"] & np.isfinite(Xva).all(1)
        rev = d._auc(tr_va["y"][okv], m.decision_function(Xva[okv]))
        r4, r1 = a4[name]["trunk"], a1[name]["trunk"]
        lines.append(f"== {name} (trunk): transfer AUC A1 {t1:.3f} [{r1['transfer_ci'][0]:.3f}, {r1['transfer_ci'][1]:.3f}] -> "
                     f"A4 {t4:.3f} [{r4['transfer_ci'][0]:.3f}, {r4['transfer_ci'][1]:.3f}], difference {t4 - t1:+.3f}")
        lines.append(f"   KL held-out AUC A1 {r1['kl_auc']:.3f} -> A4 {r4['kl_auc']:.3f}; input transfer A1 "
                     f"{a1[name]['input']['transfer_auc']:.3f} -> A4 {a4[name]['input']['transfer_auc']:.3f}; reverse transfer "
                     f"(CV probe on A4's held-out) {rev:.3f}; word-initial nasals above vowels {r1['initial_nasal_above_vowels']:.2f} -> "
                     f"{r4['initial_nasal_above_vowels']:.2f}")
    f = bin_frequencies()
    inp1 = np.load(D170 / "input.npz")
    vp = np.load(D170 / f"feat_{d.MODELS[1]}.npz")["cv_vp"]

    def bands(V):
        V = V.astype(np.float32)
        mean = V.mean(1)
        return mean, np.stack([V[:, (f >= lo) & (f < hi)].mean(1) - mean for lo, hi in VQT_BANDS], 1)

    okv = tr_va["use"]
    for tag, V, mur, vow in (("A1", inp1["kl_val_v"], okv & (tr_va["y"] == 1), okv & (tr_va["y"] == 0)),
                             ("A4", inp4["kl_val_v"], okv & (tr_va["y"] == 1), okv & (tr_va["y"] == 0))):
        lev, b = bands(V)
        lines.append(f"{tag} held-out, D-170's VQT bands ({' / '.join(f'{lo}-{hi}' for lo, hi in VQT_BANDS)} Hz): level "
                     f"{np.median(lev[mur]) - np.median(lev[vow]):+.1f} dB; " + " ".join(f"{x:+.1f}" for x in np.median(b[mur], 0) - np.median(b[vow], 0)))
    lev, b = bands(inp1["cv_v"])
    okc = np.isfinite(lev) & (vp > 0.5)
    lines.append(f"Real (Common Voice): level {np.median(lev[okc & (cls == 1)]) - np.median(lev[okc & (cls == 0)]):+.1f} dB; "
                 + " ".join(f"{x:+.1f}" for x in np.median(b[okc & (cls == 1)], 0) - np.median(b[okc & (cls == 0)], 0)))
    v = list(diffs.values())
    verdict = ("brightness matters" if all(x >= 0.10 for x in v) else "it doesn't" if all(x < 0.05 for x in v) else "unclear")
    t4s = [a4[n]["trunk"]["transfer_auc"] for n in d.MODELS]
    q2 = "yes" if all(a >= 0.85 for a in t4s) else "no" if all(a < 0.70 for a in t4s) else "partly"
    lines.append(f"Rule: A4 minus A1 transfer AUC {', '.join(f'{x:+.3f}' for x in v)} -> {verdict}; D-170's Q2 on A4 (reported): {q2}")
    print("\n".join(lines))
    (out_dir / "d176.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "d176.json").write_text(json.dumps(dict(gate=g, diffs=diffs, verdict=verdict, q2_a4=q2), indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "calib":
        calib(sys.argv[2] if len(sys.argv) > 2 else "render")
    elif cmd == "filter":
        filter_clips()
    elif cmd == "gate":
        sys.exit(0 if gate() else 1)
    elif cmd == "features":
        features()
    elif cmd == "probe":
        probe(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
