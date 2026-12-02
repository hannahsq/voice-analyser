r"""D-170: can v3.1's frozen trunk tell nasal murmur frames from vowel frames, on KL's synthetic murmurs (D-169) and on
real Korean speech (Common Voice 27.0 Korean, D-063's MFA alignment)? And do KL's murmurs look like real ones to it?

    python d170_murmur_probe.py render     (CPU: KL clips into cache/d170)
    python d170_murmur_probe.py cvlabels   (CPU: frame labels from the TextGrids)
    python d170_murmur_probe.py features   (GPU, VA_DEVICE=cuda: per-frame trunk output, voicing, VQT input)
    python d170_murmur_probe.py probe OUT_DIR

Features per frame (frame i at i x 10 ms, `infer.analyse`'s windows of 400 frames, each frame from its most central
window): the encoder's output (D-082's hook) and the VQT log power the model is given (the input baseline).
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

CACHE = Path("cache/d170")
CV_AUDIO = Path("C:/github/datasets/mfa_ko/cv27_ko")
CV_ALIGNED = Path("C:/github/datasets/mfa_ko/cv27_ko_aligned")
MODELS = ("d040_5b_s1_b20k", "d040_5b_s2_b20k")
PLACES = ("m", "n", "ng")
N_CLIPS = {"train": 360, "val": 120}
SEEDS = {"train": 1701, "val": 1702}
EDGE = 3  # KL frames within this many frames of a closure change are left out of both classes
NASALS = {"m": ("m", "mʲ", "mː", "mʲː"), "n": ("n", "nː", "ɲ"), "ng": ("ŋ",)}
VOWELS = ("ɐ", "i", "ʌ", "ɨ", "o", "u", "e", "ɛː", "ʌː", "oː", "iː", "uː", "eː", "ɨː")
MIN_SEG_S = 0.05
HOP_S = 0.01


# ----------------------------------------------------------------------------- render (CPU)


def _kl_clip(args):
    from dataclasses import replace

    from voice_analyser_synth.synth import kl_set

    split, i = args
    place = PLACES[i % 3]
    cfg = replace(kl_set.KLSetConfig(), p_murmur_target=0.5, murmur_places=(place,))
    c = kl_set.generate(i, cfg, seed=SEEDS[split])
    L = c.labels
    n = len(L["t"])
    closure = L.get("closure", np.zeros(n, bool))
    port = L.get("port_cm2", np.zeros(n))
    return c.audio.astype(np.float32), L["voiced"].astype(bool), closure.astype(bool), np.asarray(port, np.float32), PLACES.index(place)


def render():
    from concurrent.futures import ProcessPoolExecutor

    CACHE.mkdir(parents=True, exist_ok=True)
    for split, n in N_CLIPS.items():
        out = CACHE / f"kl_{split}.npz"
        if out.exists():
            continue
        with ProcessPoolExecutor(int(os.environ.get("D170_WORKERS", "12"))) as ex:
            res = list(ex.map(_kl_clip, [(split, i) for i in range(n)], chunksize=2))
        np.savez(out, audio=np.concatenate([r[0] for r in res]), a_off=np.cumsum([0] + [len(r[0]) for r in res]),
                 voiced=np.concatenate([r[1] for r in res]), closure=np.concatenate([r[2] for r in res]),
                 port=np.concatenate([r[3] for r in res]), f_off=np.cumsum([0] + [len(r[1]) for r in res]),
                 place=np.array([r[4] for r in res]))
        print(f"render {split}: {n} clips", flush=True)


# ----------------------------------------------------------------------------- Common Voice labels (CPU)


def _tiers(path: str) -> dict:
    t = open(path, encoding="utf-8").read()
    out = {}
    for name in ("words", "phones"):
        block = t[t.index(f'name = "{name}"'):]
        nxt = block.find("item [", 10)
        block = block if nxt < 0 else block[:nxt]
        out[name] = [(float(a), float(b), s) for a, b, s in
                     re.findall(r'xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "([^"]*)"', block)]
    return out


def cvlabels():
    """Per file: frame indices and classes. class 0 vowel, 1 nasal (not word-initial), 2 word-initial nasal; place
    (0 m, 1 n, 2 ng, -1 vowel); vowel next to a nasal; speaker."""
    out = CACHE / "cv_labels.json"
    if out.exists():
        return
    rows = []
    place_of = {p: k for k, ps in enumerate(NASALS.values()) for p in ps}
    for f in sorted(glob.glob(str(CV_ALIGNED / "*" / "*.TextGrid"))):
        spk = Path(f).parent.name
        tg = _tiers(f)
        starts = {round(a, 4) for a, _, w in tg["words"] if w}
        ph = tg["phones"]
        fr, cl, pl, adj = [], [], [], []
        for k, (a, b, p) in enumerate(ph):
            if b - a < MIN_SEG_S or (p not in place_of and p not in VOWELS):
                continue
            d = b - a
            idx = np.arange(int(np.ceil((a + 0.25 * d) / HOP_S)), int(np.floor((b - 0.25 * d) / HOP_S)) + 1)
            if p in place_of:
                c, q, nb = (2 if round(a, 4) in starts else 1), place_of[p], False
            else:
                prev = ph[k - 1][2] if k > 0 else ""
                nxt = ph[k + 1][2] if k + 1 < len(ph) else ""
                c, q, nb = 0, -1, (prev in place_of) or (nxt in place_of)
            fr += idx.tolist()
            cl += [c] * len(idx)
            pl += [q] * len(idx)
            adj += [nb] * len(idx)
        rows.append(dict(file=str(Path(f).relative_to(CV_ALIGNED).with_suffix("")), speaker=spk, frames=fr, cls=cl,
                         place=pl, adj=adj))
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows), encoding="utf-8")
    print(f"cv labels: {len(rows)} files, {sum(len(r['frames']) for r in rows)} frames", flush=True)


# ----------------------------------------------------------------------------- features (GPU)


def _frames(model, vq, audio, dev, got, window=400):
    """(trunk h, voiced_p, VQT input) per frame, as `infer.analyse` windows a file."""
    import torch

    from vocal_analysis.models.infer import decode_outputs

    HOP = 160
    n = len(audio) // HOP + 1

    def once(x, nf):
        with torch.inference_mode():
            lp = vq.log_power(torch.from_numpy(np.ascontiguousarray(x, np.float32))[None].to(dev), nf)
            out = model(lp)
        res = decode_outputs({k: v[0].float().cpu().numpy() for k, v in out.items()})
        return got["h"][0].float().cpu().numpy()[:nf], res["voiced_p"][:nf], lp[0].float().cpu().numpy().T[:nf]

    if n <= window:
        return once(audio, n)
    H = np.full((n, 0), np.nan)
    starts = list(range(0, n - window + 1, window // 2))
    if starts[-1] + window < n:
        starts.append(n - window)
    best = np.full(n, -np.inf)
    acc = None
    for st in starts:
        r = once(audio[st * HOP: (st + window - 1) * HOP + 1], window)
        if acc is None:
            acc = [np.full((n, *x.shape[1:]), np.nan, np.float32) for x in r]
        cen = -np.abs(np.arange(window) - (window - 1) / 2)
        take = cen > best[st: st + window]
        for a, x in zip(acc, r):
            a[st: st + window][take] = x[take]
        best[st: st + window][take] = cen[take]
    del H
    return tuple(acc)


def _load_cv(rel: str) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(str(CV_AUDIO / f"{rel}.wav"), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype(np.float32)
    return 0.5 * x / (np.abs(x).max() + 1e-9)


def features():
    import torch

    from vocal_analysis.features.vqt import TorchVQT
    from vocal_analysis.models.infer import load_teacher

    dev = torch.device(os.environ.get("VA_DEVICE", "cpu"))
    vq = TorchVQT(dev)
    cv = json.loads((CACHE / "cv_labels.json").read_text(encoding="utf-8"))
    for name in MODELS:
        out = CACHE / f"feat_{name}.npz"
        if out.exists():
            continue
        model, _ = load_teacher(f"runs/{name}/ckpt_last.pt", dev)
        model.eval()
        got = {}
        model.enc.register_forward_hook(lambda m, i, o: got.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        keep_input = not (CACHE / "input.npz").exists()
        res, inp = {}, {}
        for split in N_CLIPS:
            z = np.load(CACHE / f"kl_{split}.npz")
            H, P, V = [], [], []
            for c in range(len(z["a_off"]) - 1):
                h, vp, v = _frames(model, vq, z["audio"][z["a_off"][c]: z["a_off"][c + 1]], dev, got)
                m = z["f_off"][c + 1] - z["f_off"][c]
                t = min(m, len(h))
                pad = lambda a: np.concatenate([a[:t], np.full((m - t, *a.shape[1:]), np.nan, np.float32)])  # noqa: E731
                H.append(pad(h).astype(np.float16)), P.append(pad(vp)), V.append(pad(v).astype(np.float16))
            res[f"kl_{split}_h"], res[f"kl_{split}_vp"] = np.concatenate(H), np.concatenate(P)
            inp[f"kl_{split}_v"] = np.concatenate(V)
            print(f"{name} {split}: {len(H)} clips", flush=True)
        H, P, V = [], [], []
        for r in cv:
            h, vp, v = _frames(model, vq, _load_cv(r["file"]), dev, got)
            fr = np.array(r["frames"], int)
            ok = fr < len(h)
            sel = np.where(ok, fr, 0)
            H.append(np.where(ok[:, None], h[sel], np.nan).astype(np.float16))
            P.append(np.where(ok, vp[sel], np.nan))
            V.append(np.where(ok[:, None], v[sel], np.nan).astype(np.float16))
        res["cv_h"], res["cv_vp"], inp["cv_v"] = np.concatenate(H), np.concatenate(P), np.concatenate(V)
        print(f"{name} cv: {len(cv)} files", flush=True)
        np.savez(out, **res)
        if keep_input:
            np.savez(CACHE / "input.npz", **inp)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- probes (CPU)


def _kl_frames(split: str):
    z = np.load(CACHE / f"kl_{split}.npz")
    n = len(z["voiced"])
    clip = np.repeat(np.arange(len(z["f_off"]) - 1), np.diff(z["f_off"]))
    cl = z["closure"]
    edge = np.zeros(n, bool)
    for c in range(len(z["f_off"]) - 1):
        a, b = z["f_off"][c], z["f_off"][c + 1]
        ch = np.flatnonzero(np.diff(cl[a:b].astype(int)) != 0)
        for k in ch:
            edge[a + max(0, k - EDGE + 1): a + min(b - a, k + EDGE + 1)] = True
    use = z["voiced"] & ~edge
    return dict(use=use, y=cl.astype(int), clip=clip, port=z["port"], place=z["place"][clip])


def _auc(y, s):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def _boot(y, s, g, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in ug}
    v = []
    for _ in range(n):
        pick = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        v.append(_auc(y[pick], s[pick]))
    return np.nanpercentile(v, [2.5, 97.5]).tolist()


def _fit(X, y, g, Cs=(1e-3, 1e-2, 1e-1, 1.0), seed=0, multi=False):
    """Standardise, pick C by grouped 5-fold CV (AUC, or balanced accuracy for several classes), refit."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))  # noqa: E731
    best, bc = -1, Cs[0]
    for C in (Cs if len(Cs) > 1 else ()):
        sc = []
        for tr, te in GroupKFold(5).split(X, y, g):
            m = mk(C).fit(X[tr], y[tr])
            sc.append(balanced_accuracy_score(y[te], m.predict(X[te])) if multi else _auc(y[te], m.decision_function(X[te])))
        if np.nanmean(sc) > best:
            best, bc = float(np.nanmean(sc)), C
    return mk(bc).fit(X, y), bc


def _sub(mask, k, seed):
    i = np.flatnonzero(mask)
    return i if len(i) <= k else np.sort(np.random.default_rng(seed).choice(i, k, replace=False))


def _oof(X, y, g, C=None):
    """Out-of-fold scores, speaker-grouped 5-fold, one C (picked once by grouped CV on all of them when None:
    a single regularisation constant, negligible optimism). -> (scores, C)"""
    from sklearn.model_selection import GroupKFold

    if C is None:
        _, C = _fit(X, y, g, Cs=(1e-2, 1e-1, 1.0))
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, g):
        m, _ = _fit(X[tr], y[tr], g[tr], Cs=(C,))
        s[te] = m.decision_function(X[te])
    return s, C


def probe(out_dir: Path):
    from sklearn.metrics import balanced_accuracy_score

    out_dir.mkdir(parents=True, exist_ok=True)
    tr, va = _kl_frames("train"), _kl_frames("val")
    cv = json.loads((CACHE / "cv_labels.json").read_text(encoding="utf-8"))
    cls = np.concatenate([np.array(r["cls"], int) for r in cv]) if cv else np.zeros(0, int)
    cplace = np.concatenate([np.array(r["place"], int) for r in cv])
    adj = np.concatenate([np.array(r["adj"], bool) for r in cv])
    spk = np.concatenate([[r["speaker"]] * len(r["frames"]) for r in cv])
    inp = np.load(CACHE / "input.npz")
    lines, res = [], {}
    for name in MODELS:
        F = np.load(CACHE / f"feat_{name}.npz")
        R = res[name] = {}
        lines.append(f"== {name}")
        for feat in ("trunk", "input"):
            Xtr = (F["kl_train_h"] if feat == "trunk" else inp["kl_train_v"]).astype(np.float32)
            Xva = (F["kl_val_h"] if feat == "trunk" else inp["kl_val_v"]).astype(np.float32)
            Xcv = (F["cv_h"] if feat == "trunk" else inp["cv_v"]).astype(np.float32)
            ok_tr = tr["use"] & np.isfinite(Xtr).all(1)
            ok_va = va["use"] & np.isfinite(Xva).all(1)
            itr = _sub(ok_tr, 60000, 0)
            m, C = _fit(Xtr[itr], tr["y"][itr], tr["clip"][itr])
            s_va = m.decision_function(Xva)
            y_va = va["y"]
            a1 = _auc(y_va[ok_va], s_va[ok_va])
            ci1 = _boot(y_va[ok_va], s_va[ok_va], va["clip"][ok_va])
            nul = []
            rng = np.random.default_rng(1)
            for _ in range(50):
                mm, _ = _fit(Xtr[itr], rng.permutation(tr["y"][itr]), tr["clip"][itr], Cs=(C,))
                nul.append(_auc(y_va[ok_va], mm.decision_function(Xva[ok_va])))
            nas = ok_va & (va["port"] > 0.05)
            a_nas = _auc(y_va[nas], s_va[nas])
            # place on closed frames
            ptr = _sub(ok_tr & (tr["y"] == 1), 30000, 2)
            mp, _ = _fit(Xtr[ptr], tr["place"][ptr], tr["clip"][ptr], multi=True)
            pva = ok_va & (y_va == 1)
            bacc = float(balanced_accuracy_score(va["place"][pva], mp.predict(Xva[pva])))
            # real speech: voiced (the model's voiced_p > 0.5) middle frames of vowels and non-initial nasals
            okcv = np.isfinite(Xcv).all(1) & (F["cv_vp"] > 0.5)
            sel = okcv & np.isin(cls, (0, 1))
            sel = np.flatnonzero(sel)
            vow = sel[cls[sel] == 0]
            nas_i = sel[cls[sel] == 1]
            vow = vow if len(vow) <= 40000 else np.sort(np.random.default_rng(3).choice(vow, 40000, replace=False))
            nas_i = nas_i if len(nas_i) <= 40000 else np.sort(np.random.default_rng(4).choice(nas_i, 40000, replace=False))
            sel = np.sort(np.r_[nas_i, vow])
            ycv = (cls[sel] == 1).astype(int)
            s_oof, Ccv = _oof(Xcv[sel], ycv, spk[sel])
            a2 = _auc(ycv, s_oof)
            ci2 = _boot(ycv, s_oof, spk[sel])
            nul2 = []
            for p in range(5):
                yp = np.random.default_rng(10 + p).permutation(ycv)
                nul2.append(_auc(yp, _oof(Xcv[sel], yp, spk[sel], Ccv)[0]))
            far = ~adj[sel] | (ycv == 1)
            a2_far = _auc(ycv[far], s_oof[far])
            mn = cls[sel] == 1
            mn = mn & np.isin(cplace[sel], (0, 1))
            a_mn = _auc((cplace[sel][mn] == 1).astype(int), _oof(Xcv[sel][mn], (cplace[sel][mn] == 1).astype(int), spk[sel][mn])[0])
            # transfer: the KL probe on real frames
            s_tr = m.decision_function(Xcv[sel])
            a3 = _auc(ycv, s_tr)
            ci3 = _boot(ycv, s_tr, spk[sel])
            ini = np.flatnonzero(okcv & (cls == 2))
            s_ini = m.decision_function(Xcv[ini]) if len(ini) else np.zeros(0)
            pct_ini = float(np.mean(s_ini[:, None] > s_tr[ycv == 0][None, :2000])) if len(ini) else float("nan")
            R[feat] = dict(C=C, kl_auc=a1, kl_ci=ci1, kl_null95=float(np.percentile(nul, 95)), kl_vs_nasalised=a_nas,
                           kl_place_bacc=bacc, cv_auc=a2, cv_ci=ci2, cv_null95=float(np.percentile(nul2, 95)),
                           cv_auc_not_adjacent=a2_far, cv_m_vs_n=a_mn, transfer_auc=a3, transfer_ci=ci3,
                           initial_nasal_above_vowels=pct_ini,
                           n=dict(kl_train=int(len(itr)), kl_val=int(ok_va.sum()), kl_val_closed=int((ok_va & (y_va == 1)).sum()),
                                  cv_nasal=int(ycv.sum()), cv_vowel=int(len(ycv) - ycv.sum()), cv_speakers=int(len(np.unique(spk[sel]))),
                                  cv_initial=int(len(ini))))
            r = R[feat]
            lines.append(f"  {feat:5s}: KL held-out AUC {a1:.3f} [{ci1[0]:.3f}, {ci1[1]:.3f}] (null 95th {r['kl_null95']:.3f}); "
                         f"murmur vs nasalised vowel {a_nas:.3f}; place balanced accuracy {bacc:.2f} (chance 0.33)")
            lines.append(f"         CV Korean AUC {a2:.3f} [{ci2[0]:.3f}, {ci2[1]:.3f}] (null 95th {r['cv_null95']:.3f}); "
                         f"vowels not next to a nasal {a2_far:.3f}; m vs n {a_mn:.3f}")
            lines.append(f"         transfer KL -> CV AUC {a3:.3f} [{ci3[0]:.3f}, {ci3[1]:.3f}]; word-initial nasals scored above "
                         f"vowels {pct_ini:.2f} of pairs; n {r['n']}")
            print("\n".join(lines[-3:]), flush=True)
    t = {k: [res[m]["trunk"][k] for m in MODELS] for k in ("kl_auc", "cv_auc", "transfer_auc")}
    q1 = ("yes" if all(c >= 0.90 for c in t["cv_auc"]) and all(k >= 0.95 for k in t["kl_auc"])
          else "no" if all(c < 0.75 for c in t["cv_auc"]) else "partly")
    q2 = ("yes" if all(a >= 0.85 for a in t["transfer_auc"]) else "no" if all(a < 0.70 for a in t["transfer_auc"])
          else "partly")
    lines.append(f"Q1 (the trunk tells murmur frames from vowels): {q1}; Q2 (KL's murmurs look like real ones to it): {q2}")
    print(lines[-1])
    (out_dir / "d170.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out_dir / "d170.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "render":
        render()
    elif cmd == "cvlabels":
        cvlabels()
    elif cmd == "features":
        features()
    elif cmd == "probe":
        probe(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
