r"""D-196 stage 1: realness discriminators on Parakeet TDT 0.6B v3's encoder (layers 0-5 concatenated) in place of
teacher v3's, everything else as D-186's D_h refit; plus VocalSet as a third real corpus (amendment 1). See
decisions.md D-196 (and its amendment 5 for the choices below).

    python d196_parakeet_realness.py real OUT       (GPU in short bursts: Zeroth test, speechocean762 adults, VocalSet)
    python d196_parakeet_realness.py negatives OUT  (GPU: D-045's train_v2 crops, the same clips and channel draws)
    python d196_parakeet_realness.py sets OUT       (GPU: every scored set, clean and channel, from its saved clips)
    python d196_parakeet_realness.py check-solver OUT   (GPU: the torch logistic regression against sklearn on D_h)
    python d196_parakeet_realness.py score OUT      (GPU in short bursts, then CPU: D_p, D_h, the flags, the reports)

Frames: Parakeet's are 80 ms (encoder frame j spans teacher frames 8j..8j+7). A frame counts if at least half of its
eight 10 ms frames are voiced and sonorant by teacher v3 (probabilities > 0.5, f0 > 0), D-045's rule for every source
(amendment 5); its f0 is their median. Up to 60 frames per clip or recording. Hidden states 0-6 are kept (fp16), so
every layer and combination is fitted from the cache.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FS = 16000
HOP = 160
SUB = 8  # 10 ms frames per Parakeet frame
DEPTH = 6  # hidden states 0 (subsampling output) .. 6
PER_FILE = 60
BUDGET = int(os.environ.get("D196_BUDGET", 20000))  # Parakeet frames per corpus and sex (D-045's per-class budget)
CHUNK = 30 * FS  # long recordings in exact 30 s pieces (375 Parakeet frames, 3000 teacher frames)
QUICK = os.environ.get("D196_QUICK") == "1"  # code check: a few items per source
SEED = 196
CHANNEL_SEED = 5059  # every scored set's channel draw: d059_realness.features' default_rng([5059, i])
VOCALSET = Path("data/vocalset")
VS_VAL = ("female2", "female8", "male3", "male5", "male10")  # VocalSet's own held-out singers
VS_SKIP = ("lip_trill", "inhaled")
D045_CACHE = Path("cache/d045")

# every scored set: (experiment, set) -> (cache dir, set name); the paired comparisons the flags test
SETS = {("D-059", s): ("cache/d059", s) for s in ("kl", "tube", "cascade")}
SETS.update({("D-186", s): ("cache/d186", s) for s in ("kl", "tube", "chimera")})
SETS.update({("D-187", "kl"): ("cache/d187", "kl")})
SETS.update({("D-188", s): ("cache/d188", s) for s in ("k_ros", "k_lf", "k_chi", "c_ros", "c_lf", "c_chi")})
SETS.update({("D-189", s): ("cache/d189", s) for s in ("a", "b")})
SETS.update({("D-190", s): ("cache/d190", s) for s in ("a", "b")})
SETS.update({("D-194", s): ("cache/d194", s) for s in ("a", "b", "c")})
SETS.update({("D-195", s): ("cache/d195", s) for s in ("a", "b", "c", "d")})
COMPARISONS = [("D-189", "b", "a"), ("D-190", "b", "a"), ("D-194", "b", "a"), ("D-195", "b", "a"), ("D-195", "c", "a")]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def d045():
    spec = importlib.util.spec_from_file_location("d045", HERE / "d045_discriminator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- features

class Feat:
    """teacher v3 (voicing, sonorance, f0; and h for D_h on VocalSet) and Parakeet's hidden states 0-6, per file."""

    def __init__(self):
        import torch
        sys.path.insert(0, str(HERE.parent / "parakeet"))
        import load as pk

        from vocal_analysis.device import DeviceConfig, setup_device
        self.torch = torch
        self.dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
        self.D = d045()
        self.T = self.D.Trunk(self.dev)
        self.fe = pk.feature_extractor()
        self.enc = pk.encoder(self.dev)
        self.enc.layers = self.enc.layers[:DEPTH]

    def _parakeet(self, x: np.ndarray) -> np.ndarray:
        f = self.fe([x.astype(np.float32)], sampling_rate=FS, return_tensors="pt")
        with self.torch.inference_mode():
            h = self.enc(f["input_features"].to(self.dev), attention_mask=f["attention_mask"].to(self.dev),
                         output_hidden_states=True).hidden_states
        return self.torch.stack(h, 2)[0].half().cpu().numpy()  # (E, 7, 1024)

    def run(self, x: np.ndarray) -> tuple[dict, np.ndarray]:
        """Teacher outputs at 10 ms frames (frame i at i * 10 ms) and Parakeet's states at 80 ms, in 30 s pieces."""
        rs, ps = [], []
        for a in range(0, len(x), CHUNK):
            piece = x[a:a + CHUNK]
            if len(piece) < SUB * HOP:
                break
            r = self.T.file(piece.astype(np.float32))
            n10 = len(piece) // HOP  # whole 10 ms frames of this piece (the frame at its end belongs to the next)
            rs.append({k: v[:n10] for k, v in r.items()})
            ps.append(self._parakeet(piece)[: n10 // SUB])
        r = {k: np.concatenate([q[k] for q in rs]) for k in rs[0]}
        return r, np.concatenate(ps)


def p_frames(r: dict, P: np.ndarray, rng, cap: int = PER_FILE) -> tuple[np.ndarray, np.ndarray]:
    """Parakeet frames with at least half of their eight 10 ms frames voiced and sonorant (teacher v3), up to cap; their
    f0 the median over those 10 ms frames."""
    ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
    n = min(len(P), len(ok) // SUB)
    okm = ok[: n * SUB].reshape(n, SUB)
    keep = np.flatnonzero(okm.sum(1) >= SUB // 2)
    if len(keep) > cap:
        keep = np.sort(rng.choice(keep, cap, replace=False))
    f0 = np.array([np.median(r["f0"][j * SUB:(j + 1) * SUB][okm[j]]) for j in keep])
    return keep, f0


def _rows(P, keep, f0, extra) -> dict:
    return {"P": P[keep], "f0": f0, **{k: np.full(len(keep), v) for k, v in extra.items()}}


def _stack(rows: list[dict]) -> dict:
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def read16(path) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(path)
    x = x if x.ndim == 1 else x.mean(1)
    return resample_poly(x, FS, sr) if sr != FS else x


def _real_corpus(F: Feat, files_by_spk: dict, meta: dict, rng, extra_fn=None, h_rows=None, per_rec=PER_FILE,
                 budget: int | None = None) -> dict:
    """Per sex, BUDGET Parakeet frames spread equally over speakers (D-045's real_source, at 80 ms): files in a random
    order per speaker until its share, up to per_rec frames each. h_rows: also D-045's 10 ms rows (h, measures) for
    D_h (VocalSet), up to 60 per recording, the same budget in 10 ms frames."""
    rows = []
    for sx in "fm":
        spk = [s for s in files_by_spk if meta[s]["sex"] == sx]
        if not spk:
            continue
        share = max(1, (BUDGET if budget is None else budget) // len(spk))
        for s in spk:
            got = 0
            for f in rng.permutation(files_by_spk[s]):
                if got >= share or (QUICK and got >= 20):
                    break
                x = read16(f)
                r, P = F.run(x)
                keep, f0 = p_frames(r, P, rng, min(per_rec, share - got))
                ex = {"speaker": s, **meta[s], **(extra_fn(f) if extra_fn else {})}
                if len(keep):
                    rows.append(_rows(P, keep, f0, ex))
                    got += len(keep)
                if h_rows is not None:
                    idx = F.D.select(r, rng, PER_FILE)
                    if len(idx):
                        h_rows.append(F.D.rows_from(r, idx, x.astype(np.float64), idx * HOP, ex))
    return _stack(rows)


def real(out: Path):
    F = Feat()
    D = F.D
    rng = np.random.default_rng(SEED)
    if not (out / "zeroth.npz").exists():
        meta = {s: {"sex": x} for s, x in D.zeroth_speakers().items()}
        files = {s: sorted(map(str, (D.ZEROTH / "test_data_01").glob(f"*/{s}/*.flac"))) for s in meta}
        files = {s: f for s, f in files.items() if f}
        if QUICK:
            files = dict(list(files.items())[:4])
        d = _real_corpus(F, files, meta, rng)
        np.savez(out / "zeroth.npz", **d)
        log(f"zeroth: {len(d['f0'])} frames, {len(np.unique(d['speaker']))} speakers")
    if not (out / "so_adult.npz").exists():
        meta = {s: {"sex": sx} for s, (sx, a) in D.so_speakers().items() if a >= 18}
        files = {s: sorted(map(str, (D.SO / "WAVE" / s).glob("*.WAV"))) for s in meta}
        files = {s: f for s, f in files.items() if f}
        if QUICK:
            files = dict(list(files.items())[:4])
        d = _real_corpus(F, files, meta, rng)
        np.savez(out / "so_adult.npz", **d)
        log(f"so_adult: {len(d['f0'])} frames, {len(np.unique(d['speaker']))} speakers")
    for split in ("train", "val"):
        if (out / f"vocalset_{split}.npz").exists():
            continue
        singers = sorted(p.name for p in (VOCALSET / "FULL").iterdir() if p.is_dir())
        singers = [s for s in singers if (s in VS_VAL) == (split == "val")]
        files = {s: sorted(str(f) for f in (VOCALSET / "FULL" / s).rglob("*.wav") if not any(k in str(f) for k in VS_SKIP))
                 for s in singers}
        if QUICK:
            files = {s: f[:3] for s, f in list(files.items())[:2]}
        meta = {s: {"sex": "f" if s.startswith("female") else "m"} for s in files}

        def technique(f):
            p = Path(f)
            return {"technique": p.parent.name, "context": p.parent.parent.name}
        h_rows = []  # D-045's 10 ms rows too: D_h is fitted on train and scores val (amendment 1)
        # val is scored only (per technique): every recording, up to 20 frames each, no budget
        if split == "val":
            d = _real_corpus(F, files, meta, rng, technique, h_rows, per_rec=20, budget=10 ** 9)
        else:
            d = _real_corpus(F, files, meta, rng, technique, h_rows)
        np.savez(out / f"vocalset_{split}_h.npz", **D.stack(h_rows))
        log(f"vocalset {split} (D_h rows): {sum(len(r['f0']) for r in h_rows)} frames")
        np.savez(out / f"vocalset_{split}.npz", **d)
        log(f"vocalset {split}: {len(d['f0'])} frames, {len(np.unique(d['speaker']))} singers")


def negatives(out: Path):
    """D-045's train_v2 crops: the same 800 clip ids (its rng, first draw) and fixed channel draws (seed 45045)."""
    p = out / "train_v2.npz"
    if p.exists():
        return
    from vocal_analysis.synth.channel import ChannelConfig
    from vocal_analysis.train.data import SynthCrops, split_ids
    F = Feat()
    D = F.D
    cfg3 = json.load(open(D.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    data = Path(cfg3["train"]["data"])
    n_clips = json.loads((data / "index.json").read_text())["n_clips"]
    train_ids, _ = split_ids(n_clips)
    ids = np.sort(np.random.default_rng(45045).choice(train_ids, 800, replace=False))
    d045_clips = set(np.load(D045_CACHE / "synth.npz", allow_pickle=True)["speaker"])
    ds = SynthCrops(data / "flat", ids, D.CROP, channel, seed=45045, fixed=True)
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for k in range(8 if QUICK else len(ids)):
        if f"clip{ids[k]}" not in d045_clips:  # D-045's 747: the crops with frames it kept
            continue
        audio, _ = ds[k]
        x = np.asarray(audio, np.float64).ravel()
        r, P = F.run(x)
        keep, f0 = p_frames(r, P, rng)
        if len(keep):
            rows.append(_rows(P, keep, f0, {"speaker": f"clip{ids[k]}", "sex": "?"}))
    d = _stack(rows)
    np.savez(p, **d)
    log(f"train_v2: {len(d['f0'])} frames from {len(rows)} clips")


def sets(out: Path):
    from vocal_analysis.synth.channel import ChannelConfig, augment
    F = Feat()
    cfg3 = json.load(open(F.D.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    (out / "sets").mkdir(parents=True, exist_ok=True)
    for (exp, s), (cdir, name) in SETS.items():
        for cond in ("channel", "clean"):
            p = out / "sets" / f"{exp}_{s}_{cond}.npz"
            if p.exists():
                continue
            rng = np.random.default_rng([SEED, len(exp), ord(s[0]), cond == "channel"])
            clips = sorted((Path(cdir) / "clips" / name).glob("[0-9][0-9][0-9][0-9].npz"))
            rows = []
            for f in clips[:3] if QUICK else clips:
                i = int(f.stem)
                z = np.load(f)
                x = z["audio"].astype(np.float64)
                if cond == "channel":  # D_h's own draw (d059_realness.features)
                    mask = np.pad(np.repeat(z["voiced"], 160), (0, max(0, len(x) - 160 * len(z["voiced"]))))[: len(x)]
                    x, _ = augment(x, np.random.default_rng([CHANNEL_SEED, i]), channel, mask, codec_stream=False)
                r, P = F.run(x)
                keep, f0 = p_frames(r, P, rng)
                if len(keep):
                    rows.append(_rows(P, keep, f0, {"speaker": f"{name}{i}", "clip": i}))
            np.savez(p, **_stack(rows))
            log(f"{exp} {s} {cond}: {sum(len(r['f0']) for r in rows)} frames from {len(rows)} clips")


# ---------------------------------------------------------------- the discriminator (D-045's model, in torch)

CS = np.logspace(-4, 4, 8)  # LogisticRegressionCV(Cs=8)


class LR:
    """D-045's pipeline (StandardScaler, then LogisticRegressionCV(Cs=8, cv=3, scoring="roc_auc") with sample weights,
    L2, lbfgs) in torch: objective C * sum_i w_i logloss_i + ||coef||^2 / 2, the intercept unpenalised; C chosen by the
    mean weighted AUC over sklearn's unshuffled stratified 3 folds, then refitted on all rows (amendment 5)."""

    def __init__(self, dev):
        import torch
        self.torch, self.dev = torch, dev

    def _fit_c(self, X, y, w, C, init=None):
        torch = self.torch
        d = X.shape[1]
        beta = torch.zeros(d + 1, device=self.dev, dtype=X.dtype) if init is None else init.clone()
        beta.requires_grad_(True)
        opt = torch.optim.LBFGS([beta], lr=1, max_iter=2000, tolerance_grad=1e-6, tolerance_change=1e-10,
                                history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = X @ beta[:-1] + beta[-1]
            loss = C * (w * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() \
                + 0.5 * (beta[:-1] ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return beta.detach()

    @staticmethod
    def _wauc(score, y, w):
        from sklearn.metrics import roc_auc_score
        return roc_auc_score(y, score, sample_weight=w)

    def fit(self, X, y, w):
        from sklearn.model_selection import StratifiedKFold
        torch = self.torch
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd == 0] = 1.0
        Xt = torch.from_numpy(((X - self.mu) / self.sd).astype(np.float32)).to(self.dev)
        yt = torch.from_numpy(y.astype(np.float32)).to(self.dev)
        wt = torch.from_numpy(w.astype(np.float32)).to(self.dev)
        scores = np.zeros(len(CS))
        for tr, te in StratifiedKFold(3).split(X, y):
            tr_t, te_t = torch.from_numpy(tr).to(self.dev), torch.from_numpy(te).to(self.dev)
            init = None
            for j, C in enumerate(CS):  # warm start along the path, as sklearn
                init = self._fit_c(Xt[tr_t], yt[tr_t], wt[tr_t], C, init)
                s = (Xt[te_t] @ init[:-1] + init[-1]).cpu().numpy()
                scores[j] += self._wauc(s, y[te], w[te]) / 3
        self.C = float(CS[int(np.argmax(scores))])
        self.cv_auc = float(scores.max())
        self.path_auc = scores
        self.beta = self._fit_c(Xt, yt, wt, self.C)
        return self

    def decision_function(self, X):
        torch = self.torch
        out = []
        for a in range(0, len(X), 20000):
            Xt = torch.from_numpy(((X[a:a + 20000] - self.mu) / self.sd).astype(np.float32)).to(self.dev)
            out.append((Xt @ self.beta[:-1] + self.beta[-1]).cpu().numpy())
        return np.concatenate(out)


def check_solver(out: Path):
    """The torch model against D-045's sklearn pipeline on D_h (speechocean762 adults, both sexes): the decision
    function on the scored sets and the selected C."""
    import torch
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    D = d045()
    load = lambda p: {k: v for k, v in np.load(p, allow_pickle=True).items()}  # noqa: E731
    syn, so = load(D045_CACHE / "synth.npz"), load(D045_CACHE / "so.npz")
    so = {k: v[so["group"] == "adult"] for k, v in so.items()}
    ref = load(Path("cache/d194/b_channel.npz"))
    lines = ["D-196 solver check: torch logistic regression against D-045's sklearn pipeline, D_h speechocean762 adults"]
    for sx in "fm":
        r = {k: v[so["sex"] == sx] for k, v in so.items()}
        ws = D.f0_weights(syn["f0"], r["f0"])
        X = np.vstack([D.design(syn, "h"), D.design(r, "h")])
        y = np.r_[np.zeros(len(syn["f0"])), np.ones(len(r["f0"]))]
        w = np.r_[ws, np.ones(len(r["f0"]))]
        sk = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=8, cv=3, max_iter=2000, scoring="roc_auc"))
        sk.fit(X, y, logisticregressioncv__sample_weight=w)
        t = LR(torch.device("cuda")).fit(X, y, w)
        a, b = sk.decision_function(D.design(ref, "h")), t.decision_function(D.design(ref, "h"))
        lines.append(f"  {sx}: C sklearn {sk[-1].C_[0]:.4g}, torch {t.C:.4g}; on D-194 b channel: median {np.median(a):+.3f} "
                     f"vs {np.median(b):+.3f}, max |diff| {np.max(np.abs(a - b)):.3f}, r {np.corrcoef(a, b)[0, 1]:.5f}")
    text = "\n".join(lines)
    print(text)
    (out / "solver_check.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, o = sys.argv[1], Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    {"real": real, "negatives": negatives, "sets": sets, "check-solver": check_solver}[cmd](o)
