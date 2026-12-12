r"""D-203: how much of the tract shape do the formants determine, and does the audio carry more through the source-tract
interaction? See decisions.md D-203.

    python d203_tract_probe.py render OUT     (CPU: steady tube clips, coupled (C) and uncoupled (U); the cascade (K) on
                                               the first N_K clips; labels from the tube's own draws)
    python d203_tract_probe.py features OUT   (GPU in short bursts: teacher v3.1 (seeds 2 and 1) h and readings; Parakeet
                                               layers 0-5 on C and U)
    python d203_tract_probe.py probe OUT      (CPU: probes 1 and 2, the null, the rule, the report)

Clip j = 2 k + t is speaker draw k's target t: `sampler.generate(k, ...)` (the speaker, voice and f0 draws of recipe k),
with every articulatory target replaced by one steady target drawn from default_rng([SEED, k, 203, t]).
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SEED = int(os.environ.get("D203_SEED", 5203))  # registered: 5203 (smoke tests set another through the environment)
N_SPK = int(os.environ.get("D203_N", 2500))  # speaker draws; two targets each
N_K = int(os.environ.get("D203_NK", 1000))  # clips with the cascade arm (the first N_K)
N_SHUF = int(os.environ.get("D203_SHUF", 20))
N_BOOT = 1000
TARGETS_PER = 2
ARMS = ("C", "U", "K")
CHANNEL_SEED = 5059  # teacher v3's channel augmentation, D_h's draw [5059, j]
CKPTS = {"s2": Path("runs/d040_5b_s2_b20k/ckpt_020000.pt"), "s1": Path("runs/d040_5b_s1_b20k/ckpt_020000.pt")}
EPI_SECTIONS = 6  # the epilarynx: sections 1-6 (about 2.4 cm at Story's size), the area nearest the glottis
RESIDUAL_MAX = 0.01  # D-193 / D-201: coupled renders oscillating at Nyquist are dropped from every arm
TARGETS = ("q1", "q2", "L", "phar", "oral", "pg", "pm", "epi")
DECIDE = ("q1", "q2", "phar")
F0_BANDS = ((0, 180), (180, 350), (350, 10000))


# ---------------------------------------------------------------- rendering

def _cfgs():
    import d196_factorial as fac
    fix = dict(duration_s=(1.5, 1.5), p_nasal=0.0)  # amendment 1: no nose (the steady tube clips have none)
    if os.environ.get("D203_PRIOR") == "close":  # D-249: the close-vowel tract prior (unset: every earlier render)
        fix.update(vowel_dist="close", vowel_jitter=0.10, tube_min_area_cm2=0.02)
    return {a: replace(fac.cfg_for(cell)[1], **fix) for a, cell in
            (("C", "tube_c.chi.turb.story"), ("U", "tube_u.chi.turb.story"), ("K", "cascade.lf.asp.story"))}


@contextmanager
def _steady(k: int, t: int):
    """Every `tube.sample_target` call returns one target, drawn once from its own generator (the clip's draws
    otherwise as the sampler makes them). The interactive tract's identical keyframes share their responses."""
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth import tube
    orig, orig_tr = tube.sample_target, isrc.tract_responses
    held: dict = {}
    memo: dict = {}

    def steady(rng, spk, n_poles, f_max_hz, p_constrict=0.15, **kw):
        if "v" not in held:  # larynx and lip changes drawn (not imposed); no glottis, so every arm draws alike
            held["v"] = orig(np.random.default_rng([SEED, k, 203, t]), spk, n_poles, f_max_hz, p_constrict,
                             q_draw=kw.get("q_draw"), min_area_cm2=kw.get("min_area_cm2", 0.1))
            held["spk"] = spk
        return held["v"]

    def tr(shape, fs=16000.0, **kw):
        key = (np.round(shape.areas, 10).tobytes(), np.round(shape.lengths, 10).tobytes(), shape.perimeter_factor, fs,
               tuple(sorted(kw.items())))
        if key not in memo:
            memo[key] = orig_tr(shape, fs, **kw)
        return memo[key]
    tube.sample_target, isrc.tract_responses = steady, tr
    try:
        yield held
    finally:
        tube.sample_target, isrc.tract_responses = orig, orig_tr


def _labels(held: dict, c) -> dict:
    from voice_analyser_synth.synth import sampler
    freqs, bws, info = held["v"]
    spk = held["spk"]
    shape = sampler._target_shape(spk, info)
    con = info.get("constrict")
    v = c.labels["voiced"]
    f0 = c.labels["f0"]
    return {"F": freqs, "B": bws / spk.bw_scale, "bw_scale": spk.bw_scale, "q1": info["q1"], "q2": info["q2"],
            "L": float(shape.lengths.sum()), "phar": float(shape.lengths[:22].sum()),
            "oral": float(shape.lengths[22:].sum()), "pg": info["pg_cm"], "pm": info["pm_cm"],
            "epi": float(shape.areas[:EPI_SECTIONS].mean()), "constrict": con is not None,
            "lc": con["lc"] if con else np.nan, "ac": con["ac"] if con else np.nan, "length_cm": spk.length_cm,
            "f0": float(np.median(f0[v])) if v.any() else np.nan}


def _acoustic(held: dict, seen: dict, c) -> dict:
    """Amendment 2: the coupled tube's acoustic formants, as the poles of the tract with the glottis open at the clip's
    mean glottal area over its voiced frames (`coupling.open_poles`, continued from the closed poles; F1-F5 move, the
    rest as closed). U's acoustic formants are the closed poles (no feedback). D-078's cycle-mean label, taken at the
    mean area rather than linearised."""
    from voice_analyser_synth.synth import coupling, sampler
    freqs, bws, info = held["v"]
    spk = held["spk"]
    Fa, Ba = freqs.copy(), bws / spk.bw_scale
    area = seen["area"]
    v = np.repeat(c.labels["voiced"], 160)[: len(area)]
    a_mean = float(area[: len(v)][v].mean()) if v.any() else np.nan
    if np.isfinite(a_mean) and a_mean > 0:
        shape = sampler._target_shape(spk, info)
        fo, bo = coupling.open_poles(shape, a_mean, seen["glottis"], freqs, bws / spk.bw_scale)
        Fa[: len(fo)], Ba[: len(bo)] = fo, bo  # a pole whose continuation fails is NaN (the clip drops from 2b*)
    else:
        Fa[:], Ba[:] = np.nan, np.nan
    return {"Fa": Fa, "Ba": Ba, "area_mean": a_mean}


def _one(args):
    k, t, out = args
    j = TARGETS_PER * k + t
    lab = out / "labels" / f"{j:05d}.npz"
    arms = ("C", "U", "K") if j < N_K else ("C", "U")
    if lab.exists() and all((out / "clips" / a / f"{j:05d}.npz").exists() for a in arms):
        return
    from voice_analyser_synth.synth import interactive, sampler
    cfgs = _cfgs()
    clips = {}
    seen: dict = {}
    orig_render = interactive.render

    def render_wrap(area_cm2, responses, block_target, block_w, glottis, *a, **kw):  # amendment 2: C's glottal area
        seen["area"], seen["glottis"] = np.asarray(area_cm2), glottis
        return orig_render(area_cm2, responses, block_target, block_w, glottis, *a, **kw)
    with _steady(k, t) as held:
        for a in arms:
            interactive.render = render_wrap if a == "C" else orig_render
            try:
                clips[a] = sampler.generate(k, cfgs[a], SEED, labels=False)
            finally:
                interactive.render = orig_render
    for a in ("C", "U"):  # the clip's own tract, held throughout
        tg = clips[a].meta["tube"]["targets"]
        assert all(abs(d["q1"] - held["v"][2]["q1"]) < 1e-12 for d in tg), "target not steady"
    if "K" in clips:
        fk = clips["K"].labels["formants"]
        ok = np.isfinite(fk[:, 0])
        assert np.allclose(fk[ok, :4], held["v"][0][None, :4], rtol=1e-6, equal_nan=True), "cascade poles differ from the steady target"
    d = _labels(held, clips["C"])
    d.update(_acoustic(held, seen, clips["C"]))
    d["residual"] = float(interactive.residual_oscillation(clips["C"].audio, clips["U"].audio))
    for a, c in clips.items():
        np.savez(out / "clips" / a / f"{j:05d}.npz", audio=c.audio.astype(np.float32), voiced=c.labels["voiced"])
    np.savez(lab, **d)


def render(out: Path):
    for a in ARMS:
        (out / "clips" / a).mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    jobs = [(k, t, out) for k in range(N_SPK) for t in range(TARGETS_PER)]
    with ProcessPoolExecutor(int(os.environ.get("D203_WORKERS", "10"))) as ex:
        for n, _ in enumerate(ex.map(_one, jobs, chunksize=2), 1):
            if n % 250 == 0:
                print(f"rendered {n}/{len(jobs)}", flush=True)


def load_labels(out: Path) -> dict:
    n = N_SPK * TARGETS_PER
    rows = [dict(np.load(out / "labels" / f"{j:05d}.npz")) for j in range(n)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


# ---------------------------------------------------------------- features

class V31:
    """A teacher checkpoint with a hook on its formant encoder: per frame h, f0, voicing, sonorance, F1-F4, B1-B4."""

    def __init__(self, ckpt: Path, dev):
        from vocal_analysis.features.vqt import TorchVQT
        from vocal_analysis.models.infer import load_teacher
        self.dev = dev
        self.model = load_teacher(ckpt, dev)[0]
        self.vq = TorchVQT(dev)
        self._h: dict = {}
        self.model.enc.register_forward_hook(lambda m, i, o: self._h.__setitem__("h", o))

    def file(self, x: np.ndarray) -> dict:
        import torch

        from vocal_analysis.features.vqt import HOP
        from vocal_analysis.models.infer import decode_outputs
        n = len(x) // HOP + 1
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(x, np.float32))[None].to(self.dev)
            out = self.model(self.vq.log_power(t, n))
        h = self._h["h"].float().cpu().numpy()[0]
        d = decode_outputs({k: v.float().cpu().numpy()[0] for k, v in out.items()})
        return {"h": h, "f0": d["f0"], "voiced_p": d["voiced_p"], "sonorant_p": d["sonorant_p"],
                "F": d["formants"][:, :4], "B": d["bandwidths"][:, :4]}


def _channel(x: np.ndarray, voiced: np.ndarray, j: int, channel) -> np.ndarray:
    from vocal_analysis.synth.channel import augment
    mask = np.pad(np.repeat(voiced, 160), (0, max(0, len(x) - 160 * len(voiced))))[: len(x)]
    return augment(x.astype(np.float64), np.random.default_rng([CHANNEL_SEED, j]), channel, mask, codec_stream=False)[0]


def _clip_ids(arm: str) -> list[int]:
    n = N_SPK * TARGETS_PER
    return list(range(min(N_K, n) if arm == "K" else n))


def features(out: Path):
    import torch

    import d045_discriminator as d45
    from vocal_analysis.device import DeviceConfig, setup_device
    from vocal_analysis.synth.channel import ChannelConfig
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})

    def audio(arm, j):
        z = np.load(out / "clips" / arm / f"{j:05d}.npz")
        return _channel(z["audio"], z["voiced"], j, channel)

    for ck, path in CKPTS.items():
        todo = [a for a in ARMS if not (out / f"feat_{ck}_{a}.npz").exists()]
        if not todo:
            continue
        m = V31(path, dev)
        for a in todo:
            ids = _clip_ids(a)
            H, F, B, nf = np.full((len(ids), 128), np.nan), np.full((len(ids), 4), np.nan), np.full((len(ids), 4), np.nan), np.zeros(len(ids), int)
            for q, j in enumerate(ids):
                r = m.file(audio(a, j).astype(np.float32))
                ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
                nf[q] = ok.sum()
                if ok.any():
                    H[q] = r["h"][ok].mean(0)
                    F[q], B[q] = np.median(r["F"][ok], 0), np.median(r["B"][ok], 0)
            np.savez(out / f"feat_{ck}_{a}.npz", ids=np.array(ids), h=H, F=F, B=B, n=nf)
            print(f"features {ck} {a}: {len(ids)} clips, {int((nf == 0).sum())} without voiced sonorant frames", flush=True)
        del m
        torch.cuda.empty_cache()
    todo = [a for a in ("C", "U") if not (out / f"feat_parakeet_{a}.npz").exists()]
    if todo:
        import d196_parakeet_realness as d196
        fe = d196.Feat()
        for a in todo:
            ids = _clip_ids(a)
            P, nf = np.full((len(ids), 6 * 1024), np.nan, np.float32), np.zeros(len(ids), int)
            for q, j in enumerate(ids):
                r, Pj = fe.run(audio(a, j))
                keep, _ = d196.p_frames(r, Pj, np.random.default_rng(0), cap=10**6)
                nf[q] = len(keep)
                if len(keep):
                    P[q] = Pj[keep, :6].astype(np.float32).mean(0).reshape(-1)
            np.savez(out / f"feat_parakeet_{a}.npz", ids=np.array(ids), P=P, n=nf)
            print(f"features parakeet {a}: {int((nf == 0).sum())} clips without frames", flush=True)


# ---------------------------------------------------------------- probes

def design(F: np.ndarray, B: np.ndarray, f0: np.ndarray | None = None) -> np.ndarray:
    """log F, log B, and the pairwise log ratios of F (the ridge's features; the trees see the same)."""
    lf, lb = np.log(F), np.log(B)
    ratios = [lf[:, a] - lf[:, b] for a in range(F.shape[1]) for b in range(a + 1, F.shape[1])]
    cols = [lf, lb, np.stack(ratios, 1)] + ([np.log(f0)[:, None]] if f0 is not None else [])
    return np.concatenate(cols, 1)


def _ridge():
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 5, 17)))


def _trees():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)


def _r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def oof(X, y, groups, models=("ridge",)) -> np.ndarray:
    """Out-of-fold predictions, 5 folds grouped by speaker draw. With two models, the better on an inner 3-fold
    grouped cross-validation of each training part is kept for that fold."""
    from sklearn.model_selection import GroupKFold
    make = {"ridge": _ridge, "trees": _trees}
    pred = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, groups):
        best = models[0]
        if len(models) > 1:
            sc = {}
            for name in models:
                pi = np.full(len(tr), np.nan)
                for a, b in GroupKFold(3).split(X[tr], y[tr], groups[tr]):
                    pi[b] = make[name]().fit(X[tr][a], y[tr][a]).predict(X[tr][b])
                sc[name] = _r2(y[tr], pi)
            best = max(sc, key=sc.get)
        pred[te] = make[best]().fit(X[tr], y[tr]).predict(X[te])
    return pred


def _speaker_boot(groups, rng, n=N_BOOT):
    """Bootstrap index sets, resampling speaker draws."""
    u = np.unique(groups)
    pos = {g: np.flatnonzero(groups == g) for g in u}
    for _ in range(n):
        yield np.concatenate([pos[g] for g in rng.choice(u, len(u))])


def _shuffled(y_all: dict, groups, rng) -> dict:
    """Targets permuted across speaker draws (both targets of a draw move together)."""
    u = np.unique(groups)
    perm = dict(zip(u, rng.permutation(u)))
    idx = {g: np.flatnonzero(groups == g) for g in u}
    src = np.concatenate([idx[perm[g]] for g in u])
    dst = np.concatenate([idx[g] for g in u])
    out = {}
    for k, y in y_all.items():
        z = y.copy()
        z[dst] = y[src]
        out[k] = z
    return out


def _nonunique(lab, keep, rng, lines, res):
    """Pairs (different speaker draws) whose F1-F4 all lie within 2 %, against random pairs."""
    lf = np.log(lab["F"][keep, :4])
    g = (np.arange(len(lab["q1"])) // TARGETS_PER)[keep]
    ii, jj = [], []
    for a in range(0, len(lf), 500):
        d = np.abs(lf[a:a + 500, None, :] - lf[None, :, :]).max(-1)
        x, y = np.nonzero(d < np.log(1.02))
        x += a
        m = (x < y) & (g[x] != g[y])
        ii.append(x[m])
        jj.append(y[m])
    ii, jj = np.concatenate(ii), np.concatenate(jj)
    ri, rj = rng.integers(0, len(lf), 20000), rng.integers(0, len(lf), 20000)
    m = g[ri] != g[rj]
    ri, rj = ri[m], rj[m]
    lines.append(f"Non-uniqueness: {len(ii)} pairs of clips (different speaker draws) with F1-F4 all within 2 %")
    for t in TARGETS:
        v = lab[t][keep]
        a, b = np.median(np.abs(v[ii] - v[jj])) if len(ii) else np.nan, np.median(np.abs(v[ri] - v[rj]))
        res[f"nonunique|{t}"] = [float(a), float(b), int(len(ii))]
        lines.append(f"   {t:5s}: median |difference| {a:.3f} in matched pairs, {b:.3f} in random pairs (ratio {a / b:.2f})")


def probe(out: Path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng([SEED, 1])
    lab = load_labels(out)
    n = len(lab["q1"])
    groups_all = np.arange(n) // TARGETS_PER
    feats = {(ck, a): dict(np.load(out / f"feat_{ck}_{a}.npz")) for ck in CKPTS for a in ARMS}
    pk = {a: dict(np.load(out / f"feat_parakeet_{a}.npz")) for a in ("C", "U")}
    drop = lab["residual"] > RESIDUAL_MAX
    ok = ~drop & np.all(np.isfinite(lab["F"][:, :4]), 1) & np.isfinite(lab["f0"])
    for ck in CKPTS:
        for a in ("C", "U"):
            ok &= np.isfinite(feats[(ck, a)]["h"][:, 0]) & np.all(np.isfinite(feats[(ck, a)]["F"]), 1)
    keep = np.flatnonzero(ok)
    g = groups_all[keep]
    Y = {t: lab[t][keep].astype(float) for t in TARGETS}
    res: dict = {"dropped_residual": int(drop.sum()), "kept": int(len(keep)), "n": n}
    lines = [f"D-203: the tract-shape probe. Seed {SEED}, {N_SPK} speaker draws x {TARGETS_PER} steady targets = {n} clips; "
             f"{int(drop.sum())} dropped for residual oscillation (> {RESIDUAL_MAX}), {n - len(keep) - int(drop.sum())} more "
             f"for missing poles or no voiced sonorant frames in an arm; {len(keep)} kept. R^2 out of fold, 5 folds grouped "
             f"by speaker draw; intervals: 95 % bootstrap over speaker draws ({N_BOOT}).", ""]

    # ---- probe 1: the ceiling
    lines.append("Probe 1, the ceiling (the closed tube's exact poles; trees or ridge, chosen on inner CV per fold)")
    F, B = lab["F"][keep], lab["B"][keep]
    has5 = np.all(np.isfinite(F[:, :5]), 1)
    variants = {"F1-F4": design(F[:, :4], B[:, :4]), "F1-F3": design(F[:, :3], B[:, :3]),
                "F1-F4+f0": design(F[:, :4], B[:, :4], lab["f0"][keep])}
    p1 = {}
    for vn, X in variants.items():
        row = []
        for t in TARGETS:
            p = oof(X, Y[t], g, ("ridge", "trees"))
            r = _r2(Y[t], p)
            res[f"p1|{vn}|{t}"] = r
            row.append(f"{t} {r:.3f}")
            if vn == "F1-F4":
                p1[t] = p
        lines.append(f"   {vn:9s}: " + "  ".join(row))
    X5 = design(F[has5, :5], B[has5, :5])
    row = []
    for t in TARGETS:
        r5 = _r2(Y[t][has5], oof(X5, Y[t][has5], g[has5], ("ridge", "trees")))
        r4 = _r2(Y[t][has5], p1[t][has5])
        res[f"p1|F1-F5|{t}"] = [r5, r4]
        row.append(f"{t} {r5:.3f} ({r4:.3f})")
    lines.append(f"   F1-F5 on the {int(has5.sum())} clips with an F5 below {7600} Hz (F1-F4 on the same clips): " + "  ".join(row))
    lines.append("   RMSE / target SD (F1-F4): " + "  ".join(f"{t} {np.sqrt(np.mean((Y[t] - p1[t]) ** 2)) / Y[t].std():.2f}" for t in TARGETS))
    _nonunique(lab, keep, rng, lines, res)

    # ---- probe 2
    def p2(ck, a, ids_keep, y, gg):
        f = feats[(ck, a)]
        pos = {int(j): q for q, j in enumerate(f["ids"])}
        rows = [pos[int(j)] for j in ids_keep]
        Xa, Xb = f["h"][rows], design(f["F"][rows], f["B"][rows])
        return oof(Xa, y, gg), oof(Xb, y, gg)

    lines += ["", "Probe 2 (ridge): 2a on v3.1's h (clip mean over its voiced sonorant frames), 2b on its own F1-F4 and B1-B4 "
              "readings (clip medians); delta = 2a - 2b"]
    preds: dict = {}
    for ck in CKPTS:
        for a in ("C", "U"):
            row = []
            for t in TARGETS:
                pa, pb = p2(ck, a, keep, Y[t], g)
                preds[(ck, a, t)] = (pa, pb)
                ra, rb = _r2(Y[t], pa), _r2(Y[t], pb)
                res[f"p2|{ck}|{a}|{t}"] = [ra, rb]
                row.append(f"{t} {ra:.3f}/{rb:.3f} ({ra - rb:+.3f})")
            lines.append(f"   {ck} {a}: " + "  ".join(row))
    kk = keep[keep < N_K]
    kok = np.ones(len(kk), bool)
    for ck in CKPTS:
        fK = feats[(ck, "K")]
        kok &= np.isfinite(fK["h"][kk, 0]) & np.all(np.isfinite(fK["F"][kk]), 1)
    kk = kk[kok]
    for ck in CKPTS:
        row = []
        for t in TARGETS:
            y = lab[t][kk].astype(float)
            pa, pb = p2(ck, "K", kk, y, groups_all[kk])
            ra, rb = _r2(y, pa), _r2(y, pb)
            res[f"p2|{ck}|K|{t}"] = [ra, rb]
            row.append(f"{t} {ra:.3f}/{rb:.3f} ({ra - rb:+.3f})")
        lines.append(f"   {ck} K ({len(kk)} clips, reported): " + "  ".join(row))

    # ---- the interaction's share, with bootstrap
    lines += ["", "The interaction's share: (2a - 2b on C) - (2a - 2b on U), paired over clips [95 % bootstrap]"]
    boots = list(_speaker_boot(g, np.random.default_rng([SEED, 2])))
    share = {}
    for ck in CKPTS:
        row = []
        for t in TARGETS:
            y = Y[t]
            (ca, cb), (ua, ub) = preds[(ck, "C", t)], preds[(ck, "U", t)]

            def stat(ix):
                yy = y[ix]
                return (_r2(yy, ca[ix]) - _r2(yy, cb[ix])) - (_r2(yy, ua[ix]) - _r2(yy, ub[ix]))
            e = stat(np.arange(len(y)))
            bs = np.array([stat(ix) for ix in boots])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            share[(ck, t)] = (e, lo, hi)
            res[f"share|{ck}|{t}"] = [e, lo, hi]
            row.append(f"{t} {e:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"   {ck}: " + "  ".join(row))

    # ---- the null
    lines += ["", f"Null: targets shuffled across speaker draws ({N_SHUF}); 95th percentile R^2 (deciding targets)"]
    nulls = {f"p1|{t}": [] for t in DECIDE} | {f"2a|{t}": [] for t in DECIDE} | {f"2b|{t}": [] for t in DECIDE}
    nrng = np.random.default_rng([SEED, 3])
    for _ in range(N_SHUF):
        Ys = _shuffled({t: Y[t] for t in DECIDE}, g, nrng)
        for t in DECIDE:
            nulls[f"p1|{t}"].append(_r2(Ys[t], oof(variants["F1-F4"], Ys[t], g, ("ridge", "trees"))))
            pa, pb = p2("s2", "C", keep, Ys[t], g)
            nulls[f"2a|{t}"].append(_r2(Ys[t], pa))
            nulls[f"2b|{t}"].append(_r2(Ys[t], pb))
    null95 = {k: float(np.percentile(v, 95)) for k, v in nulls.items()}
    res["null95"] = null95
    lines.append("   " + "  ".join(f"{k} {v:+.3f}" for k, v in null95.items()))

    # ---- the rule
    lines += ["", "Decision (q1, q2, pharynx length):"]
    ceil = {t: res[f"p1|F1-F4|{t}"] >= 0.6 and res[f"p1|F1-F4|{t}"] > null95[f"p1|{t}"] for t in DECIDE}
    ceiling = all(ceil.values())
    inter_ck = {}
    for ck in CKPTS:
        hits = [t for t in DECIDE if share[(ck, t)][0] >= 0.05 and share[(ck, t)][1] > 0]
        inter_ck[ck] = len(hits) >= 2
        lines.append(f"   {ck}: interaction share >= 0.05 with interval above 0 on {hits or 'none'}")
    interaction = all(inter_ck.values())
    flag = {}
    for ck in CKPTS:
        for t in DECIDE:
            fall = res[f"p2|{ck}|U|{t}"][1] - res[f"p2|{ck}|C|{t}"][1]
            if fall > 0.05:
                flag[f"{ck}|{t}"] = fall
    mixed = len(set(inter_ck.values())) > 1 or (any(ceil.values()) and not ceiling)
    if mixed:
        verdict = "MIXED (across targets or checkpoints): reported, Hannah's call"
    elif interaction:
        verdict = "INTERACTION HOLDS: the coupled audio carries tract information a formant head cannot report"
    elif ceiling:
        verdict = "CEILING HOLDS, INTERACTION FAILS: a tract head would be a structural prior tied to the formants"
    else:
        verdict = "CEILING FAILS, INTERACTION FAILS: the acoustics leave the tract mostly to the prior"
    lines.append("   ceiling: " + "  ".join(f"{t} {res[f'p1|F1-F4|{t}']:.3f} ({'yes' if ceil[t] else 'no'})" for t in DECIDE))
    lines.append(f"   => {verdict}")
    if flag:
        lines.append("   FLAG: 2b reads C worse than U by more than 0.05 on " + ", ".join(f"{k} ({v:.3f})" for k, v in flag.items())
                     + "; the interaction verdict is flagged")
    res["verdict"] = {"ceiling": ceiling, "ceil": ceil, "interaction": inter_ck, "mixed": mixed, "text": verdict,
                      "flag_2b": flag}

    # ---- amendment 2: the tube's own acoustic formants in place of v3.1's readings (reported, deciding nothing)
    Fa, Ba = lab["Fa"][keep, :4], lab["Ba"][keep, :4]
    fin = np.all(np.isfinite(Fa) & np.isfinite(Ba), 1)
    sub, gs = np.flatnonzero(fin), g[fin]
    lines += ["", f"Amendment 2: the tube's acoustic formants (C: the poles at the clip's mean voiced glottal area; U: the "
              f"closed poles) in place of v3.1's readings; {int(fin.sum())} of {len(keep)} clips with all four "
              "(R^2 of 2b*, ridge on the same features; share* = (2a - 2b*) on C - (2a - 2b*) on U [95 % bootstrap])"]
    lines.append("   C's acoustic formants against the closed poles, median |shift| in cents: "
                 + "  ".join(f"F{i + 1} {np.median(1200 * np.abs(np.log2(Fa[fin, i] / F[fin, i]))):.0f}" for i in range(4)))
    Xstar = {"C": design(Fa[fin], Ba[fin]), "U": design(F[fin, :4], B[fin, :4])}
    bsub = list(_speaker_boot(gs, np.random.default_rng([SEED, 4])))
    for t in TARGETS:
        y = Y[t][fin]
        pstar = {a: oof(Xstar[a], y, gs) for a in ("C", "U")}
        res[f"a2|2bstar|{t}"] = [_r2(y, pstar["C"]), _r2(y, pstar["U"])]
        row = [f"2b* C {_r2(y, pstar['C']):.3f} U {_r2(y, pstar['U']):.3f}"]
        for ck in CKPTS:
            ca, ua = preds[(ck, "C", t)][0][fin], preds[(ck, "U", t)][0][fin]

            def stat(ix):
                yy = y[ix]
                return (_r2(yy, ca[ix]) - _r2(yy, pstar["C"][ix])) - (_r2(yy, ua[ix]) - _r2(yy, pstar["U"][ix]))
            e = stat(np.arange(len(y)))
            lo, hi = np.percentile([stat(ix) for ix in bsub], [2.5, 97.5])
            res[f"a2|share|{ck}|{t}"] = [e, lo, hi]
            row.append(f"{ck} share* {e:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"   {t:5s}: " + "  ".join(row))

    # ---- reported
    lines += ["", "Reported, deciding nothing", "R^2 by f0 band (probe 1 F1-F4; s2 2a/2b on C and U)"]
    f0 = lab["f0"][keep]
    for lo_, hi_ in F0_BANDS:
        m = (f0 >= lo_) & (f0 < hi_)
        if m.sum() < 50:
            lines.append(f"   f0 {lo_}-{hi_}: {int(m.sum())} clips, skipped")
            continue
        row = []
        for t in DECIDE + ("epi",):
            y = Y[t][m]
            c, u = preds[("s2", "C", t)], preds[("s2", "U", t)]
            row.append(f"{t} {_r2(y, p1[t][m]):.2f} | C {_r2(y, c[0][m]):.2f}/{_r2(y, c[1][m]):.2f} U {_r2(y, u[0][m]):.2f}/{_r2(y, u[1][m]):.2f}")
            res[f"band|{lo_}|{t}"] = [_r2(y, p1[t][m]), _r2(y, c[0][m]), _r2(y, c[1][m]), _r2(y, u[0][m]), _r2(y, u[1][m])]
        lines.append(f"   f0 {lo_}-{hi_} ({int(m.sum())} clips): " + "; ".join(row))
    lines.append("R^2 by tract-length third (same layout)")
    Ls = lab["length_cm"][keep]
    cuts = np.percentile(Ls, [100 / 3, 200 / 3])
    for q, m in enumerate((Ls < cuts[0], (Ls >= cuts[0]) & (Ls < cuts[1]), Ls >= cuts[1])):
        row = []
        for t in DECIDE + ("epi",):
            y = Y[t][m]
            c, u = preds[("s2", "C", t)], preds[("s2", "U", t)]
            row.append(f"{t} {_r2(y, p1[t][m]):.2f} | C {_r2(y, c[0][m]):.2f}/{_r2(y, c[1][m]):.2f} U {_r2(y, u[0][m]):.2f}/{_r2(y, u[1][m]):.2f}")
        lines.append(f"   third {q + 1} ({Ls[m].min():.1f}-{Ls[m].max():.1f} cm): " + "; ".join(row))
    lines.append("Parakeet layers 0-5 (clip means) in place of h for 2a")
    for a in ("C", "U"):
        P = pk[a]["P"][keep]
        good = np.all(np.isfinite(P), 1)
        row = []
        for t in TARGETS:
            r = _r2(Y[t][good], oof(P[good], Y[t][good], g[good]))
            res[f"parakeet|{a}|{t}"] = r
            row.append(f"{t} {r:.3f}")
        lines.append(f"   {a} ({int(good.sum())} clips): " + "  ".join(row))
    con = lab["constrict"][keep].astype(int)
    lines.append(f"Constriction present ({con.sum()} of {len(con)}): AUC out of fold (logistic)")
    if 20 <= con.sum() <= len(con) - 20:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        row = [f"poles {roc_auc_score(con, cross_val_predict(clf, variants['F1-F4'], con, groups=g, cv=GroupKFold(5), method='predict_proba')[:, 1]):.3f}"]
        for a in ("C", "U"):
            f = feats[("s2", a)]
            row.append(f"s2 {a} h {roc_auc_score(con, cross_val_predict(clf, f['h'][keep], con, groups=g, cv=GroupKFold(5), method='predict_proba')[:, 1]):.3f}")
        lines.append("   " + "  ".join(row))
    lines.append("v3.1 (s2) readings against the closed tube's poles (and, for C, against its acoustic formants, "
                 "amendment 2): median |log ratio| in cents, F1-F4, by f0 band")
    for a in ("C", "U"):
        Fr = feats[("s2", a)]["F"][keep]
        cents = 1200 * np.abs(np.log2(Fr / F[:, :4]))
        cents_a = 1200 * np.abs(np.log2(Fr / Fa))
        for lo_, hi_ in F0_BANDS:
            m = (f0 >= lo_) & (f0 < hi_)
            if m.sum():
                extra = ("   (acoustic: " + "  ".join(f"F{i + 1} {np.nanmedian(cents_a[m & fin, i]):.0f}" for i in range(4)) + ")"
                         if a == "C" and (m & fin).any() else "")
                lines.append(f"   {a} f0 {lo_}-{hi_}: " + "  ".join(f"F{i + 1} {np.median(cents[m, i]):.0f}" for i in range(4)) + extra)
    text = "\n".join(lines)
    print(text)
    (out / "d203.txt").write_text(text + "\n", encoding="utf-8")
    (out / "d203.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                   encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, o = sys.argv[1], Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    {"render": render, "features": features, "probe": probe}[cmd](o)
