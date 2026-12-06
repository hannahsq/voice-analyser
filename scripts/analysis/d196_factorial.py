r"""D-196 stage 2: realness discriminators against a factorial of synthetic negatives. See decisions.md D-196 (stage 2,
amendments 4 and 6).

    python d196_factorial.py tracks OUT     (CPU: CHIMERA's area-function tracks for the KL CHIMERA-tract cells; $CHIMERA_DRIVER)
    python d196_factorial.py render OUT     (CPU: 36 cells and 3 always-in sets, recipes 0-99, seed 5196, labels off)
    python d196_factorial.py features OUT   (GPU in short bursts: teacher v3's h rows and Parakeet's, one pass per clip)
    python d196_factorial.py score OUT      (GPU in short bursts, then CPU: D_p2 and D_h2, the flags, the reports)

Cells: solver (cascade, tube coupled, tube uncoupled, KL) x source (LF, Rosenberg, CHIMERA) x noise (classic aspiration,
turbulence) on Story's tract; plus the cascade on sampled formants and KL on CHIMERA's area functions (each x source x
noise). Always in: KL with the pre-D-187 LF solve, CHIMERA's own renders, the cascade with D-023's coupling.
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SEED = int(os.environ.get("D196_SEED", 5196))  # registered: 5196 (smoke tests set another through the environment)
N_REC = int(os.environ.get("D196_N", 100))
CH_SEED0 = 5196000  # CHIMERA's own renders (registered: 5196000 + i); its tracks use CH_TRACK0
CH_TRACK0 = 5196500
CHIMERA_SECS = 2.85  # D-186's clip length for CHIMERA's own renders
TUBE_GAIN = 1.037e-5  # D-194's calibrated tube gain (cache/d194/calib.json's exact value when present)
SOLVERS, SOURCES, NOISES = ("cascade", "tube_c", "tube_u", "kl"), ("lf", "ros", "chi"), ("asp", "turb")
CELLS = [f"{sv}.{src}.{nz}.story" for sv in SOLVERS for src in SOURCES for nz in NOISES]
CELLS += [f"cascade.{src}.{nz}.formants" for src in SOURCES for nz in NOISES]
CELLS += [f"kl.{src}.{nz}.chimera" for src in SOURCES for nz in NOISES]
ALWAYS = ("always.kl_legacy", "always.chimera_own", "always.cascade_coupled")
P_CAP, H_CAP = 15, 20  # frames per clip kept for the discriminators (Parakeet 80 ms; teacher 10 ms): amendment 6
CHANNEL_SEED = 5196  # one channel draw per recipe, shared by every cell (default_rng([5196, i]))


def _tube_gain() -> float:
    p = Path("cache/d194/calib.json")
    return float(json.loads(p.read_text(encoding="utf-8"))["gain"]) if p.exists() else TUBE_GAIN


def _base():
    import d059_realness as d9
    return d9.synth_config()


def cfg_for(cell: str):
    """(engine, config) for a cell: engine "sampler" or "kl"."""
    from voice_analyser_synth.synth import kl_set, sampler
    base = _base()
    if cell == "always.kl_legacy":
        return "kl", kl_set.KLSetConfig(synth=replace(base, p_tube=1.0), p_chimera_pulse=0.0, p_lf_pulse=1.0, lf_legacy=True)
    if cell == "always.cascade_coupled":  # train_v2c: train_v2 with D-023's coupling on every tube clip (docs/synth_sets)
        ix = json.loads(Path("docs/synth_sets/train_v2c2.index.json").read_text(encoding="utf-8"))["synth_config"]
        return "sampler", replace(base, p_tube=1.0, p_interactive=0.0, p_coupling=1.0, coupling_full_poles=0,
                                  glottal_peak_area_cm2=tuple(ix["glottal_peak_area_cm2"]),
                                  glottal_gap_offset=tuple(ix["glottal_gap_offset"]), coupling_scale=tuple(ix["coupling_scale"]))
    solver, src, nz, tract = cell.split(".")
    if solver == "cascade":
        c = replace(base, p_interactive=0.0, p_tube=1.0 if tract == "story" else 0.0,
                    p_rosenberg_cascade=1.0 if src == "ros" else 0.0, p_chimera_cascade=1.0 if src == "chi" else 0.0)
        if nz == "turb":  # D-196 amendment 4: D-200's LF model; D-199's Rosenberg and CHIMERA fits at its anchor
            c = replace(c, aspiration_model="fitted", asp_fit_source_presets=True, **sampler.ASP_FIT_D200)
        return "sampler", c
    if solver.startswith("tube"):
        c = replace(base, p_tube=1.0, p_interactive=1.0, interactive_coupled=solver == "tube_c",
                    p_lf_pulse=1.0 if src == "lf" else 0.0, p_chimera_pulse=1.0 if src == "chi" else 0.0)
        if nz == "turb":
            c = replace(c, interactive_chimera_noise_gain=_tube_gain(), interactive_turbulence_any_pulse=True)
        else:
            c = replace(c, interactive_chimera_noise_gain=None)
        return "sampler", c
    k = kl_set.KLSetConfig(synth=replace(base, p_tube=1.0), p_chimera_pulse=1.0 if src == "chi" else 0.0,
                           p_lf_pulse=1.0 if src == "lf" else 0.0)
    if nz == "turb":
        k = replace(k, chimera_turbulence=True, turbulence_any_pulse=True)
    else:
        k = replace(k, chimera_turbulence=False, turbulence_any_pulse=False)
    return "kl", k


# ---------------------------------------------------------------- CHIMERA's tract (D-188's port)

def _d188(out: Path):
    import d188_parts as d8
    d8.N_CLIPS, d8.SEED, d8.CH_SEED0 = N_REC, SEED, CH_TRACK0
    return d8


def tracks(out: Path):
    from voice_analyser_synth.synth import kl_set
    d8 = _d188(out)
    d8._cfg = lambda: kl_set.KLSetConfig(synth=replace(_base(), p_tube=1.0))
    d8.tracks(out)


def _kl_generate(cell: str, i: int, out: Path, cfg):
    from voice_analyser_synth.synth import kl, kl_set
    if not cell.endswith(".chimera"):
        return kl_set.generate(i, cfg, SEED, labels=False)
    d8 = _d188(out)
    orig = kl.render

    def render_wrap(shapes, ag, pressure, depth, length, **kw):  # D-188's tract swap (its render_wrap, tract "c")
        shapes, port, port_cm, nose = d8.chimera_tract(out, i, len(shapes))
        kw.update(nasal=nose, port_cm=port_cm, port_cm2=port, n_sect=None, closable=d8.CLOSABLE)
        return orig(shapes, ag, pressure, depth, length, **kw)
    try:
        kl.render = render_wrap
        return kl_set.generate(i, cfg, SEED, labels=False)
    finally:
        kl.render = orig


def _one(args):
    cell, i, out = args
    p = out / "clips" / cell / f"{i:04d}.npz"
    if p.exists():
        return
    if cell == "always.chimera_own":
        drv = os.environ["CHIMERA_DRIVER"]
        pre = out / "clips" / cell / f"raw_{i:04d}"
        subprocess.run([drv, "clip", str(CH_SEED0 + i), str(CHIMERA_SECS), str(pre)], check=True, capture_output=True)
        audio = np.fromfile(f"{pre}.f32", dtype="<f4").astype(np.float32)
        rows = Path(f"{pre}.csv").read_text(encoding="utf-8").splitlines()
        head = rows[0].split(",")
        voiced = np.array([float(r.split(",")[head.index("voicing")]) for r in rows[1:]]) > 0.5
        np.savez(p, audio=0.5 * audio / (np.abs(audio).max() + 1e-12), voiced=voiced)
        Path(f"{pre}.f32").unlink()
        Path(f"{pre}.csv").unlink()
        return
    from voice_analyser_synth.synth import sampler
    engine, cfg = cfg_for(cell)
    c = _kl_generate(cell, i, out, cfg) if engine == "kl" else sampler.generate(i, cfg, SEED, labels=False)
    np.savez(p, audio=c.audio, voiced=c.labels["voiced"])


def render(out: Path):
    for c in CELLS + list(ALWAYS):
        (out / "clips" / c).mkdir(parents=True, exist_ok=True)
    jobs = [(c, i, out) for i in range(N_REC) for c in CELLS + list(ALWAYS)]
    with ProcessPoolExecutor(int(os.environ.get("D196_WORKERS", "10"))) as ex:
        for k, _ in enumerate(ex.map(_one, jobs, chunksize=1), 1):
            if k % 200 == 0:
                print(f"rendered {k}/{len(jobs)}", flush=True)


# ---------------------------------------------------------------- features

def features(out: Path):
    """One pass per clip, through D_h's channel augmentation (one draw per recipe, [5196, i], shared by every cell):
    teacher v3's h rows (D-045's frame rule, up to H_CAP) and Parakeet's (D-196's rule, up to P_CAP)."""
    import d196_parakeet_realness as m
    from vocal_analysis.features.vqt import HOP
    from vocal_analysis.synth.channel import ChannelConfig, augment
    F = m.Feat()
    cfg3 = json.load(open(F.D.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    (out / "feat").mkdir(parents=True, exist_ok=True)
    for ci, cell in enumerate(CELLS + list(ALWAYS)):
        p = out / "feat" / f"{cell}.npz"
        if p.exists():
            continue
        rng = np.random.default_rng([m.SEED, 2, ci])
        prow, hrow = [], []
        for i in range(N_REC):
            z = np.load(out / "clips" / cell / f"{i:04d}.npz")
            x = z["audio"].astype(np.float64)
            mask = np.pad(np.repeat(z["voiced"], 160), (0, max(0, len(x) - 160 * len(z["voiced"]))))[: len(x)]
            x, _ = augment(x, np.random.default_rng([CHANNEL_SEED, i]), channel, mask, codec_stream=False)
            r, P = F.run(x)
            keep, f0 = m.p_frames(r, P, rng, P_CAP)
            if len(keep):
                prow.append({"P": P[keep], "f0": f0, "rec": np.full(len(keep), i)})
            idx = F.D.select(r, rng, H_CAP)
            if len(idx):
                hrow.append({"h": r["h"][idx].astype(np.float16), "f0": r["f0"][idx], "rec": np.full(len(idx), i)})
        st = lambda rows: {k: np.concatenate([q[k] for q in rows]) for k in rows[0]}  # noqa: E731
        P_, H_ = st(prow), st(hrow)
        np.savez(p, P=P_["P"], f0=P_["f0"], rec=P_["rec"], h=H_["h"], h_f0=H_["f0"], h_rec=H_["rec"])
        m.log(f"{cell}: {len(P_['f0'])} Parakeet frames, {len(H_['f0'])} teacher frames")


# ---------------------------------------------------------------- the discriminators

def _neg(out: Path, kind: str, cells) -> dict:
    """The negatives of the given cells for a discriminator kind: rows, f0, recipe, cell index."""
    rows = {"X": [], "f0": [], "rec": [], "cell": []}
    for j, c in enumerate(cells):
        z = np.load(out / "feat" / f"{c}.npz")
        if kind == "p":
            rows["X"].append(z["P"]), rows["f0"].append(z["f0"]), rows["rec"].append(z["rec"])
        else:
            rows["X"].append(z["h"]), rows["f0"].append(z["h_f0"]), rows["rec"].append(z["h_rec"])
        rows["cell"].append(np.full(len(rows["f0"][-1]), j))
    return {k: np.concatenate(v) for k, v in rows.items()}


class Fact:
    """D_p2 / D_h2: real frames against every given cell, each cell weighted equally (within it, f0-weighted to the real
    corpus's sex), D-045's model (D_p2 in torch, D_h2 in sklearn); folds grouped by recipe across cells."""

    def __init__(self, kind, neg, real, layers=(0, 1, 2, 3, 4, 5), outer=True, dev=None):
        import d196_parakeet_realness as m
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import GroupKFold
        self.kind, self.layers, self.m, self.D = kind, layers, m, m.d045()
        Xn = self._x(neg["X"])
        w = np.zeros(len(Xn))
        for j in np.unique(neg["cell"]):
            k = neg["cell"] == j
            wj = self.D.f0_weights(neg["f0"][k], real["f0"])
            w[k] = wj / max(wj.sum(), 1e-12)  # each cell's total weight equal
        w *= len(real["f0"]) / max(w.sum(), 1e-12)  # all negatives together weigh as the real frames
        Xr = self._x(real["P"] if kind == "p" else real["h"])
        X = np.vstack([Xn, Xr])
        y = np.r_[np.zeros(len(Xn)), np.ones(len(Xr))]
        ww = np.r_[w, np.ones(len(Xr))]
        g = np.r_[[f"rec{r}" for r in neg["rec"]], real["speaker"].astype(str)]
        self.model = self._fit(X, y, ww, dev)
        self.real_f0 = real["f0"]
        if outer:
            oof = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, g):
                oof[te] = self._fit(X[tr], y[tr], ww[tr], dev).decision_function(X[te])
            self.auc = float(roc_auc_score(y, oof, sample_weight=ww))
            self.oof_neg, self.oof_real, self.w_neg = oof[y == 0], oof[y == 1], w
            self.real_med = m.wmed(oof[y == 1], np.ones(int(y.sum())))
            self.syn_med = m.wmed(oof[y == 0], w)
        else:
            self.auc = self.model.cv_auc if kind == "p" else np.nan

    def _x(self, X):
        if self.kind == "p":
            return X[:, list(self.layers), :].reshape(len(X), -1).astype(np.float32)
        return X.astype(np.float64)

    def _fit(self, X, y, w, dev):
        if self.kind == "p":
            return self.m.LR(dev).fit(X, y, w)
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegressionCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegressionCV(Cs=8, cv=3, max_iter=2000, scoring="roc_auc")).fit(
            X, y, logisticregressioncv__sample_weight=w)

    def score(self, d):
        X = self._x(d["P"] if self.kind == "p" else d["h"])
        return self.model.decision_function(X), self.D.f0_weights(d["f0"], self.real_f0), self.m._clip_of(d)


LOO = {"noise": NOISES, "source": SOURCES, "solver": SOLVERS}


def score(out: Path):
    import torch
    import d196_parakeet_realness as m
    dev = torch.device(os.environ.get("VA_DEVICE", "cuda"))
    all_cells = CELLS + list(ALWAYS)
    stage1 = json.loads(Path("reports/analysis/d196/stage1.json").read_text(encoding="utf-8"))
    res = {"sets": {}, "cmp": {}, "disc": {}, "cells": {}, "loo": {}}
    lines = ["D-196 stage 2: D_p2 (Parakeet layers 0-5) and D_h2 (teacher v3's h) against the factorial (36 cells and 3 "
             "always-in sets, recipes 0-99, seed 5196, each set weighted equally), refitted per real corpus and sex; "
             "log-odds real, > 0 = real side; comparisons as stage 1", ""]
    kinds = os.environ.get("D196_KINDS", "p,h").split(",")
    sets_cache = {}
    for kind in kinds:
        neg = _neg(out, kind, all_cells)
        for corpus in m.CORPORA:
            real_all = m._real(Path("cache/d196"), kind, corpus)
            for sx in "fm":
                real = {k: v[real_all["sex"] == sx] for k, v in real_all.items()}
                key = f"{kind}2|{corpus}|{sx}"
                m.log(f"fitting D_{kind}2 {corpus} {sx}")
                fd = Fact(kind, neg, real, dev=dev)
                res["disc"][key] = {"auc": fd.auc, "real": fd.real_med, "train_v2_free_negatives": fd.syn_med}
                lines.append(f"D_{kind}2 {corpus} {sx}: CV AUC {fd.auc:.4f}; real {fd.real_med:+.2f}, factorial negatives "
                             f"{fd.syn_med:+.2f}")
                # the factorial's own out-of-fold realness per cell, and each part's main effect
                cm = {}
                for j, c in enumerate(all_cells):
                    k = neg["cell"] == j
                    cm[c] = m.wmed(fd.oof_neg[k], fd.w_neg[k])
                res["cells"][key] = cm
                for part, levels in LOO.items():
                    pos = {"noise": 2, "source": 1, "solver": 0}[part]
                    eff = []
                    for lv in levels:
                        with_ = [v for c, v in cm.items() if not c.startswith("always") and c.split(".")[pos] == lv]
                        without = [v for c, v in cm.items() if not c.startswith("always") and c.split(".")[pos] != lv]
                        eff.append(f"{lv} {np.mean(with_) - np.mean(without):+.2f}")
                    lines.append(f"   main effect, {part}: " + ", ".join(eff))
                scored = {}
                for (exp, s) in m.SETS:
                    kk = (kind, exp, s)
                    if kk not in sets_cache:
                        sets_cache[kk] = m._set(Path("cache/d196"), kind, exp, s, "channel")
                    scored[exp, s] = fd.score(sets_cache[kk])
                    v, w, _ = scored[exp, s]
                    res["sets"][f"{key}|{exp}|{s}"] = m.wmed(v, w)
                for exp, b, a in m.COMPARISONS:
                    rng = np.random.default_rng([m.SEED, 2, len(exp), ord(b), ord(a)])
                    r_ = m.paired(scored[exp, b], scored[exp, a], m._dropped(exp), rng)
                    res["cmp"][f"{key}|{exp}|{b}-{a}"] = r_
                    lines.append(f"   {exp} {b} - {a}: {r_[0]:+.2f} [{r_[1]:+.2f}, {r_[2]:+.2f}] -> {'holds' if r_[3] else 'does not hold'}")
                lines.append("   sets: " + ", ".join(f"{e} {s} {res['sets'][f'{key}|{e}|{s}']:+.1f}" for e, s in m.SETS))
                lines.append("")
                del fd
                torch.cuda.empty_cache()
        # leave-level-out (reported): speechocean762 adults only
        if "p" == kind:
            real_all = m._real(Path("cache/d196"), kind, "so_adult")
            for part, levels in LOO.items():
                pos = {"noise": 2, "source": 1, "solver": 0}[part]
                for lv in levels:
                    keep_cells = [c for c in all_cells if c.startswith("always") or c.split(".")[pos] != lv]
                    negl = _neg(out, kind, keep_cells)
                    for sx in "fm":
                        real = {k: v[real_all["sex"] == sx] for k, v in real_all.items()}
                        fd = Fact(kind, negl, real, outer=False, dev=dev)
                        for exp, b, a in m.COMPARISONS:
                            sb, sa = fd.score(sets_cache[kind, exp, b]), fd.score(sets_cache[kind, exp, a])
                            rng = np.random.default_rng([m.SEED, 3, len(exp), ord(b), ord(a)])
                            res["loo"][f"{part}-{lv}|{sx}|{exp}|{b}-{a}"] = m.paired(sb, sa, m._dropped(exp), rng)
                        del fd
                        torch.cuda.empty_cache()
                    m.log(f"leave out {part} {lv}")
    # the registered flags: stage 2, "the negatives change the answer" (D_p2 against D_p; speechocean762 adults, channel)
    lines.append("Stage 2 flags, 'the negatives change the answer' (D_p2 against D_p; speechocean762 adults, channel; both sexes):")
    for exp, b, a in m.COMPARISONS:
        if "p" not in kinds:
            break
        v2 = all(res["cmp"][f"p2|so_adult|{sx}|{exp}|{b}-{a}"][3] for sx in "fm")
        v1 = all(stage1["cmp"][f"p|so_adult|{sx}|{exp}|{b}-{a}|channel"][3] for sx in "fm")
        lines.append(f"   {exp} {b} - {a}: D_p {'confirmed' if v1 else 'not confirmed'}, D_p2 {'confirmed' if v2 else 'not confirmed'}"
                     f" -> {'RAISED' if v1 != v2 else 'not raised'}")
        if "h" in kinds:
            vh = all(res["cmp"][f"h2|so_adult|{sx}|{exp}|{b}-{a}"][3] for sx in "fm")
            lines.append(f"      reported: D_h2 {'confirmed' if vh else 'not confirmed'}")
    if res["loo"]:
        lines += ["", "Leave-level-out (reported; D_p2 without that level's cells, speechocean762 adults; b - a women / men, Y: holds for both)"]
        for part, levels in LOO.items():
            for lv in levels:
                cells_ = []
                for exp, b, a in m.COMPARISONS:
                    f_, m_ = res["loo"][f"{part}-{lv}|f|{exp}|{b}-{a}"], res["loo"][f"{part}-{lv}|m|{exp}|{b}-{a}"]
                    cells_.append(f"{exp} {b}-{a} {f_[0]:+.2f}/{m_[0]:+.2f} {'Y' if f_[3] and m_[3] else 'n'}")
                lines.append(f"   without {part} {lv:8s}: " + "; ".join(cells_))
    lines += ["", "Out-of-fold realness per cell (D_p2 / D_h2, speechocean762 adults, women / men):"]
    for c in all_cells:
        parts = []
        for kind in kinds:
            parts.append(f"D_{kind}2 " + "/".join(f"{res['cells'][f'{kind}2|so_adult|{sx}'][c]:+.1f}" for sx in "fm"))
        lines.append(f"   {c:28s} " + "  ".join(parts))
    text = "\n".join(lines)
    print(text)
    (out / "stage2.txt").write_text(text + "\n", encoding="utf-8")
    (out / "stage2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, o = sys.argv[1], Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    {"tracks": tracks, "render": render, "features": features, "score": score}[cmd](o)
