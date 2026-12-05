r"""D-188: KL with three sources (Rosenberg, LF with D-187's fix, CHIMERA's pulse) x two tracts (KL's Story-family shapes,
CHIMERA's area functions and nose), on D-186's KL clip recipes, through D-186's realness discriminators. See
decisions.md D-188.

    python d188_parts.py tracks OUT       (CPU: CHIMERA's area functions per clip, $CHIMERA_DRIVER's ktrack mode)
    python d188_parts.py calibrate OUT    (CPU: amendment 1's turbulence gain, calib.json)
    python d188_parts.py render OUT       (CPU: six arms x 160 clips)
    python d188_parts.py checks OUT       (CPU: the three registered checks; exit 1 if any fails)
    python d188_parts.py features OUT     (GPU in short bursts, then CPU: teacher v3's h and measures)
    python d188_parts.py score OUT        (CPU: discriminators, effects, flags)

Every clip is `kl_set.generate(i, D-186's config, seed 5059)` with its draws untouched: the arms only wrap
`interactive.glottal_area_track` (the pulse), `kl.render` (the tract, the turbulence) and, for CHIMERA's source,
`kl_set.aspiration_component` (off), each after the clip's own draws are made, so the rest of the clip is D-186's.
Labels aren't needed, so `kl.frame_labels` is stubbed (its failure path, NaN labels) to save time.
Needs voice-analyser-synth with `chimera_source` and `kl.render(glottal_noise=...)` (local branch chimera-source).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
N_CLIPS = int(os.environ.get("D188_N", 160))
SEED = 5059  # D-186's KL clips
CH_SEED0, PAR_SEED0 = 5188000, 188000
SETS = ("k_ros", "k_lf", "k_chi", "c_ros", "c_lf", "c_chi")
NOISE_GAIN = 3.2e-6 * 10 ** (22.5 / 20)  # CHIMERA's gain raised 22.5 dB (registered); amendment 1 recalibrates it


def noise_gain(out: Path) -> float:
    """Amendment 1: the gain from `calibrate` (calib.json), else the registered one."""
    p = out / "calib.json"
    return json.loads(p.read_text(encoding="utf-8"))["gain"] if p.exists() else NOISE_GAIN
TENSION, BREATH = (0.2, 0.8), (0.0, 0.5)
TURB_REF_DB, TURB_TOL_DB, TURB_CLIPS = -23.8, 3.0, 10
CLOSABLE = True  # CHIMERA's tract: its zero-area sections as rigid closures (KL's closable)
AREA_FLOOR = 0.05  # amendment 1: CHIMERA's tract floored (cm^2) everywhere but the lip end, which can still close
HEARD = {("k_ros", 128), ("k_lf", 26)}  # amendment 2: check 1's KL-tract edge clips, listened to (still reported)
OPEN_MS = 30  # amendment 2: CHIMERA's tract opens no faster than over this (ms); closing unchanged
CHI_ENVELOPE = True  # amendment 1: CHIMERA's whole glottal area (always-open part too) times the clip's voice envelope


def _cfg():
    import d059_realness as d9
    from voice_analyser_synth.synth import kl_set
    return replace(kl_set.KLSetConfig(), synth=replace(d9.synth_config(), p_tube=1.0))


def _d059():
    import d059_realness as d9
    d9.N_CLIPS, d9.SETS = N_CLIPS, SETS
    return d9


# ---------------------------------------------------------------- CHIMERA's tract

def tracks(out: Path):
    from voice_analyser_synth.synth import sampler
    drv = os.environ["CHIMERA_DRIVER"]
    (out / "tracks").mkdir(parents=True, exist_ok=True)
    rows = subprocess.run([drv, "bodylen"], check=True, capture_output=True, text=True).stdout.strip().splitlines()[1:]
    tab = np.array([[float(x) for x in r.split(",")] for r in rows])  # w, length, scale; length falls with w
    cfg = _cfg()

    def one(i):
        meta = out / "tracks" / f"{i:04d}.json"
        if meta.exists():
            return
        v = sampler._voice_and_length(i, cfg.synth, SEED)
        w = float(np.interp(v.length, tab[::-1, 1], tab[::-1, 0]))  # clipped to CHIMERA's range by np.interp
        scale = float(np.interp(w, tab[:, 0], tab[:, 2]))
        subprocess.run([drv, "ktrack", str(CH_SEED0 + i), f"{v.n / 1000 + 0.1:.3f}", f"{w:.4f}", str(out / "tracks" / f"{i:04d}")],
                       check=True, capture_output=True)
        meta.write_text(json.dumps({"kl_length_cm": v.length, "w": w, "scale": scale,
                                    "chimera_length_cm": float(np.interp(w, tab[:, 0], tab[:, 1]))}), encoding="utf-8")

    with ThreadPoolExecutor(int(os.environ.get("D188_WORKERS", "10"))) as ex:
        list(ex.map(one, range(N_CLIPS)))
    print(f"tracks: {N_CLIPS} clips", flush=True)


def chimera_tract(out: Path, i: int, n_frames: int):
    """TubeShapes per 16 kHz hop (each tube at its mean length over the clip), port areas, the port's position (cm),
    and CHIMERA's nose scaled by the body (its 11.4 cm profile, maxillary sinus 14 cm^3 through 0.12 cm^2 x 0.5 cm)."""
    from voice_analyser_synth.synth import kl
    from voice_analyser_synth.synth.branches import Nasal
    from voice_analyser_synth.synth.tube import TubeShape
    meta = json.loads((out / "tracks" / f"{i:04d}.json").read_text(encoding="utf-8"))
    rows = [list(map(float, ln.split(","))) for ln in (out / "tracks" / f"{i:04d}_track.csv").read_text().splitlines() if ln]
    ph_len, or_len = np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows])
    shapes, port = [], []
    for r in rows:
        nph = int(r[4])
        ph, orl = np.array(r[5:5 + nph]), np.array(r[5 + nph:])
        a_ = np.r_[ph, orl]
        if AREA_FLOOR is not None:  # amendment 1: no closure inside the tract; the lip end (last section) may close
            a_[:-1] = np.maximum(a_[:-1], AREA_FLOOR)
        shapes.append(TubeShape(a_, np.r_[np.full(nph, ph_len / nph), np.full(len(orl), or_len / len(orl))], 1.4))
        port.append(r[3])
    if OPEN_MS:  # amendment 2: per 10 ms frame a section grows by at most 1/steps of the area it opens to
        steps = max(1, int(round(OPEN_MS / 10)))
        A = np.array([x.areas for x in shapes])
        for t in range(1, len(A)):
            cap = A[t - 1] + np.maximum(A[t], 0.02) / steps
            A[t] = np.where(A[t] > A[t - 1], np.minimum(A[t], cap), A[t])
        shapes = [TubeShape(a, x.lengths, x.perimeter_factor) for a, x in zip(A, shapes)]
    shapes += [shapes[-1]] * max(0, n_frames - len(shapes))
    port = np.r_[port, [port[-1]] * max(0, n_frames - len(port))]
    k, dx = meta["scale"], kl.section_length()
    n = max(4, int(round(11.4 * k / dx)))
    u = (np.arange(n) + 0.5) / n
    a = np.where(u < 0.18, 2.6, np.where(u < 0.75, 2.0 - 0.6 * (u - 0.18), np.where(u < 0.9, 1.4, 1.0))) * k * k
    nose = Nasal(a, dx, 3.2, int(round(0.45 * n)), 14.0 * k ** 3, 0.12 * k * k, 0.5 * k)
    return shapes[:n_frames], np.maximum(port[:n_frames], 0.0), float(ph_len), nose


# ---------------------------------------------------------------- the arms

def generate(arm: str, i: int, out: Path, noise: bool = True, keep_components: bool = False, gain: float | None = None):
    """Clip i in the given arm: `kl_set.generate` with the arm's swaps wrapped around the clip's own draws."""
    from voice_analyser_synth.synth import chimera_source as cs
    from voice_analyser_synth.synth import interactive, kl, kl_set
    from voice_analyser_synth.synth.voice import _per_sample

    cfg = _cfg()
    tract, source = arm.split("_")
    orig_track, orig_render, orig_asp, orig_labels = interactive.glottal_area_track, kl.render, kl_set.aspiration_component, kl.frame_labels
    chi = {}

    def track_wrap(traj, glottis, sq, rng, *a, **kw):
        if source == "ros":
            if sq is None:  # the clip drew LF: its speed quotient from its own generator, kl_set's range
                sq = float(np.random.default_rng([PAR_SEED0, i, 1]).uniform(*cfg.sq))
            return orig_track(traj, glottis, sq, rng, *a, **kw)
        if source == "lf":
            return orig_track(traj, glottis, None, rng, *a, **kw)
        r = dict(orig_track(traj, glottis, sq, rng, *a, **kw))  # the clip's draws, consumed as always
        g = np.random.default_rng([PAR_SEED0, i, 2])
        tension, breath = float(g.uniform(*TENSION)), float(g.uniform(*BREATH))
        scale = json.loads((out / "tracks" / f"{i:04d}.json").read_text(encoding="utf-8"))["scale"]
        src = replace(cs.ChimeraSource.from_voice(glottis.pressure / cs.CM_H2O, breathiness=breath, tension=tension, body_scale=scale), drift=0.0)
        va = r["va"]
        dp = glottis.pressure * va / (va.max() if va.max() > 0 else 1.0)
        f0 = _per_sample(traj.f0)
        n = len(r["area"])
        r["area"] = cs.area_track(f0[:n], dp[:n], src, 16000.0, seed=PAR_SEED0 + i)["area"]
        if CHI_ENVELOPE:  # as KL's own sources: the glottis closes with the voice envelope (pauses, whisper, onsets)
            r["area"] = r["area"] * (va / (va.max() if va.max() > 0 else 1.0))[:n]
        r["shimmer"] = np.ones_like(r["shimmer"])  # CHIMERA's shimmer is in its area
        chi.update(tension=tension, breathiness=breath)
        return r

    def render_wrap(shapes, ag, pressure, depth, length, **kw):
        if tract == "c":
            nf = len(shapes)
            shapes, port, port_cm, nose = chimera_tract(out, i, nf)
            kw.update(nasal=nose, port_cm=port_cm, port_cm2=port, n_sect=None, closable=CLOSABLE)
        if source == "chi" and noise and kw.get("flow") is None:
            kw["glottal_noise"] = (gain if gain is not None else noise_gain(out), PAR_SEED0 + i)
        return orig_render(shapes, ag, pressure, depth, length, **kw)

    def no_labels(*a, **kw):
        raise RuntimeError("labels not needed (D-188)")

    try:
        interactive.glottal_area_track, kl.render, kl.frame_labels = track_wrap, render_wrap, no_labels
        if source == "chi":
            kl_set.aspiration_component = lambda white, mod, va, voiced, **kw: np.zeros(len(voiced))
        c = kl_set.generate(i, cfg, SEED, keep_components=keep_components)
    finally:
        interactive.glottal_area_track, kl.render, kl_set.aspiration_component, kl.frame_labels = orig_track, orig_render, orig_asp, orig_labels
    return c, chi


def _render_one(args):
    arm, i, out = args
    c, chi = generate(arm, i, out)
    np.savez(out / "clips" / arm / f"{i:04d}.npz", audio=c.audio, voiced=c.labels["voiced"])
    return arm, i, chi


def render(out: Path):
    for s in SETS:
        (out / "clips" / s).mkdir(parents=True, exist_ok=True)
    jobs = [(s, i, out) for s in SETS for i in range(N_CLIPS) if not (out / "clips" / s / f"{i:04d}.npz").exists()]
    params = {}
    with ProcessPoolExecutor(int(os.environ.get("D188_WORKERS", "10"))) as ex:
        for k, (arm, i, chi) in enumerate(ex.map(_render_one, jobs, chunksize=2), 1):
            if chi:
                params[str(i)] = chi
            if k % 80 == 0:
                print(f"rendered {k}/{len(jobs)}", flush=True)
    if params:
        (out / "chimera_params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- turbulence calibration (amendment 1)

def turbulence_ratio(out: Path, i: int, gain: float):
    """c_chi's turbulence minus voice, 1-5 kHz, over clip i's voiced frames (dB); None if it has none."""
    from scipy.signal import butter, sosfilt
    sos = butter(4, [1000, 5000], "band", fs=16000, output="sos")
    on, _ = generate("c_chi", i, out, noise=True, keep_components=True, gain=gain)
    m = np.repeat(on.labels["voiced"], 160)
    if not m.any():
        return None
    off, _ = generate("c_chi", i, out, noise=False, keep_components=True)
    a, b = np.asarray(on.components["voiced"], float), np.asarray(off.components["voiced"], float)
    m = np.pad(m[: len(a)], (0, max(0, len(a) - len(m))))
    return float(10 * np.log10(np.sum(sosfilt(sos, a - b)[m > 0] ** 2) / np.sum(sosfilt(sos, b)[m > 0] ** 2)))


def calibrate(out: Path):
    """Amendment 1: scale the registered gain so the median ratio over the first 10 clips with voiced frames is
    CHIMERA's own -23.8 dB (the turbulence is linear in the gain to first order: one rescale, then one verification
    pass on the same clips, reported)."""
    p = out / "calib.json"
    if p.exists():
        print(p.read_text(encoding="utf-8")); return
    used, r0 = [], []
    i = 0
    while len(used) < TURB_CLIPS and i < N_CLIPS:
        r = turbulence_ratio(out, i, NOISE_GAIN)
        if r is not None:
            used.append(i); r0.append(r)
        i += 1
    m0 = float(np.median(r0))
    gain = NOISE_GAIN * 10 ** ((TURB_REF_DB - m0) / 20)
    r1 = [turbulence_ratio(out, j, gain) for j in used]
    rec = {"clips": used, "gain": gain, "gain_db_over_chimera": 20 * np.log10(gain / 3.2e-6), "median_at_registered": m0,
           "ratios_at_registered": r0, "median_after": float(np.median(r1)), "ratios_after": r1, "next_clip": i}
    p.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))


# ---------------------------------------------------------------- registered checks

def checks(out: Path, before: Path = Path("cache/d187")):
    from voice_analyser_synth.synth import kl
    lines, ok = ["D-188 checks (before any scoring)", ""], True
    crest = lambda x: float(np.abs(x).max() / (np.sqrt(np.mean(x ** 2)) + 1e-20))  # noqa: E731
    ref = np.array([crest(np.load(p)["audio"].astype(float)) for p in sorted((before / "clips" / "kl").glob("*.npz"))])
    lo, hi = ref.min(), ref.max()
    lines.append(f"1. peak / RMS within D-187's KL clips' range [{lo:.2f}, {hi:.2f}]:")
    for s in SETS:
        cf = np.array([crest(np.load(out / "clips" / s / f"{i:04d}.npz")["audio"].astype(float)) for i in range(N_CLIPS)])
        bad = np.flatnonzero((cf < lo) | (cf > hi))
        new = [int(b) for b in bad if (s, int(b)) not in HEARD]
        lines.append(f"   {s}: range [{cf.min():.2f}, {cf.max():.2f}], outside: {len(bad)}" + (f" (clips {bad.tolist()}; not yet heard: {new})" if len(bad) else ""))
        ok &= len(new) == 0
    n_bad, n_frames = 0, 0
    for i in range(N_CLIPS):
        rows = len((out / "tracks" / f"{i:04d}_track.csv").read_text().splitlines())
        shapes, port, port_cm, _ = chimera_tract(out, i, rows)
        areas, _, _, _ = kl._controls(shapes, kl.OVERSAMPLE, None, True)
        nj = kl.port_junction(port_cm, areas.shape[1], kl.section_length())
        closed_below = (areas[:, : nj + 1] == 0.0).any(1)  # closable: closed sections are exactly 0
        n_bad += int(closed_below.sum())
        n_frames += len(closed_below)
    lines.append(f"2. CHIMERA-tract frames with a closure at or below the velum port's junction: {n_bad} of {n_frames}")
    ok &= n_bad == 0
    cal = json.loads((out / "calib.json").read_text(encoding="utf-8"))
    ratios, used, i = [], [], cal["next_clip"]
    while len(ratios) < TURB_CLIPS and i < N_CLIPS:  # amendment 1: the next 10 clips with voiced frames
        r = turbulence_ratio(out, i, cal["gain"])
        if r is not None:
            ratios.append(r); used.append(i)
        i += 1
    med = float(np.median(ratios))
    lines.append(f"3. c_chi turbulence minus voice, 1-5 kHz, voiced frames, clips {used} (after the calibration clips "
                 f"{cal['clips']}; gain {cal['gain_db_over_chimera']:+.1f} dB over CHIMERA's): median {med:+.1f} dB "
                 f"(range {min(ratios):+.1f} to {max(ratios):+.1f}); CHIMERA's own {TURB_REF_DB:+.1f} +/- {TURB_TOL_DB:.0f}")
    ok &= abs(med - TURB_REF_DB) <= TURB_TOL_DB
    lines += ["", "ALL PASSED" if ok else "NOT PASSED: stop before scoring (registered)"]
    text = "\n".join(lines)
    print(text)
    (out / "checks.txt").write_text(text + "\n", encoding="utf-8")
    return ok


# ---------------------------------------------------------------- features and scoring

def features(out: Path):
    _d059().features(out)


def score(out: Path):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d9 = _d059()
    D = d9.d045()
    load = lambda p: {k: v for k, v in np.load(p, allow_pickle=True).items()}  # noqa: E731
    syn, zer, so = load(d9.D045_CACHE / "synth.npz"), load(d9.D045_CACHE / "zeroth.npz"), load(d9.D045_CACHE / "so.npz")
    adult = so["group"] == "adult"
    corpora = {"so_adult": {k: v[adult] for k, v in so.items()}, "zeroth": zer}
    sets = {f"{s}_{c}": load(out / f"{s}_{c}.npz") for s in SETS for c in ("clean", "channel")}
    refs = {"D-187 kl (default mix)_channel": load(Path("cache/d187/kl_channel.npz")),
            "D-186 chimera (own recipe)_channel": load(Path("cache/d186/chimera_channel.npz"))}
    rng = np.random.default_rng(188)
    names = ["H1-H2", "H1-A1", "CPP", "HNR", "tilt", "HF", "jitter", "shimmer", "B1", "B2", "B3"]

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, 0.5 * c[-1])])

    clip_of = lambda d: np.array([int(re.search(r"(\d+)$", str(s)).group(1)) for s in d["speaker"]])  # noqa: E731 (D-059: "<set><i>")
    lines = ["D-188: KL with three sources x two tracts on D-186's KL clip recipes (decision function of D-045's "
             "discriminators, refitted as D-186; log-odds real, > 0 = real side)",
             "per arm: f0-weighted median over frames [95 % bootstrap over clips]; position: 0 = train_v2, 1 = real "
             "(out-of-fold medians); effects paired over clips (one resample shared by all arms, 1000).", ""]
    flags = {}
    for kind in ("h", "a"):
        for cname, d in corpora.items():
            for sx in "fm":
                r = {k: v[d["sex"] == sx] for k, v in d.items()}
                ws = D.f0_weights(syn["f0"], r["f0"])
                model, auc = D.fit_one(D.design(syn, kind), ws, syn["speaker"], D.design(r, kind), r["speaker"])
                X = np.vstack([D.design(syn, kind), D.design(r, kind)])
                y = np.r_[np.zeros(len(syn["f0"])), np.ones(len(r["f0"]))]
                g = np.r_[syn["speaker"], r["speaker"]]
                w = np.r_[ws, np.ones(len(r["f0"]))]
                oof = np.zeros(len(y))
                for tr, te in GroupKFold(5).split(X, y, g):
                    mm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegressionCV(Cs=8, cv=3, max_iter=2000, scoring="roc_auc"))
                    mm.fit(X[tr], y[tr], logisticregressioncv__sample_weight=w[tr])
                    oof[te] = mm.decision_function(X[te])
                real_m, syn_m = wmed(oof[y == 1], np.ones(int(y.sum()))), wmed(oof[y == 0], ws)
                pos = lambda v: (v - syn_m) / (real_m - syn_m)  # noqa: E731
                lines.append(f"D_{kind} {cname} {sx} (CV AUC {auc:.3f}): real {real_m:+.2f}, train_v2 {syn_m:+.2f}")
                for cond in ("channel", "clean"):
                    vals = {}
                    for s in SETS:
                        sd = sets[f"{s}_{cond}"]
                        vals[s] = (model.decision_function(D.design(sd, kind)), D.f0_weights(sd["f0"], r["f0"]), clip_of(sd))
                    by = {s: {c: np.flatnonzero(v[2] == c) for c in range(N_CLIPS)} for s, v in vals.items()}
                    med = {s: wmed(v[0], v[1]) for s, v in vals.items()}
                    boots = {s: [] for s in SETS}
                    for _ in range(1000):
                        pick = rng.integers(0, N_CLIPS, N_CLIPS)
                        for s, v in vals.items():
                            idx = np.concatenate([by[s][c] for c in pick])
                            boots[s].append(wmed(v[0][idx], v[1][idx]))
                    B = {s: np.array(b) for s, b in boots.items()}
                    for s in SETS:
                        lines.append(f"  {s + '_' + cond:16s} {med[s]:+7.2f} [{np.percentile(B[s], 2.5):+.2f}, {np.percentile(B[s], 97.5):+.2f}]  position {pos(med[s]):.2f}")
                    eff = {
                        "CHIMERA - LF": lambda x: 0.5 * ((x["k_chi"] - x["k_lf"]) + (x["c_chi"] - x["c_lf"])),
                        "CHIMERA - Rosenberg": lambda x: 0.5 * ((x["k_chi"] - x["k_ros"]) + (x["c_chi"] - x["c_ros"])),
                        "LF - Rosenberg": lambda x: 0.5 * ((x["k_lf"] - x["k_ros"]) + (x["c_lf"] - x["c_ros"])),
                        "tract (CHIMERA - KL)": lambda x: ((x["c_ros"] - x["k_ros"]) + (x["c_lf"] - x["k_lf"]) + (x["c_chi"] - x["k_chi"])) / 3,
                        "interaction CHIMERA - LF": lambda x: (x["c_chi"] - x["c_lf"]) - (x["k_chi"] - x["k_lf"]),
                        "interaction CHIMERA - Rosenberg": lambda x: (x["c_chi"] - x["c_ros"]) - (x["k_chi"] - x["k_ros"]),
                        "interaction LF - Rosenberg": lambda x: (x["c_lf"] - x["c_ros"]) - (x["k_lf"] - x["k_ros"]),
                    }
                    for en, f in eff.items():
                        e, eb = f(med), f(B)
                        lo, hi = np.percentile(eb, 2.5), np.percentile(eb, 97.5)
                        holds = e >= 1.0 and lo > 0
                        neg = -e >= 1.0 and hi < 0
                        lines.append(f"  effect {en:32s} {e:+6.2f} [{lo:+.2f}, {hi:+.2f}]" + ("  holds" if holds else "") + ("  holds reversed" if neg else ""))
                        if kind == "h" and cname == "so_adult" and cond == "channel":
                            flags[sx, en] = (holds, neg)
                    if cond == "channel":
                        for rn, rd in refs.items():
                            v = model.decision_function(D.design(rd, kind))
                            m = wmed(v, D.f0_weights(rd["f0"], r["f0"]))
                            lines.append(f"  reference {rn:40s} {m:+7.2f}  position {pos(m):.2f}")
                lines.append("")
    lines.append("Flags (speechocean762 adults, D_h channel; an effect holds at >= +1 log-odds with its 95 % interval above 0):")
    for sx in "fm":
        who = "women" if sx == "f" else "men"
        c = flags[sx, "CHIMERA - LF"][0] and flags[sx, "CHIMERA - Rosenberg"][0]
        lines.append(f"  {who}: CHIMERA's source matters: {'RAISED' if c else 'not raised'}; "
                     f"LF over Rosenberg: {'RAISED' if flags[sx, 'LF - Rosenberg'][0] else 'not raised'}; "
                     f"Rosenberg over LF: {'RAISED' if flags[sx, 'LF - Rosenberg'][1] else 'not raised'}; "
                     f"tract matters: {'RAISED' if flags[sx, 'tract (CHIMERA - KL)'][0] else 'not raised'}")
    lines += ["", "Measures (median over frames, unweighted): " + "  ".join(names)]
    allsets = {"real so_adult": corpora["so_adult"], "real zeroth": zer, **{k: v for k, v in sets.items() if k.endswith("channel")}, **refs}
    for sname, d in allsets.items():
        m = np.column_stack([d["meas"], d["B"]])
        lines.append(f"  {sname:36s} " + "  ".join(f"{np.nanmedian(m[:, j]):7.2f}" for j in range(m.shape[1])))
    p = out / "chimera_params.json"
    if p.exists():
        pr = json.loads(p.read_text(encoding="utf-8"))
        t = np.array([v["tension"] for v in pr.values()]); b = np.array([v["breathiness"] for v in pr.values()])
        lines.append(f"\nCHIMERA source draws: tension {t.min():.2f}-{t.max():.2f} (median {np.median(t):.2f}), breathiness {b.min():.2f}-{b.max():.2f} (median {np.median(b):.2f})")
    text = "\n".join(lines)
    print(text)
    (out / "d188.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "checks":
        sys.exit(0 if checks(out) else 1)
    {"tracks": tracks, "calibrate": calibrate, "render": render, "features": features, "score": score}[cmd](out)
