r"""Two descriptive checks after D-186 / D-187 (no decision; Hannah's questions of 2026-12-05): why do the synthetic
sets look less real against Zeroth than against speechocean762?

    python realness_cross.py spectra OUT     long-term spectra of voiced frames: Zeroth's test speakers and
                                             speechocean762's adults (the corpora D-045 drew its real frames from),
                                             per sex, beside D-186's synthetic sets (kl, tube, chimera) and D-187's kl
    python realness_cross.py cross OUT       D-045's discriminators (refitted, as D-186) for one corpus applied to the
                                             other corpus's real frames of the same sex

Spectra: per file, 32 ms Hann frames every 10 ms at 16 kHz, kept if within 30 dB of the file's loudest frame and
periodic (normalised autocorrelation peak >= 0.5 at 2.5-14 ms); each frame's dB spectrum taken re its 0-1 kHz peak;
the median of the frames' dB spectra per file, the median over a speaker's files (up to 20), then the mean over
speakers (each speaker counts once). Synthetic clips: the same
frame rule, each clip as a speaker. Native sample rates are reported (everything is analysed at 16 kHz).
Zeroth: speaker ids and recorded sex only, from AUDIO_INFO's SPEAKERID, SEX and DATASET columns (D-045's reader).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
FS, W, HOP = 16000, 512, 160
F = np.fft.rfftfreq(W, 1 / FS)


def voiced_spectrum(x):
    """Median over voiced frames of each frame's dB spectrum re its 0-1 kHz peak (None if no frames), and the count.
    (A linear mean of peak-normalised spectra was swamped by a few frames with a tiny low-frequency peak.)"""
    if len(x) < W:
        return None, 0
    fr = np.lib.stride_tricks.sliding_window_view(x, W)[::HOP]
    e = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-20)
    keep = e > e.max() - 30
    rows = []
    win = np.hanning(W)
    lo, hi = int(0.0025 * FS), int(0.014 * FS)
    for f in fr[keep]:
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[W - 1:]
        if ac[0] <= 0 or ac[lo:hi].max() / ac[0] < 0.5:
            continue
        p = np.abs(np.fft.rfft(f * win)) ** 2
        pk = p[F <= 1000].max()
        if pk <= 0:
            continue
        rows.append(10 * np.log10(p / pk + 1e-12))
    return (np.median(rows, 0) if rows else None), len(rows)


def _read16(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(path)
    x = x if x.ndim == 1 else x.mean(1)
    return (resample_poly(x, FS, sr) if sr != FS else x), sr


def spectra(out: Path):
    import d045_discriminator as d45

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1205)
    groups, rates = {}, {}
    zsx = d45.zeroth_speakers()
    zfiles = {s: sorted((d45.ZEROTH / "test_data_01").glob(f"*/{s}/*.flac")) for s in zsx}
    so = d45.so_speakers()
    sfiles = {s: sorted((d45.SO / "WAVE" / s).glob("*.WAV")) for s, (sx, a) in so.items() if a >= 18}
    for corpus, files, sexof in (("zeroth", zfiles, lambda s: zsx[s]), ("so_adult", sfiles, lambda s: so[s][0])):
        for s, fl in files.items():
            if not fl:
                continue
            acc, nf = [], 0
            for f in rng.permutation(fl)[:20]:
                x, sr = _read16(str(f))
                rates.setdefault(corpus, set()).add(sr)
                sp, n = voiced_spectrum(x)
                if sp is not None:
                    acc.append(sp)
                    nf += n
            if nf:
                groups.setdefault(f"{corpus} {sexof(s)}", []).append(np.median(acc, 0))
    for name, d in (("kl (D-186)", Path("cache/d186/clips/kl")), ("kl fixed (D-187)", Path("cache/d187/clips/kl")),
                    ("tube (D-186)", Path("cache/d186/clips/tube")), ("chimera (D-186)", Path("cache/d186/clips/chimera"))):
        for p in sorted(d.glob("*.npz")):
            sp, n = voiced_spectrum(np.load(p)["audio"].astype(float))
            if sp is not None:
                groups.setdefault(name, []).append(sp)
    lines = [__doc__.strip().split("\n\n")[0], "", f"native sample rates: {({k: sorted(v) for k, v in rates.items()})}", "",
             "level re the 0-1 kHz peak (dB; band means of the dB spectrum), mean over speakers or clips; HF = mean 4-7 kHz; n = speakers or clips"]
    bands = [(1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 6000), (6000, 7000), (7000, 7800)]
    lines.append(f"{'':22s} {'n':>4s} " + " ".join(f"{a // 1000}-{b / 1000:g}k".rjust(7) for a, b in bands) + "      HF   tilt 1-4k")
    curves = {}
    for name, sps in groups.items():
        m = np.mean(sps, 0)  # dB
        curves[name] = m
        bl = [m[(F >= a) & (F < b)].mean() for a, b in bands]
        hf = m[(F >= 4000) & (F < 7000)].mean()
        sel = (F >= 1000) & (F <= 4000)
        tilt = np.polyfit(np.log2(F[sel]), curves[name][sel], 1)[0]
        lines.append(f"{name:22s} {len(sps):4d} " + " ".join(f"{v:7.1f}" for v in bl) + f"  {hf:6.1f}   {tilt:+6.1f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    sty = {"zeroth f": ("#D55E00", "-"), "zeroth m": ("#D55E00", "--"), "so_adult f": ("#0072B2", "-"), "so_adult m": ("#0072B2", "--"),
           "kl (D-186)": ("#999999", ":"), "kl fixed (D-187)": ("#000000", ":"), "tube (D-186)": ("#E69F00", ":"), "chimera (D-186)": ("#CC79A7", ":")}
    k = 7
    for name, c in curves.items():
        col, ls = sty.get(name, ("#009E73", "-"))
        ax.plot(F / 1000, np.convolve(c, np.ones(k) / k, "same"), color=col, ls=ls, lw=2 if "zeroth" in name or "so_" in name else 1.6, label=name)
    ax.set_xlim(0, 8); ax.set_ylim(-70, 5); ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlabel("kHz"); ax.set_ylabel("dB re the 0-1 kHz peak")
    ax.set_title("Long-term spectra of voiced frames: real corpora (solid women, dashed men) and the synthetic sets (dotted)", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.savefig(out / "spectra.png", dpi=110)
    (out / "spectra.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cross(out: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d059_realness as d9

    D = d9.d045()
    load = lambda p: {k: v for k, v in np.load(p, allow_pickle=True).items()}  # noqa: E731
    syn, zer, so = load(d9.D045_CACHE / "synth.npz"), load(d9.D045_CACHE / "zeroth.npz"), load(d9.D045_CACHE / "so.npz")
    adult = so["group"] == "adult"
    corpora = {"zeroth": zer, "so_adult": {k: v[adult] for k, v in so.items()}}
    lines = ["Cross-corpus scoring: D-045's discriminators (synthetic train_v2 channel frames against one corpus's real "
             "frames, per sex; refitted as D-186) applied to the other corpus's real frames of the same sex.",
             "Median log-odds real (unweighted over frames); position: 0 = train_v2 (out-of-fold median), 1 = the "
             "discriminator's own real corpus (out-of-fold median). Own-corpus rows are out-of-fold; cross rows use "
             "the model fitted on all of its own data.", ""]
    for kind in ("h", "a"):
        for sx in "fm":
            for own, other in (("zeroth", "so_adult"), ("so_adult", "zeroth")):
                d = corpora[own]
                r = {k: v[d["sex"] == sx] for k, v in d.items()}
                o = {k: v[corpora[other]["sex"] == sx] for k, v in corpora[other].items()}
                ws = D.f0_weights(syn["f0"], r["f0"])
                model, auc = D.fit_one(D.design(syn, kind), ws, syn["speaker"], D.design(r, kind), r["speaker"])
                from sklearn.impute import SimpleImputer
                from sklearn.linear_model import LogisticRegressionCV
                from sklearn.model_selection import GroupKFold
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler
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
                real_m, syn_m = np.median(oof[y == 1]), np.median(oof[y == 0])
                xo = model.decision_function(D.design(o, kind))
                cm = np.median(xo)
                spk = np.unique(o["speaker"])
                per_spk = np.array([np.median(xo[o["speaker"] == s]) for s in spk])
                pos = lambda v: (v - syn_m) / (real_m - syn_m)  # noqa: E731
                lines.append(f"D_{kind} {sx}, fitted on {own} (CV AUC {auc:.3f}): train_v2 {syn_m:+.2f}, {own} real {real_m:+.2f}; "
                             f"{other} real {cm:+.2f} (position {pos(cm):.2f}; {np.mean(xo > 0) * 100:.0f} % of frames on the "
                             f"real side; per speaker, median position {np.median(pos(per_spk)):.2f}, lowest {pos(per_spk).min():.2f}, "
                             f"{len(spk)} speakers)")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cross.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"spectra": spectra, "cross": cross}[sys.argv[1]](Path(sys.argv[2]))
