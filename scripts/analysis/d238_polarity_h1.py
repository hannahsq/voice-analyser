r"""Exploratory, after D-238's result: polarity by the first harmonic. Below F1 the tract adds little phase, so the
integrated radiated pressure's first harmonic is in phase with the glottal flow's. Synthetic: its phase against the
true area's (flow follows area). Real (Saarbrücken healthy dev, /a/ /i/ /u/ normal pitch): against the negated EGG
(contact high while the glottis is closed), the EGG's sign set by `egg_instants`' polarity (contact up). Physical
polarity gives angles near 0; an inverted recording or render, near 180 degrees."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d223_area_pulse_probe as P  # noqa: E402


def h1(x, f0, fs, n0, n1):
    t = np.arange(n0, n1) / fs
    return np.sum((x[n0:n1] - x[n0:n1].mean()) * np.exp(-2j * np.pi * f0 * t))


def synthetic(n=45):
    me = P._meta("eval")
    out = []
    for i in np.flatnonzero(me["valid"])[:n]:
        d9 = P._d9(P.SETS["eval"][0])
        d = d9._draw(int(i))
        area, y, _, _, _ = d9.make_clip(d)
        fs = int(P.FS)
        ip = np.cumsum(np.asarray(y, float))
        a0, a1 = int(0.3 * fs), int(0.85 * fs)
        out.append(np.degrees(np.angle(h1(ip, d["f0"], fs, a0, a1) / h1(np.asarray(area, float), d["f0"], fs, a0, a1))))
    return np.array(out)


def real():
    import d238_prereg as G
    from voice_analyser_bench.eval.closed_phase import egg_instants
    out = []
    for a, person, sex in G.recordings():
        for v in G.VOWELS:
            x, fs = G.read_nsp(G.ROOT / a / "vowels" / f"{a}-{v}_n.nsp")
            egg, _ = G.read_nsp(G.ROOT / a / "vowels" / f"{a}-{v}_n-egg.egg")
            e = egg_instants(egg, fs)
            if len(e["gci"]) < 20:
                continue
            f0 = float(np.median(fs / (e["next_gci"] - e["gci"])))
            n0, n1 = int(0.25 * len(x)), int(0.75 * len(x))
            ip = np.cumsum(x - x.mean())
            ref = -e["polarity"] * egg
            out.append(np.degrees(np.angle(h1(ip, f0, fs, n0, n1) / h1(ref, f0, fs, n0, n1))))
    return np.array(out)


def summary(tag, ang):
    print(f"{tag}: {len(ang)} clips; |angle| < 90 deg in {int((np.abs(ang) < 90).sum())}; median angle {np.median(ang):+.0f} deg;"
          f" quartiles {np.percentile(ang, 25):+.0f} / {np.percentile(ang, 75):+.0f}")


def plot(syn, rea, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    bins = np.arange(-180, 181, 15)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    for ax, ang, col, title in ((axes[0], syn, "#257de0", f"Synthetic training-style clips ({len(syn)}): pressure against glottal area"),
                                (axes[1], rea, "#f47230", f"Saarbrücken healthy dev ({len(rea)} vowels): pressure against EGG contact, inverted")):
        ax.hist(ang, bins=bins, color=col, edgecolor="white", linewidth=2)
        for x in (-180, 0, 180):
            ax.axvline(x, color=ink2, linewidth=1, linestyle=(0, (2, 3)))
        ax.set_title(title, loc="left", fontsize=10, color=ink)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(ink2)
        ax.tick_params(colors=ink2, labelsize=9, length=0)
        ax.set_ylabel("clips", color=ink2, fontsize=9)
        ax.annotate(f"median {np.median(ang):+.0f}°", xy=(np.median(ang), ax.get_ylim()[1] * 0.92), ha="center",
                    fontsize=9, color=ink)
    axes[1].set_xticks([-180, -90, 0, 90, 180])
    axes[1].set_xlabel("First-harmonic phase of the integrated pressure against the glottal reference (degrees)\n"
                       " 0° = physical polarity, ±180° = inverted", fontsize=9, color=ink2)
    fig.suptitle("The recordings' polarity is opposite to the synthetic clips'", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"figure: {out}")


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "reports/analysis/d238"
    cache = Path(__file__).resolve().parents[2] / "cache/d238/polarity_h1.npz"
    if cache.exists():
        z = np.load(cache)
        syn, rea = z["syn"], z["rea"]
    else:
        syn, rea = synthetic(), real()
        np.savez(cache, syn=syn, rea=rea)
    summary("synthetic (integrated pressure against area)", syn)
    summary("real (integrated pressure against -EGG)", rea)
    plot(syn, rea, out / "polarity_h1.png")
