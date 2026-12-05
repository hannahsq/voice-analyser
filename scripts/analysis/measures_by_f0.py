"""Source measures per f0 bin (post hoc, descriptive; 2026-12-05, during the review of source-spectrum decisions after
D-189's registration): D-059's measures (H1-H2, tilt, HF) for D-188's six arms, D-186's CHIMERA renders, train_v2 and the
real corpora; and D-062's eight arms' tilt (channel condition throughout, medians over frames).

D-062's and D-188's measure comparisons are unweighted over frames, and clips at train_v2's synth config have 43-49 % of
their frames at f0 >= 350 Hz against none of the real corpora's, so their pooled tilt, HF and H1-H2 mix f0 with source
(D-061 found the same for H1-H2). The discriminators' realness is f0-weighted and isn't affected.

    python scripts/analysis/measures_by_f0.py   -> reports/analysis/measures_by_f0/measures_by_f0.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
BINS = [(80, 130), (130, 180), (180, 250), (250, 350), (350, 2000)]


def main():
    import d059_realness as d9
    load = lambda p: {k: v for k, v in np.load(p, allow_pickle=True).items()}  # noqa: E731
    so = load(d9.D045_CACHE / "so.npz")
    so = {k: v[so["group"] == "adult"] for k, v in so.items()}
    sets = {"real speechocean762 adults": so, "real zeroth test": load(d9.D045_CACHE / "zeroth.npz"),
            "train_v2": load(d9.D045_CACHE / "synth.npz")}
    for s in ("k_ros", "k_lf", "k_chi", "c_ros", "c_lf", "c_chi"):
        sets[f"D-188 {s}"] = load(Path("cache/d188") / f"{s}_channel.npz")
    sets["D-186 chimera (own recipe)"] = load(Path("cache/d186/chimera_channel.npz"))
    lines = [__doc__.strip().split("\n\n")[0], "",
             "median [frames] per f0 bin (Hz); '-' under 30 frames. Both sexes pooled.", ""]
    for s, d in sets.items():
        lines.append(f"{s}: {len(d['f0'])} frames, f0 median {np.median(d['f0']):.0f} Hz, share >= 350 Hz {np.mean(d['f0'] >= 350):.2f}")
    for j, name in ((0, "H1-H2 (dB, uncorrected)"), (4, "tilt (dB/oct)"), (5, "HF (dB)")):
        lines += ["", f"{name:30s}" + "".join(f"{f'{a}-{b}' if b < 2000 else f'>= {a}':>17s}" for a, b in BINS)]
        for s, d in sets.items():
            f0, m = d["f0"], d["meas"][:, j]
            row = ""
            for a, b in BINS:
                k = (f0 >= a) & (f0 < b) & np.isfinite(m)
                row += f"{np.median(m[k]):+8.1f} [{k.sum():5d}]" if k.sum() >= 30 else f"{'-':>17s}"
            lines.append(f"  {s:28s}{row}")
    lines += ["", "D-062's arms (cache/d062; channel tilt, dB/oct): pooled | per f0 bin as above"]
    for f in sorted(Path("cache/d062").glob("*.npz")):
        if f.stem.endswith("_disc"):
            continue
        d = np.load(f, allow_pickle=True)
        k0 = d["cond"] == "channel"
        f0, t = d["f0"][k0], d["tilt"][k0]
        row = ""
        for a, b in BINS:
            k = (f0 >= a) & (f0 < b) & np.isfinite(t)
            row += f"{np.median(t[k]):+8.1f} [{k.sum():5d}]" if k.sum() >= 30 else f"{'-':>17s}"
        lines.append(f"  {f.stem:18s} {np.nanmedian(t):+5.1f} |{row}   share >= 350 Hz {np.mean(f0 >= 350):.2f}")
    text = "\n".join(lines)
    print(text)
    Path("reports/analysis/measures_by_f0/measures_by_f0.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
