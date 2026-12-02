r"""D-170, post hoc (deciding nothing): why the KL-fitted murmur probe doesn't transfer to real speech.

1. Reverse transfer: the probe fitted on Common Voice Korean (all speakers, nasal against vowel frames, the C D-170
   picked) scored on KL's held-out frames (closed against open).
2. Band levels: per frame, the VQT input's mean dB in 40-300 Hz, 300-1000, 1000-3000 and 3000-8000 Hz, relative to the
   frame's overall mean; murmur minus vowel medians in KL and in Common Voice. Plus the overall frame level
   (murmur minus vowel, dB).

    python d170_post.py OUT_TXT
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BANDS = ((40, 300), (300, 1000), (1000, 3000), (3000, 8000))


def main(out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d170_murmur_probe as d
    from vocal_analysis.features.vqt import bin_frequencies

    res = json.loads(Path("reports/analysis/d170/d170.json").read_text(encoding="utf-8"))
    va = d._kl_frames("val")
    cv = json.loads((d.CACHE / "cv_labels.json").read_text(encoding="utf-8"))
    cls = np.concatenate([np.array(r["cls"], int) for r in cv])
    spk = np.concatenate([[r["speaker"]] * len(r["frames"]) for r in cv])
    inp = np.load(d.CACHE / "input.npz")
    f = bin_frequencies()
    lines = ["D-170 post hoc (deciding nothing)"]
    for name in d.MODELS:
        F = np.load(d.CACHE / f"feat_{name}.npz")
        for feat in ("trunk", "input"):
            Xcv = (F["cv_h"] if feat == "trunk" else inp["cv_v"]).astype(np.float32)
            Xva = (F["kl_val_h"] if feat == "trunk" else inp["kl_val_v"]).astype(np.float32)
            ok = np.isfinite(Xcv).all(1) & (F["cv_vp"] > 0.5) & np.isin(cls, (0, 1))
            idx = np.flatnonzero(ok)
            idx = np.sort(np.random.default_rng(5).choice(idx, min(80000, len(idx)), replace=False))
            m, _ = d._fit(Xcv[idx], (cls[idx] == 1).astype(int), spk[idx], Cs=(res[name][feat]["C"],))
            okv = va["use"] & np.isfinite(Xva).all(1)
            a = d._auc(va["y"][okv], m.decision_function(Xva[okv]))
            lines.append(f"{name} {feat}: CV-fitted probe on KL held-out, closed vs open: AUC {a:.3f} "
                         f"(KL-fitted on CV was {res[name][feat]['transfer_auc']:.3f})")
    vp = np.load(d.CACHE / f"feat_{d.MODELS[1]}.npz")["cv_vp"]

    def bands(V):
        V = V.astype(np.float32)
        mean = V.mean(1)
        return mean, np.stack([V[:, (f >= lo) & (f < hi)].mean(1) - mean for lo, hi in BANDS], 1)

    kv, kb = bands(inp["kl_val_v"])
    okv = va["use"] & np.isfinite(kv)
    cvv, cvb = bands(inp["cv_v"])
    okc = np.isfinite(cvv) & (vp > 0.5)
    lab = " / ".join(f"{lo}-{hi}" for lo, hi in BANDS)
    for tag, lev, b, mur, vow in (("KL", kv, kb, okv & (va["y"] == 1), okv & (va["y"] == 0)),
                                  ("CV", cvv, cvb, okc & (cls == 1), okc & (cls == 0))):
        dl = np.median(lev[mur]) - np.median(lev[vow])
        db = np.median(b[mur], 0) - np.median(b[vow], 0)
        lines.append(f"{tag}: murmur minus vowel, overall level {dl:+.1f} dB; band shape ({lab} Hz, re frame mean) "
                     + " ".join(f"{x:+.1f}" for x in db) + " dB")
    print("\n".join(lines))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
