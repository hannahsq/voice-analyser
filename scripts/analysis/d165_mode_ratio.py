"""D-165: when a low voice's F2 drops to F3 (D-138's definition), is the F2 head's posterior a near-tie between the right
and the wrong candidate, or does the wrong one dominate? Inference only (CPU) on a recording session outside the repo;
every per-take number goes to OUT (outside the repo, e.g. runs/d165_private/), and stdout carries only aggregates.

    python scripts/analysis/d165_mode_ratio.py run REC OUT FILES [MODEL ...]   -> OUT/<model>.json
    python scripts/analysis/d165_mode_ratio.py report OUT                       -> OUT/d165.txt (aggregates printed)

REC holds the session's manifest.csv and recordings; FILES is a comma-separated list of the recordings to use. The takes
and the Praat reference are D-138's (`_load`, `_praat`), unchanged.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = {"v3.1": ("d040_5b_s1_b20k", "d040_5b_s2_b20k"), "D-160": ("d160_s1", "d160_s2")}
WIN_CENTS = 100.0
NEAR, DOMINATED = 0.5, 0.2
MIN_FRAMES, MIN_TAKES = 50, 2
N_BOOT = 2000


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/analysis/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _analyse_with_logits(model, y, dev):
    """`infer.analyse` (windows and all), keeping the formant heads' logits per frame."""
    from vocal_analysis.models import infer

    orig = infer.decode_outputs

    def keep(out):
        res = orig(out)
        res["formant_logits"] = out["formant_logits"]
        return res

    infer.decode_outputs = keep
    try:
        return infer.analyse(model, y.astype(np.float32), dev)
    finally:
        infer.decode_outputs = orig


def _peak(p, centres, hz):
    """Highest posterior value within +-WIN_CENTS of hz."""
    near = np.abs(1200.0 * np.log2(centres / hz)) <= WIN_CENTS
    return float(p[near].max()) if near.any() else 0.0


def cmd_run(rec: Path, out: Path, files: list[str], models: list[str]) -> None:
    import torch

    from vocal_analysis.models.bins import FORMANT_AXIS
    from vocal_analysis.models.infer import load_teacher

    d138 = _mod("d138_real_balance")
    torch.set_num_threads(6)
    dev = torch.device("cpu")
    centres = FORMANT_AXIS.centres_hz
    takes = d138._load(rec, files)
    refs = {}
    for name, r, y in takes:
        F, _ = d138._praat(y)
        if np.all(np.isfinite(F[:3])):
            refs[name] = F
    out.mkdir(parents=True, exist_ok=True)
    for m in models:
        dst = out / f"{m}.json"
        if dst.exists():
            continue
        md = load_teacher(str(ROOT / f"runs/{m}/ckpt_last.pt"), dev)[0]
        res = []
        for name, r, y in takes:
            if name not in refs:
                continue
            F = refs[name]
            a = _analyse_with_logits(md, y, dev)
            s = d138._mid(len(a["voiced_p"]))
            v = a["voiced_p"][s] > 0.5
            fm, lg = a["formants"][s][v], a["formant_logits"][s][v]
            ok = np.all(np.isfinite(fm[:, :2]), 1)
            fm, lg = fm[ok], lg[ok]
            drop = np.abs(np.log(fm[:, 1] / F[2])) < np.abs(np.log(fm[:, 1] / F[1]))
            f1_shift = np.abs(np.log(fm[:, 0] / F[1])) < np.abs(np.log(fm[:, 0] / F[0]))
            p2 = np.exp(lg[:, 1] - lg[:, 1].max(-1, keepdims=True))
            p2 /= p2.sum(-1, keepdims=True)
            # dropped frames: the right candidate (Praat F2) against the chosen one (the decoded F2, near F3)
            # kept frames (context): the runner-up near Praat F3 against the chosen one (near F2)
            ratio = [(_peak(p, centres, F[1] if d else F[2]) / max(_peak(p, centres, f2), 1e-12))
                     for p, f2, d in zip(p2, fm[:, 1], drop)]
            res.append({"take": name, "vowel": r["item"], "condition": r["condition"], "f0": float(r["f0_median_hz"]),
                        "praat": [float(x) for x in F[:3]], "n": int(len(drop)), "drop": drop.astype(int).tolist(),
                        "f1_shift": f1_shift.astype(int).tolist(), "ratio": [min(float(x), 1.0) for x in ratio]})
        dst.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print(m, "done", flush=True)


def _lower_condition(T):
    """The session's lower target pitch: the condition whose takes have the lower median f0 (from the manifest)."""
    conds = sorted({t["condition"] for t in T}, key=lambda c: np.median([t["f0"] for t in T if t["condition"] == c]))
    assert len(conds) == 2, conds
    return conds[0]


def _stats(takes):
    """Dropped frames' ratios pooled over takes, with each take's ratios kept for the bootstrap."""
    per = [np.array(t["ratio"])[np.array(t["drop"], bool)] for t in takes]
    per = [x for x in per if len(x)]
    allr = np.concatenate(per) if per else np.array([])
    return per, allr


def cmd_report(out: Path) -> None:
    rng = np.random.default_rng(165)
    L = ["D-165: the F2 head's posterior on dropped frames (read F2 nearer Praat F3 than Praat F2; D-138's definition)",
         f"ratio r = peak within +-{WIN_CENTS:g} cents of Praat F2 / peak within +-{WIN_CENTS:g} cents of the decoded F2;",
         f"near-tie r >= {NEAR}, dominated r <= {DOMINATED}; a seed needs >= {MIN_FRAMES} dropped frames in >= {MIN_TAKES} takes",
         ""]
    verdicts = {}
    for fam, ms in FAMILIES.items():
        bands = []
        for m in ms:
            T = json.loads((out / f"{m}.json").read_text(encoding="utf-8"))
            low = _lower_condition(T)
            for label, sel in (("lower pitch (deciding)", lambda t: t["condition"] == low),
                               ("higher pitch (reported)", lambda t: t["condition"] != low)):
                tk = [t for t in T if sel(t)]
                per, r = _stats(tk)
                n_all = sum(t["n"] for t in tk)
                kept = np.concatenate([np.array(t["ratio"])[~np.array(t["drop"], bool)] for t in tk]) if tk else np.array([])
                f1s = np.concatenate([np.array(t["f1_shift"])[np.array(t["drop"], bool)] for t in tk]) if tk else np.array([])
                line = f"  {fam:6s} {m:18s} {label:24s} dropped {len(r):5d} of {n_all:5d} frames in {len(per)} takes"
                if len(r):
                    med = float(np.median(r))
                    boot = [np.median(np.concatenate([per[i] for i in rng.integers(0, len(per), len(per))])) for _ in range(N_BOOT)]
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    line += (f"; median r {med:.2f} [{lo:.2f}, {hi:.2f}] (bootstrap over takes); share r >= {NEAR}: "
                             f"{np.mean(r >= NEAR):.0%}, r <= {DOMINATED}: {np.mean(r <= DOMINATED):.0%}; F1 also shifted "
                             f"on {np.mean(f1s):.0%}")
                if len(kept):
                    line += f"; kept frames' runner-up (Praat F3) median r {np.median(kept):.2f}"
                L.append(line)
                if label.startswith("lower"):
                    if len(r) < MIN_FRAMES or len(per) < MIN_TAKES:
                        bands.append("too few")
                    else:
                        med = float(np.median(r))
                        bands.append("near-ties (decoder-addressable)" if med >= NEAR else
                                     "the wrong mode dominates (model-side)" if med <= DOMINATED else "mixed")
        verdicts[fam] = bands[0] if len(set(bands)) == 1 else "seeds disagree (" + " / ".join(bands) + ")"
        L.append("")
    L.append("Readings (lower pitch, both seeds):")
    L += [f"  {fam}: {v}" for fam, v in verdicts.items()]
    (out / "d165.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    if a and a[0] == "run" and len(a) >= 4:
        cmd_run(Path(a[1]), Path(a[2]), a[3].split(","), a[4:] or [m for ms in FAMILIES.values() for m in ms])
    elif a and a[0] == "report" and len(a) == 2:
        cmd_report(Path(a[1]))
    else:
        raise SystemExit(__doc__)
