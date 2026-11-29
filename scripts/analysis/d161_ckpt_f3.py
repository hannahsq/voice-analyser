"""D-161, exploratory (after the result): when does F3 at B3 600 recover? D-156's part B on the saved checkpoints of
5b (step 16000, the common start), D-160 (17000-20000: the 4000-step decay on train_v2w, no source loss) and D-161's
arms Z and E (17000-24000: 4000 constant steps then the decay, with the source loss). CPU, inference only.

    python scripts/analysis/d161_ckpt_f3.py run RUN[,RUN...]   -> cache/d161/ckpt/d156_<run>@<step>.json
    python scripts/analysis/d161_ckpt_f3.py report             -> reports/analysis/d161/ckpt_f3.txt
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache/d161/ckpt"
STEPS = {"d040_5b_s1": [16000], "d040_5b_s2": [16000],
         **{f"d160_s{s}": list(range(17000, 20001, 1000)) for s in (1, 2)},
         **{f"d161_{a}_s{s}": list(range(17000, 24001, 1000)) for a in ("zero", "env") for s in (1, 2)}}


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/analysis/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _ckpt(run, step):
    p = ROOT / f"runs/{run}/ckpt_{step:06d}.pt"
    return p if p.exists() else ROOT / f"runs/{run}/ckpt_last.pt"


def cmd_run(runs):
    import torch

    from vocal_analysis.models.infer import load_teacher

    torch.set_num_threads(6)
    dev = torch.device("cpu")
    d160 = _mod("d160_score")
    d160.CACHE = CACHE
    CACHE.mkdir(parents=True, exist_ok=True)
    for run in runs:
        for step in STEPS[run]:
            md = load_teacher(str(_ckpt(run, step)), dev)[0]
            d160._d156_grid(f"{run}@{step}", md, dev)
            print(run, step, flush=True)


def cmd_report():
    d156 = _mod("d156_upper_bw")
    lines = ["D-161, exploratory (after the result): D-156 part B (B2 90) at each saved checkpoint.",
             "Cells: dropped-formant failure share / median F3 (B3 steps) or F4 (B4 steps) |error| (c), over the grid's clips.",
             "5b at 16000 is the common start; D-160 decays 16000-20000; D-161's arms hold 16000-20000 and decay 20000-24000.", ""]
    res = {}
    for run, steps in STEPS.items():
        for step in steps:
            p = CACHE / f"d156_{run}@{step}.json"
            if not p.exists():
                continue
            G = json.loads(p.read_text(encoding="utf-8"))
            cells, row = [], {}
            for kk, bs in d156.STEPS.items():
                for b in bs:
                    rr = [g for g in G if g["k"] == kk and g["b"] == b]
                    f, e = float(np.mean([g["fail"] for g in rr])), float(np.median([g[f"e{kk}"] for g in rr]))
                    row[f"B{kk} {b:g}"] = [f, e]
                    cells.append(f"B{kk} {b:.0f}: {f:.2f}/{e:.0f}")
            res[f"{run}@{step}"] = row
            lines.append(f"  {run:14s} {step:6d}  " + "  ".join(cells))
        lines.append("")
    out = ROOT / "reports/analysis/d161"
    (out / "ckpt_f3.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "ckpt_f3.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2].split(","))
    else:
        cmd_report()
