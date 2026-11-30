"""D-164 phase 4, the cause of the gate's one differing line: is it moved code or run-to-run GPU nondeterminism?

The valley probe for teacher_v2s1_d16k was scored on 2026-11-29 by D-163 part 1 with main's code, and main's inference
and probe code have not changed since. It was scored again by the gate (bench clones) and three more times on
2026-12-01 in separate processes, each in its own working directory with a `data` junction to this repo's data/:
twice with main's code (`python -m vocal_analysis.eval.probes.run score valley CKPT`, no PYTHONPATH) and once with the
gate's clones on PYTHONPATH (`python -m voice_bench.eval.probes.run ...`, VOICE_BENCH_ADAPTER=vocal_analysis.bench_adapter),
MIOPEN_FIND_MODE=FAST, VA_DEVICE=cuda. This script compares the five outputs pairwise (json scores and raw arrays).

    python scripts/analysis/d164_modes.py [RUNS_DIR=runs/d164_modes]   -> reports/analysis/d164/modes.txt
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME = "valley/teacher_v2s1_d16k"


def _leaves(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{pre}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{pre}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield pre, float(x)


def main() -> None:
    runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/d164_modes"
    runs = {"D-163 part 1, main (2026-11-29)": ROOT / "reports/probes" / NAME,
            "gate, bench clones (2026-12-01 05:11)": ROOT / "runs/d164_gate/work/reports/probes" / NAME,
            "main, run A (2026-12-01)": runs_dir / "mainA/reports/probes" / NAME,
            "main, run B (2026-12-01)": runs_dir / "mainB/reports/probes" / NAME,
            "bench clones (2026-12-01)": runs_dir / "bench/reports/probes" / NAME}
    J = {k: dict(_leaves(json.loads(Path(f"{v}.json").read_text(encoding="utf-8")))) for k, v in runs.items()}
    R = {k: np.load(f"{v}_raw.npz", allow_pickle=True) for k, v in runs.items()}
    L = [f"D-164: the valley probe for teacher_v2s1_d16k ({NAME}), scored five times; pairwise differences", ""]
    for a, b in itertools.combinations(runs, 2):
        ks = [k for k in J[a] if k in J[b] and np.isfinite(J[a][k]) and np.isfinite(J[b][k])]
        d = [abs(J[a][k] - J[b][k]) for k in ks]
        rn, rd = 0, 0.0
        for f in R[a].files:
            x, y = R[a][f], R[b][f]
            if x.dtype.kind == "f" and x.shape == y.shape:
                dd = np.abs(x - y)[np.isfinite(x) & np.isfinite(y)]
                rn += int((dd > 0).sum())
                rd = max(rd, float(dd.max()) if dd.size else 0.0)
        L.append(f"  {a:38s} vs {b:38s}: scores {sum(x > 0 for x in d):3d} of {len(d)} differ (max {max(d):.3g}); "
                 f"raw {rn} values differ (max {rd:.3g})")
    out = ROOT / "reports/analysis/d164/modes.txt"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
