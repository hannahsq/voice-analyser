"""D-163's replica check: does today's trainer reproduce teacher_v2_d16k? A decay branch from teacher_v2/ckpt_016000.pt
(runs/d163_v2_replica) against teacher_v2_d16k's step-20000 synthetic validation, with the bounds registered in D-163:
twice the teacher_v2_d06k / teacher_v2s1_d06k difference at step 10000, at least 1 % of teacher_v2_d16k's value for the
MAEs and 0.1 point for RPA and voicing accuracy.

    python scripts/analysis/d163_replica.py   -> reports/analysis/d163/replica.txt; exit 0 if it reproduces, 3 if not
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("F1_mae_hz", "F2_mae_hz", "F3_mae_hz", "F4_mae_hz", "f0_rpa", "voicing_acc")


def _last_eval(run: str, step: int) -> dict:
    ev = None
    for line in (ROOT / f"runs/{run}/log.jsonl").read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        if "eval" in x and x["step"] == step:
            ev = x["eval"]
    if ev is None:
        raise SystemExit(f"{run}: no synthetic validation at step {step}")
    return ev


def main() -> int:
    a, b = _last_eval("teacher_v2_d06k", 10000), _last_eval("teacher_v2s1_d06k", 10000)
    ref, rep = _last_eval("teacher_v2_d16k", 20000), _last_eval("d163_v2_replica", 20000)
    lines = ["D-163 replica check: d163_v2_replica (today's trainer, branch from teacher_v2/ckpt_016000.pt) against "
             "teacher_v2_d16k, step 20000, synthetic validation.", ""]
    ok = True
    for k in KEYS:
        floor = 0.01 * ref[k] if k.endswith("_hz") else 0.001
        bound = max(2 * abs(a[k] - b[k]), floor)
        d = rep[k] - ref[k]
        hold = abs(d) <= bound
        ok &= hold
        lines.append(f"  {k:12s} teacher_v2_d16k {ref[k]:.4f}  replica {rep[k]:.4f}  difference {d:+.4f}  "
                     f"bound {bound:.4f}  {'within' if hold else 'OUTSIDE'}")
    lines += ["", "Reading: " + ("REPRODUCES: the second v2 seed is trained." if ok else
                                 "DOES NOT REPRODUCE: no second seed; D-163's single-seed fallback applies.")]
    out = ROOT / "reports/analysis/d163"
    out.mkdir(parents=True, exist_ok=True)
    (out / "replica.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
