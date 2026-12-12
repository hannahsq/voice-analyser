r"""D-244 amendment 1 (reported only): long-budget learning-rate arms.

W3L and W10L are D-244's W3 and W10 (AdamW 0.01, clip 1.0, WSD with the same 5 % warmup and 20 % 1 - sqrt decay) at
80 epochs instead of 40, LS1 only, seeds 243 and 244, both trunks. Run with D243_CACHE=cache/d244/long and
D244_REP=reports/analysis/d244/long, so their scoring has its own directory and D-244's own scores are untouched.
Reuses D-244's `heads`, `score` and per-head report; `compare` adds the long arms against D-244's W1, W3 and W10.

Commands: prep | heads ARM TK SEED | score | report
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d244_optimisation as O  # noqa: E402

LONG = {"W3L": 3e-4, "W10L": 1e-4}
O.W_ARMS = dict(LONG)
O.EPOCHS = int(os.environ.get("D244_LONG_EPOCHS", 80))
O.LOSSES = ("LS1",)
O.D243_REP = ROOT / "reports/analysis/d243/__not_used__.json"  # no control section in this report
MAIN = ROOT / "reports/analysis/d244/d244.json"


def report():
    O.report()
    J = json.loads((O.REP / "d244.json").read_text())
    M = json.loads(MAIN.read_text()) if MAIN.exists() else {"groups": {}}
    L = ["D-244 amendment 1: long-budget learning-rate arms (80 epochs; REPORTED ONLY, D-244's decision stands).",
         "Long arm minus D-244's 40-epoch arm, LS1, seed-mean moving-f0 misfit (mean of vibrato / drift / fast), dB, bi1 / bi2;",
         f"'better' / 'worse' at {O.THRESH} dB on both trunks, as D-244's rule:"]
    out = {}
    for long_arm, refs in (("W3L", ("W1", "W3")), ("W10L", ("W1", "W10"))):
        for ref in refs:
            d = []
            for tk in ("bi1", "bi2"):
                a, b = J["groups"].get(f"{long_arm}_LS1_{tk}"), M["groups"].get(f"{ref}_LS1_{tk}")
                if a and b:
                    d.append((a["moving_mean"] - b["moving_mean"], a["oq_r2"] - b["oq_r2"]))
            if len(d) < 2:
                L.append(f"  {long_arm} - {ref}: not available")
                continue
            v = "better" if all(x <= -O.THRESH for x, _ in d) else "worse" if all(x >= O.THRESH for x, _ in d) else "no clear difference"
            out[f"{long_arm}-{ref}"] = {"d_moving": [x for x, _ in d], "d_oq": [y for _, y in d], "reading": v}
            L.append(f"  {long_arm} - {ref}: " + " / ".join(f"{x:+.2f}" for x, _ in d) + " dB; OQ R^2 "
                     + " / ".join(f"{y:+.2f}" for _, y in d) + f": {long_arm} {v}")
    txt = (O.REP / "d244.txt").read_text(encoding="utf-8")
    (O.REP / "d244_long.txt").write_text("\n".join(L) + "\n\nPer head (D-244's report layout; its comparison lines don't apply here):\n" + txt, encoding="utf-8")
    J["long_vs_main"] = out
    (O.REP / "d244_long.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    (O.REP / "d244.txt").unlink()
    (O.REP / "d244.json").unlink()
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        O.heads(sys.argv[2], "LS1", sys.argv[3], sys.argv[4])
    else:
        {"prep": O.prep, "score": O.score, "report": report}[cmd]()
