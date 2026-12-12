r"""D-244 amendment 2 (reported only): W1L, D-244's W1 (AdamW 0.01, clip 1.0, WSD, peak 1e-3) at 80 epochs.

Completes the rate x budget comparison: amendment 1 ran 3e-4 and 1e-4 at 80 epochs, so without W1L a long arm beating
W1 can't be told apart from the doubled budget. LS1 only, seeds 243 and 244, both trunks. Run with
D243_CACHE=cache/d244/long_w1l and D244_REP=reports/analysis/d244/long_w1l (own cache and scoring, since scoring skips
clips already scored). Reuses D-244's `heads`, `score` and per-head report; `report` adds W1L against D-244's W1 and
against amendment 1's W3L and W10L.

Commands: prep | heads TK SEED | score | report
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d244_optimisation as O  # noqa: E402

O.W_ARMS = {"W1L": 1e-3}
O.EPOCHS = int(os.environ.get("D244_LONG_EPOCHS", 80))
O.LOSSES = ("LS1",)
O.D243_REP = ROOT / "reports/analysis/d243/__not_used__.json"  # no control section in this report
MAIN = ROOT / "reports/analysis/d244/d244.json"
LONG = ROOT / "reports/analysis/d244/long/d244_long.json"


def report():
    O.report()
    J = json.loads((O.REP / "d244.json").read_text())
    G = {}
    for p in (MAIN, LONG):
        if p.exists():
            G.update(json.loads(p.read_text())["groups"])
    L = ["D-244 amendment 2: W1L, 1e-3 at 80 epochs (REPORTED ONLY, D-244's decision stands).",
         "Difference, LS1, seed-mean moving-f0 misfit (mean of vibrato / drift / fast), dB, bi1 / bi2;",
         f"'better' / 'worse' at {O.THRESH} dB on both trunks, as D-244's rule:"]
    out = {}
    for a, b in (("W1L", "W1"), ("W3L", "W1L"), ("W10L", "W1L")):
        d = []
        for tk in ("bi1", "bi2"):
            x = J["groups"].get(f"{a}_LS1_{tk}") or G.get(f"{a}_LS1_{tk}")
            y = J["groups"].get(f"{b}_LS1_{tk}") or G.get(f"{b}_LS1_{tk}")
            if x and y:
                d.append((x["moving_mean"] - y["moving_mean"], x["oq_r2"] - y["oq_r2"]))
        if len(d) < 2:
            L.append(f"  {a} - {b}: not available")
            continue
        v = "better" if all(x <= -O.THRESH for x, _ in d) else "worse" if all(x >= O.THRESH for x, _ in d) else "no clear difference"
        out[f"{a}-{b}"] = {"d_moving": [x for x, _ in d], "d_oq": [y for _, y in d], "reading": v}
        L.append(f"  {a} - {b}: " + " / ".join(f"{x:+.2f}" for x, _ in d) + " dB; OQ R^2 "
                 + " / ".join(f"{y:+.2f}" for _, y in d) + f": {a} {v}")
    txt = (O.REP / "d244.txt").read_text(encoding="utf-8")
    (O.REP / "d244_long_w1l.txt").write_text("\n".join(L) + "\n\nPer head (D-244's report layout; its comparison lines don't apply here):\n" + txt, encoding="utf-8")
    J["comparisons"] = out
    (O.REP / "d244_long_w1l.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    (O.REP / "d244.txt").unlink()
    (O.REP / "d244.json").unlink()
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        O.heads("W1L", "LS1", sys.argv[2], sys.argv[3])
    else:
        {"prep": O.prep, "score": O.score, "report": report}[cmd]()
