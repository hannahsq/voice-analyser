"""D-211's private check: D-211's arm B (both seeds) against 5b on a private recording's takes, in D-149's form.
CPU, inference only. Per-take numbers stay in OUT (outside the repo's committed paths); only counts reach the repo.

    python scripts/analysis/d211_private.py private REC OUT FILES [bi]   -> OUT/d211_private[_bi].json
    python scripts/analysis/d211_private.py report OUT [bi]              -> reports/analysis/d211/d211_private[_bi].txt (counts only)

`bi` scores D-211's arm B+I in B's place (added 2026-12-10, after B's check).

OUT holds D-138's `levels.json` (5b's reads of each take, from D-138's part 1); REC and FILES are the recording folder
and its file list, given on the command line so no private name is written here.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports/analysis/d211"
ARM_SETS = {"b": {1: "d211_b_s1_b20k", 2: "d211_b_s2_b20k"}, "bi": {1: "d211_bi_s1_b20k", 2: "d211_bi_s2_b20k"}}
ARMS = ARM_SETS["b"]
ARM_NAME = {"b": "arm B", "bi": "arm B+I"}
FIVEB = {1: "d040_5b_s1_b20k", 2: "d040_5b_s2_b20k"}


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/analysis/{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def cmd_private(rec: Path, out: Path, files: list[str], arm: str = "b"):
    """Per-take failure share for each B seed, beside 5b's seed mean from levels.json (D-160 and D-161's form)."""
    import torch

    from vocal_analysis.models.infer import load_teacher

    ARMS = ARM_SETS[arm]
    d138 = _mod("d138_real_balance")
    torch.set_num_threads(6)
    dev = torch.device("cpu")
    lv = {t["take"]: t for t in json.loads((out / "levels.json").read_text(encoding="utf-8"))}
    models = {m: load_teacher(str(ROOT / f"runs/{m}/ckpt_last.pt"), dev)[0] for m in ARMS.values()}
    res = {}
    for name, _, y in d138._load(rec, files):
        if name not in lv:
            continue
        t = lv[name]
        rd, _ = d138._read(models, dev, y, np.array(t["F"], float))
        f5 = float(np.mean([t["read"][m]["fail"] for m in FIVEB.values()]))
        res[name] = {"group": "fail" if f5 >= d138.FAIL else "ok" if f5 < d138.OK else "mid", "5b": f5,
                     **{f"5b_s{s}": t["read"][m]["fail"] for s, m in FIVEB.items()},
                     **{m: rd[m]["fail"] for m in ARMS.values()}}
    (out / _name(arm, "json")).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(res), "takes scored")


def _name(arm, ext):
    return f"d211_private{'' if arm == 'b' else '_' + arm}.{ext}"


def cmd_report(out: Path, arm: str = "b"):
    ARMS = ARM_SETS[arm]
    P = json.loads((out / _name(arm, "json")).read_text(encoding="utf-8"))
    fail = [v for v in P.values() if v["group"] == "fail"]
    ok = [v for v in P.values() if v["group"] == "ok"]
    mid = [v for v in P.values() if v["group"] == "mid"]
    lines = [f"D-211's private check: {ARM_NAME[arm]} against 5b on a private recording (inference only; nothing of it kept here)", "",
             f"  {len(fail)} takes 5b fails (seed mean >= 0.5), {len(ok)} it reads (< 0.2), {len(mid)} between;",
             "  counts by run (reads: failure share < 0.5 on a take 5b fails; new failures: >= 0.5 on a take 5b reads):"]
    for m in (*FIVEB.values(), *ARMS.values()):
        key = m if m in ARMS.values() else f"5b_s{[s for s, v in FIVEB.items() if v == m][0]}"
        lines.append(f"    {m:16s} reads {sum(v[key] < 0.5 for v in fail)} of {len(fail)} failing takes; "
                     f"{sum(v[key] >= 0.5 for v in ok)} new failures; {sum(v[key] >= 0.5 for v in mid)} of {len(mid)} between-takes fail")
    lines += ["", "  for comparison (D-160, D-161's reports): d160_s1 3 of 6, d160_s2 1 of 6; d161_env 2 / 1, d161_zero 2 / 1; no new failures"]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / _name(arm, "txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    cmd = sys.argv[1]
    if cmd == "private":
        cmd_private(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4].split(","), *sys.argv[5:6])
    elif cmd == "report":
        cmd_report(Path(sys.argv[2]), *sys.argv[3:4])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
