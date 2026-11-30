"""D-163's "reported, deciding nothing" items, from the scoring caches (cache/d163, cache/d155): the tagged checkpoint
alone against each v2 seed; Hillenbrand formant MAE by f0 band and frame position; the hard-case suite's F4; and the
dropped-F2 share by D-155's B2 steps. CPU, no inference. v3.1's length head is not in the caches and is left for later.

    python scripts/analysis/d163_reported.py   -> reports/analysis/d163/reported.{txt,json}
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache/d163"
OUT = ROOT / "reports/analysis/d163"
V31 = ("d040_5b_s1_b20k", "d040_5b_s2_b20k")
V2 = ("teacher_v2_d16k", "teacher_v2s1_d16k")
TAGGED = "d040_5b_s2_b20k"
BANDS = ((0, 150), (150, 250), (250, 350), (350, 2000))


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/analysis/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _hill(m, tier):
    z = np.load(CACHE / f"{m}__hillenbrand__{tier}.npz")
    return {k: z[k] for k in ("ref", "est", "token_f0", "frame_kind")}


def _mae(h, sel, i):
    e = np.abs(h["est"][sel, i] - h["ref"][sel, i])
    e = e[np.isfinite(e)]
    return float(np.mean(e)) if len(e) else float("nan")


def main() -> None:
    lines = ["D-163, reported items (deciding nothing): v3.1 = " + " + ".join(V31) + "; v2 = " + " + ".join(V2), ""]
    res: dict = {}
    # 1. tagged checkpoint alone against each v2 seed
    lines.append(f"Tagged checkpoint ({TAGGED}) minus each v2 seed, Hillenbrand formant MAE (Hz), all frames scored")
    res["tagged"] = {}
    for tier in ("dev", "semi"):
        t = _hill(TAGGED, tier)
        for v in V2:
            h = _hill(v, tier)
            d = [_mae(t, slice(None), i) - _mae(h, slice(None), i) for i in range(4)]
            res["tagged"][f"{tier}|{v}"] = d
            lines.append(f"  {tier:4s} vs {v:18s} " + "  ".join(f"F{i + 1} {x:+6.2f}" for i, x in enumerate(d)))
    # 2. by f0 band and frame position, seed means
    lines += ["", "Hillenbrand formant MAE (Hz) by token f0 band and frame position, seed means (v3.1 | v2)"]
    res["by"] = {}
    for tier in ("dev", "semi"):
        hs = {m: _hill(m, tier) for m in V31 + V2}
        kinds = sorted({str(k) for k in hs[V31[0]]["frame_kind"]})
        cuts = [(f"f0 {a}-{b}", lambda h, a=a, b=b: (h["token_f0"] >= a) & (h["token_f0"] < b)) for a, b in BANDS]
        cuts += [(f"frame {k}", lambda h, k=k: h["frame_kind"].astype(str) == k) for k in kinds]
        for name, f in cuts:
            n = int(f(hs[V31[0]]).sum())
            row = {}
            for i in range(4):
                a = float(np.mean([_mae(hs[m], f(hs[m]), i) for m in V31]))
                b = float(np.mean([_mae(hs[m], f(hs[m]), i) for m in V2]))
                row[f"F{i + 1}"] = [a, b]
            res["by"][f"{tier}|{name}"] = {"n": n, **row}
            lines.append(f"  {tier:4s} {name:16s} n {n:5d}  " + "  ".join(f"F{i + 1} {row[f'F{i + 1}'][0]:6.1f} | "
                                                                            f"{row[f'F{i + 1}'][1]:6.1f}" for i in range(4)))
    # 3. the hard-case suite's F4
    lines += ["", "Hard-case suite (suite_v1), F4 DR change, v3.1 seed mean minus v2's (points) and F4 MAE (Hz, v3.1 | v2)"]
    su = {m: json.loads((CACHE / f"suite_{m}.json").read_text(encoding="utf-8"))["cases"] for m in V31 + V2}
    res["suite_f4"] = {}
    for c in su[V31[0]]:
        dr = 100 * (np.mean([su[m][c]["F4_dr"] for m in V31]) - np.mean([su[m][c]["F4_dr"] for m in V2]))
        a, b = np.mean([su[m][c]["F4_mae_hz"] for m in V31]), np.mean([su[m][c]["F4_mae_hz"] for m in V2])
        res["suite_f4"][c] = {"dr_change": float(dr), "mae": [float(a), float(b)]}
        lines.append(f"  {c:14s} DR {dr:+5.1f}  MAE {a:6.1f} | {b:6.1f}")
    # 4. D-155's B2 steps, low f0 (110, 140), all B1, both sets
    d155 = _mod("d155_b2_grid")
    ks = d155._keys()
    sc = {m: json.loads((d155.CACHE / f"{m}.json").read_text(encoding="utf-8")) for m in V31 + V2}
    lines += ["", "Dropped-F2 share by B2 (D-155's grid: low f0 110 and 140, all B1, both sets, seeds 20-22)"]
    res["b2"] = {}
    for m in V31 + V2:
        row = {}
        for b2 in d155.B2S:
            v = [sc[m][d155._key(k)] for k in ks if k[1] <= 140 and k[3] == b2 and d155._key(k) in sc[m]]
            row[b2] = float(np.mean(v))
        res["b2"][m] = row
        lines.append(f"  {m:18s} " + "  ".join(f"B2 {b:.0f}: {v:.2f}" for b, v in row.items()))
    for name, ms in (("v3.1 mean", V31), ("v2 mean", V2)):
        row = {b: float(np.mean([res["b2"][m][b] for m in ms])) for b in d155.B2S}
        res["b2"][name] = row
        lines.append(f"  {name:18s} " + "  ".join(f"B2 {b:.0f}: {v:.2f}" for b, v in row.items()))
    lines += ["", "Not produced here: v3.1's length head against the formant-derived length (not in the scoring caches)."]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reported.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "reported.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
