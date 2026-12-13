"""D-251, exploratory after the result (not registered; Hannah: "can you try the B+I trunk ... Or even the plain B
trunk really"): each teacher's own formant head on the same 870 Saarbruecken dev recordings, against D-251's
whole-cycle reference. v3.1 (5b), B and B+I (D-211), seeds 1 and 2. Per recording, the median over voiced,
sonorant frames in the clip's measurement span of F1-F3 and B1-B3; offsets in cents against whole-cycle F1 by vowel
and the close-vowel contrast against the same speaker's /a/ at the same pitch (D-251's primary measure)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
RUNS = {"v3.1 s1": "runs/d040_5b_s1_b20k/ckpt_020000.pt", "v3.1 s2": "runs/d040_5b_s2_b20k/ckpt_020000.pt",
        "B s1": "runs/d211_b_s1_b20k/ckpt_last.pt", "B s2": "runs/d211_b_s2_b20k/ckpt_last.pt",
        "B+I s1": "runs/d211_bi_s1_b20k/ckpt_last.pt", "B+I s2": "runs/d211_bi_s2_b20k/ckpt_last.pt"}
OUT = ROOT / "cache/d251/teachers.json"


def run():
    import torch
    import d203_tract_probe as d203
    import d246_real_round_trip as R
    import d251_egg_lpc_reference as D
    from vocal_analysis.device import DeviceConfig, setup_device
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    M = json.loads((D.CACHE / "measure.json").read_text())
    files, _ = R._rows()
    clips = {m["row"]: R.S8.cut(*[files[m["row"]][i] for i in (0, 3, 4)])[0].astype(np.float32) for m in M}
    a0, a1 = int(R.P.MEAS[0] * 100), int(R.P.MEAS[1] * 100)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, ck in RUNS.items():
        if name in res:
            continue
        m = d203.V31(ROOT / ck, dev)
        rr = {}
        for j, y in clips.items():
            r = m.file(y)
            ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
            ok[:a0] = False
            ok[a1:] = False
            rr[j] = {"F": np.nanmedian(r["F"][ok, :3], 0).tolist() if ok.any() else [np.nan] * 3,
                     "B": np.nanmedian(r["B"][ok, :3], 0).tolist() if ok.any() else [np.nan] * 3}
        res[name] = rr
        OUT.write_text(json.dumps(res))
        print(f"done {name}", flush=True)
        del m
        torch.cuda.empty_cache()


def report():
    import d251_egg_lpc_reference as D
    M = json.loads((D.CACHE / "measure.json").read_text())
    T = json.loads(OUT.read_text())
    rng = np.random.default_rng(2512)
    L = ["Each teacher's own formant head against D-251's whole-cycle reference (870 dev recordings).",
         "F1 offset in cents by vowel, median [95 % over speakers]; close-vowel contrast against /a/; then medians (Hz) by vowel and sex: F1/F2/F3, B1/B2/B3"]
    by = {}
    for m in M:
        by.setdefault((m["person"], m["p"]), {})[m["v"]] = m
    for name in RUNS:
        t = T[name]
        row = []
        for v in ("a", "i", "u"):
            g = [m for m in M if m["v"] == v]
            d = np.array([1200 * np.log2(t[str(m["row"])]["F"][0] / m["cycle"][0]) for m in g], float)
            med, lo, hi = D._boot_median(d, np.array([m["person"] for m in g]), rng)
            row.append(f"{v} {med:+.0f} [{lo:+.0f}, {hi:+.0f}]")
        for v in ("i", "u"):
            dd, pp = [], []
            for (person, p), vs in by.items():
                if v in vs and "a" in vs:
                    f = lambda m: 1200 * np.log2(t[str(m["row"])]["F"][0] / m["cycle"][0])  # noqa: E731
                    dd.append(f(vs[v]) - f(vs["a"]))
                    pp.append(person)
            med, lo, hi = D._boot_median(np.array(dd, float), np.array(pp), rng)
            row.append(f"{v}-a {med:+.0f} [{lo:+.0f}, {hi:+.0f}]")
        L.append(f"{name}: " + "; ".join(row))
    L.append("")
    for v in ("a", "i", "u"):
        for s in ("m", "w"):
            g = [m for m in M if m["v"] == v and m["sex"] == s]
            ref = np.nanmedian(np.array([m["cycle"] for m in g], float), 0)
            parts = [f"whole-cycle {'/'.join(f'{x:.0f}' for x in ref)}"]
            for name in RUNS:
                F = np.nanmedian(np.array([T[name][str(m['row'])]["F"] for m in g], float), 0)
                B = np.nanmedian(np.array([T[name][str(m['row'])]["B"] for m in g], float), 0)
                parts.append(f"{name} {'/'.join(f'{x:.0f}' for x in F)}, {'/'.join(f'{x:.0f}' for x in B)}")
            L.append(f"{v} {s}: " + " | ".join(parts))
    p = ROOT / "reports/analysis/d251/diag_teachers.txt"
    p.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
