r"""D-207 amendment 2 (reported, deciding nothing; Hannah): the body-cover clips' glottal area through the uncoupled tube.
The body-cover flow carries the tract's ripple; with the load switched off (`interactive.render`, coupled=False) the
same area gives a pulse shaped by the fold mechanics without the acoustic ripple. Scored like D-207's clips.

    python d207_bc_uncoupled.py clips OUT D207   (CPU: re-render each kept body-cover clip, its area through the tube)
    python d207_bc_uncoupled.py track OUT        (GPU in short bursts: the stores' tracker)
    python d207_bc_uncoupled.py fit OUT          (CPU: D-207's fits)
    python d207_bc_uncoupled.py report OUT D207  (beside D-207's body-cover clips -> OUT/d207_bu.txt, .json)

D207 is D-207's output directory (its bc_settings.json, clips, real fits and clip rows).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d207_source_labels as d  # noqa: E402

FS = d.FS


def _one(args):
    """Re-render one kept body-cover clip (deterministic), check it matches D-207's audio, then its area at 16 kHz
    through the uncoupled tube: flow from the area and lung pressure alone (Bernoulli and viscous terms with the folds'
    own length and thickness), radiated through the same vowel's tract."""
    name, setting, out, src = args
    dst = out / "clips" / f"{name}.npz"
    if dst.exists():
        return
    from scipy.signal import resample_poly
    import d180_bodycover as d0
    from voice_analyser_synth.synth import bodycover as bc
    from voice_analyser_synth.synth import coupling, interactive, kl, tube
    from voice_analyser_synth.synth.voice import CTRL
    set_name, si, li, vowel = name[2], int(name.split("_")[1]), int(name.split("_")[2]), name.split("_")[3]
    L = d.BC_LENGTHS[set_name][li]
    r, ok, f0 = d._bc_render(set_name, setting["a_ct"], setting["a_ta"], setting["a_lc"], setting["p_kpa"], vowel, L, d.BC_DUR)
    ref = np.load(src)
    same = bool(np.allclose(np.asarray(r["audio"], float), ref["audio"], atol=1e-6 * float(np.abs(ref["audio"]).max())))
    folds = bc.rules(setting["a_ct"], setting["a_ta"], setting["a_lc"])
    n = int(d.BC_DUR * FS)
    area = np.maximum(resample_poly(np.asarray(r["area"], float), 1, kl.OVERSAMPLE)[:n], 0.0)
    shape = tube.build_shape(*tube.STORY_VOWELS[vowel], L, area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
    p_lung = d0.lung(setting["p_kpa"], n)
    g = coupling.Glottis(peak_area_cm2=float(area.max()), gap_offset=0.0, length_cm=float(folds.L),
                         depth_cm=float(folds.T), pressure=float(p_lung[-1]), sub_scale=1.0)
    resp = interactive.tract_responses(shape, FS, sub_scale=None)  # uncoupled: the load (and its rolloff) is unused
    c = n // CTRL + 1
    u = interactive.render(area, [resp], np.zeros(c, np.int64), np.zeros(c), g, CTRL, float(FS), False, p_lung=p_lung)
    flow = np.asarray(u["flow"], float)
    np.savez(dst, audio=np.asarray(u["pressure"], float), truth=np.diff(flow, prepend=flow[0]), f0=float(ref["f0"]),
             L=L, engine="BU", family=f"bc{set_name}", cond="natural", unit=str(ref["unit"]), start=d.BC_START,
             rerender_matches=same, a_ct=setting["a_ct"], a_ta=setting["a_ta"], a_lc=setting["a_lc"],
             p_kpa=setting["p_kpa"])


def cmd_clips(out: Path, src: Path):
    (out / "clips").mkdir(parents=True, exist_ok=True)
    st = json.loads((src / "bc_settings.json").read_text(encoding="utf-8"))
    jobs = []
    for p in sorted((src / "clips").glob("bc*.npz")):
        set_name, si = p.stem[2], int(p.stem.split("_")[1])
        jobs.append((p.stem, st["picks"][set_name][si], out, p))
    with ProcessPoolExecutor(d.WORKERS, initializer=d._bc_init) as ex:
        list(ex.map(_one, jobs, chunksize=2))
    bad = [p.stem for p in (out / "clips").glob("*.npz") if not bool(np.load(p)["rerender_matches"])]
    print(f"clips: {len(jobs)}; re-renders not matching D-207's audio: {len(bad)}", flush=True)


def cmd_report(out: Path, src: Path):
    rows_b = {r["name"]: r for r in d._clip_rows(src) if r.get("n_frames", 0) > 0 and r.get("engine") == "B"}
    rows_u = [r for r in d._clip_rows(out) if r.get("n_frames", 0) > 0]
    res_main = json.loads((src / "d207.json").read_text(encoding="utf-8"))
    thr, basis = float(res_main["threshold"]), res_main["basis"]
    bi = d.BASES.index(basis)
    L = [f"D-207 amendment 2 (reported): the body-cover area through the uncoupled tube; {len(rows_u)} clips with frames "
         f"(D-207's span threshold {thr:.2f} dB, basis {basis}). Per set: coupled body-cover (D-207) | uncoupled (this arm)"]
    out_json = {}
    for fam in ("bcM", "bcF"):
        pu = [r for r in rows_u if r["family"] == fam and r["name"] in rows_b]
        pb = [rows_b[r["name"]] for r in pu]
        if not pu:
            continue
        m = lambda rs, f: float(np.nanmedian([f(r) for r in rs]))
        line = {}
        for tag, rs in (("coupled", pb), ("uncoupled", pu)):
            line[tag] = {"n": len(rs), "span": m(rs, lambda r: r["span"]),
                         "in_span": float(np.mean([np.isfinite(r["span"]) and r["span"] <= thr for r in rs])),
                         "false_beta": [m(rs, lambda r, b=b: r["false_beta"][b]) for b in range(3)],
                         "label_err": [m(rs, lambda r, t=t: r["label_err"][bi][t]) for t in range(4)],
                         "pres": [m(rs, lambda r, t=t: r["pres"][bi][t]) for t in range(4)],
                         "pick_true": m(rs, lambda r: r["pick_true"])}
            v = line[tag]
            L.append(f"  {fam} {tag:<9} n {v['n']:3d}: span error {v['span']:.2f} dB, in span {100 * v['in_span']:.0f} %; "
                     f"false |beta| S0/S1/S2 " + "/".join(f"{x:.3f}" for x in v["false_beta"]) + "; label error T0-T3 "
                     + "/".join(f"{x:.2f}" for x in v["label_err"]) + "; preservation T2/T3 "
                     + "/".join(f"{x:.2f}" for x in v["pres"][2:]) + f"; S2 picks CHIMERA {v['pick_true']:.2f}")
        out_json[fam] = line
    txt = "\n".join(L) + "\n"
    (out / "d207_bu.txt").write_text(txt, encoding="utf-8")
    (out / "d207_bu.json").write_text(json.dumps(out_json, indent=1), encoding="utf-8")
    print(txt)


def main():
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if cmd == "clips":
        cmd_clips(out, Path(sys.argv[3]))
    elif cmd == "track":
        d.cmd_track(out)
    elif cmd == "fit":
        d.cmd_fit(out)
    elif cmd == "report":
        cmd_report(out, Path(sys.argv[3]))


if __name__ == "__main__":
    main()
