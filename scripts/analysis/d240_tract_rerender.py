r"""D-240: is the frozen trunk's tract estimate good enough to re-render a voice?

D-223's valid evaluation clips are re-rendered with their own glottal area track and glottis (`make_clip`'s), through
the coupled tube, with only the tract swapped: the true tract (TT, a pipeline check: must reproduce the clip), the
tract predicted from the trunk (PT: D-222's refit of D-221's L+F head; PT-L: arm L, reported) as the clip mean of its
frames' outputs on D-223's cached features, Story's neutral tract at the true and the predicted length, and another
clip's true tract (null, one fixed permutation). Misfit as D-223 (gain-matched dB per harmonic below 5 kHz, in MEAS).

  python scripts/analysis/d240_tract_rerender.py score    # per-clip misfits (CPU, pooled), cache/d240/score
  python scripts/analysis/d240_tract_rerender.py report   # reports/analysis/d240/d240.{txt,json}
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d220_tract_emulator as E  # noqa: E402
import d222_cascade_derived as K  # noqa: E402

CACHE = Path(os.environ.get("D240_CACHE", ROOT / "cache/d240"))
REP = Path(os.environ.get("D240_REP", ROOT / "reports/analysis/d240"))
SMOKE_N = int(os.environ["D240_SMOKE_N"]) if os.environ.get("D240_SMOKE_N") else None
WORKERS = int(os.environ.get("D240_WORKERS", 16))
TRUNKS = ("bi1", "bi2")
HEADS = ("LF", "L")
NULL_SEED = 240
N_BOOT = 2000
BAR = 2.74  # D-223's bar
BANDS = ("all", "b0", "b1", "b2")


def _ids():
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])
    return ids[:SMOKE_N] if SMOKE_N else ids


def _params():
    """Per trunk and head: the clip-mean outputs as E1-term dicts (None where the clip has no frames)."""
    out = {}
    for tk in TRUNKS:
        z = np.load(P.CACHE / f"feat_eval_{tk}.npz")
        h, off = z["h"].astype(np.float32), z["off"]
        for hn in HEADS:
            hd = K._load_head(tk, hn, "cpu")
            rows = {}
            for i in _ids():
                i = int(i)
                if off[i + 1] <= off[i]:
                    rows[i] = None
                    continue
                raw = K._apply(*hd, h[off[i]:off[i + 1]], "cpu")
                p = E._params(raw.mean(0, keepdims=True))[0]
                p["con"] = float(raw[:, E.OUT_T.index("con")].mean() > 0.5)
                rows[i] = p
            out[(tk, hn)] = rows
    return out


def _neutral(L):
    from voice_analyser_synth.synth import tube
    return tube.build_shape(0.0, 0.0, float(L), area_scale=(float(L) / tube.STORY_LENGTH_CM) ** 2)


def _poles3(shape):
    return E._poles4(shape, E._fmax())[:3]


def _one(args):
    i, j_null, pars = args
    f = CACHE / "score" / f"{i:05d}.json"
    if f.exists():
        return
    from voice_analyser_synth.synth import interactive as isrc
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    area, y, resp, g, shape = d9.make_clip(d)
    y = np.asarray(y, np.float64)
    n = len(y)
    a = np.asarray(area, float)[:n]

    def resp_of(sh):
        return isrc.tract_responses(sh, P.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)

    def mf(rp):
        try:
            return P.misfit(y, P.rerender(a, rp, g, n), d["f0"])
        except Exception as e:  # noqa: BLE001 - a failed render is recorded, not fatal
            return {"error": repr(e)}

    _, _, _, _, sh_null = d9.make_clip(d9._draw(j_null))
    pt = _poles3(shape)
    res = {"f0": d["f0"], "family": d["family"], "L": d["L"],
           "TT": mf(resp), "null": mf(resp_of(sh_null)), "neutral_true": mf(resp_of(_neutral(d["L"])))}
    for key, p in pars.items():
        if p is None:
            res[key] = None
            continue
        sh = E._shape(p)
        res[key] = mf(resp_of(sh))
        res[key]["pole_cents"] = (1200 * np.abs(np.log2(_poles3(sh) / pt))).tolist()
        res[key]["L_pred"] = p["Ln"]
        if key.endswith("_LF"):
            res[key.replace("_LF", "_neutral")] = mf(resp_of(_neutral(p["Ln"])))
    f.write_text(json.dumps(res))


def score():
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    ids = [int(i) for i in _ids()]
    perm = np.random.default_rng(NULL_SEED).permutation(len(ids))
    while np.any(perm == np.arange(len(ids))):  # no clip is its own null
        perm = np.random.default_rng(int(perm[0]) + NULL_SEED).permutation(len(ids))
    pars = _params()
    jobs = [(i, ids[perm[k]], {f"{tk}_{hn}": pars[(tk, hn)][i] for tk in TRUNKS for hn in HEADS})
            for k, i in enumerate(ids) if not (CACHE / "score" / f"{i:05d}.json").exists()]
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def _boot(x, rng, stat=np.median):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b = [stat(rng.choice(x, len(x))) for _ in range(N_BOOT)]
    return float(stat(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(x))


def _v(S, key, band="all"):
    return np.array([(r[key][band] if r.get(key) and band in r[key] else np.nan) for r in S], float)


def _spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[m])), np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])


def report():
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(NULL_SEED)
    ids = [int(i) for i in _ids()]
    S = [json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids]
    f0 = np.array([r["f0"] for r in S])
    fam = np.array([r["family"] for r in S])
    th = np.quantile(f0, [1 / 3, 2 / 3])
    thirds = (f0 < th[0], (f0 >= th[0]) & (f0 < th[1]), f0 >= th[1])
    J = {"n_clips": len(S), "bar": BAR, "arms": {}, "paired": {}, "rule": {}}
    tt = _v(S, "TT")
    lines = [f"D-240: the trunk's tract estimate, re-rendered with each clip's exact glottal area. {len(S)} clips; "
             f"misfit (dB, median and 95 % interval). Bar {BAR} dB.",
             f"TT (pipeline check, must be 0): max {np.nanmax(tt):.2e} dB, {int(np.sum(~np.isfinite(tt)))} failed"]
    arms = ["null", "neutral_true"] + [f"{tk}_{x}" for tk in TRUNKS for x in ("LF", "L", "neutral")]
    for k in arms:
        row = {b: _boot(_v(S, k, b), rng) for b in BANDS}
        m = _v(S, k)
        row["f0_thirds"] = [float(np.nanmedian(m[t])) for t in thirds]
        row["families"] = {f: float(np.nanmedian(m[fam == f])) for f in sorted(set(fam))}
        row["failed"] = int(sum(1 for r in S if r.get(k) is None or "error" in (r.get(k) or {})))
        J["arms"][k] = row
        a = row["all"]
        lines.append(f"{k}: {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] (n {a[3]}); bands "
                     + " / ".join(f"{row[b][0]:.2f}" for b in BANDS[1:])
                     + "; f0 thirds " + " / ".join(f"{x:.2f}" for x in row["f0_thirds"])
                     + "; families " + ", ".join(f"{f} {x:.2f}" for f, x in row["families"].items())
                     + f"; failed or no frames {row['failed']}")
    for tk in TRUNKS:
        lf = _v(S, f"{tk}_LF")
        for other, name in ((f"{tk}_neutral", "PT - neutral (predicted length)"), (f"{tk}_L", "PT-L - PT")):
            o = _v(S, other)
            dlt = (lf - o) if other.endswith("neutral") else (o - lf)
            J["paired"][f"{tk}: {name}"] = _boot(dlt, rng)
            b = J["paired"][f"{tk}: {name}"]
            lines.append(f"{tk} {name}: {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]")
        pc = np.array([r[f"{tk}_LF"]["pole_cents"] if r.get(f"{tk}_LF") else [np.nan] * 3 for r in S], float)
        Lp = np.array([r[f"{tk}_LF"]["L_pred"] if r.get(f"{tk}_LF") else np.nan for r in S], float)
        Lt = np.array([r["L"] for r in S], float)
        pmean = np.nanmean(pc, 1)
        J["poles"] = J.get("poles", {})
        J["poles"][tk] = {"median_cents_F1_F3": np.nanmedian(pc, 0).tolist(),
                          "spearman_misfit": _spearman(pmean, lf),
                          "length_abs_err_median_cm": float(np.nanmedian(np.abs(Lp - Lt)))}
        q = J["poles"][tk]
        lines.append(f"{tk} PT closed poles against the true shape's, median cents F1-F3: "
                     + " / ".join(f"{x:.0f}" for x in q["median_cents_F1_F3"])
                     + f"; Spearman (mean pole error, misfit) {q['spearman_misfit']:.2f}; length error median "
                     f"{q['length_abs_err_median_cm']:.2f} cm")
        a = J["arms"][f"{tk}_LF"]["all"]
        pn = J["paired"][f"{tk}: PT - neutral (predicted length)"]
        ready = a[0] <= BAR and pn[2] < 0
        adds = pn[2] < 0
        J["rule"][tk] = {"ready": bool(ready), "beats_neutral": bool(adds)}
        lines.append(f"{tk}: PT {a[0]:.2f} dB {'<=' if a[0] <= BAR else '>'} {BAR}; beats neutral at predicted length: "
                     f"{'yes' if adds else 'no'} -> {'ready for R1' if ready else ('needs work alongside A3' if adds else 'head adds nothing beyond length')}")
    both = [J["rule"][t] for t in TRUNKS]
    verdict = ("ready for R1" if all(r["ready"] for r in both) else
               "head adds nothing beyond length" if not any(r["beats_neutral"] for r in both) else
               "needs work alongside A3")
    J["verdict"] = verdict
    lines.append(f"Reading (both trunks): {verdict}")
    (REP / "d240.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d240.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
