"""D-240 check (i), A3 groundwork: what does the pulse heads' output format cost in re-render misfit?
The true area cycle (D-227's truth, peak-normalised, peak-centred) projected onto the training true areas' k leading
principal components (D-232's basis for k = 8), shaped as every head is scored (D-228's _shape), and re-rendered
at the true pressure and peak exactly as D-230/D-232/D-235 score their heads. Every 3rd valid evaluation clip."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d224_pulse_sources as Q  # noqa: E402
import d227_true_area_head as T7  # noqa: E402
import d228_unnormalised_head as D8  # noqa: E402

OUT = Path(os.environ.get("D240_PROJ_CACHE", ROOT / "cache/d240/projection"))
KS = (4, 8, 16, 32, 64)
STEP = int(os.environ.get("A3_STEP", 3))


def _one(args):
    i, pulses = args
    f = OUT / f"{i:05d}.json"
    if f.exists():
        return
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    _, y, resp, g, _ = d9.make_clip(d)
    y = np.asarray(y, np.float64)
    peak = float(np.load(T7.CACHE / "truth_eval.npz")["peak"][i])
    res = {k: P.misfit(y, P.rerender(P.area_from(c, d["f0"], len(y), peak), resp, g, len(y)), d["f0"])["all"]
           for k, c in pulses.items()}
    f.write_text(json.dumps(res))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mt, me = P._meta("train"), P._meta("eval")
    Tt, Te = T7._truth("train")["area"], T7._truth("eval")["area"]
    ok_t = mt["valid"] & np.all(np.isfinite(Tt), 1)
    tr, _ = Q._split(ok_t)
    mu = Tt[tr].mean(0)
    _, s, Vt = np.linalg.svd(Tt[tr] - mu, full_matrices=False)
    ids = [int(i) for i in np.flatnonzero(me["valid"] & np.all(np.isfinite(Te), 1))[::STEP]]
    X = Te[ids]
    P_ = {"truth": D8._shape(X), "mean": D8._shape(np.repeat(mu[None], len(ids), 0))}
    rms = {}
    for k in KS:
        E = (X - mu) @ Vt[:k].T @ Vt[:k] + mu
        P_[f"pc{k}"] = D8._shape(E)
        rms[f"pc{k}"] = float(np.median(np.sqrt(np.mean((P_[f"pc{k}"] - P_["truth"]) ** 2, 1))))
    jobs = [(i, {k: v[j] for k, v in P_.items()}) for j, i in enumerate(ids)]
    with ProcessPoolExecutor(16) as ex:
        list(ex.map(_one, jobs, chunksize=4))
    S = [json.loads((OUT / f"{i:05d}.json").read_text()) for i in ids]
    f0 = me["f0"][ids] if "f0" in me else None
    print(f"{len(ids)} clips; variance kept by k PCs: " + ", ".join(
        f"{k}: {1 - (s[k:] ** 2).sum() / (s ** 2).sum():.4f}" for k in KS))
    for k in P_:
        m = np.array([r[k] for r in S])
        line = f"{k:6s}: misfit median {np.median(m):.2f} dB (IQR {np.percentile(m, 25):.2f}-{np.percentile(m, 75):.2f})"
        if k in rms:
            line += f"; shape RMS from truth {rms[k]:.4f}"
        if f0 is not None:
            th = np.quantile(f0, [1 / 3, 2 / 3])
            line += "; by f0 third " + ", ".join(f"{np.median(m[g]):.2f}" for g in (f0 < th[0], (f0 >= th[0]) & (f0 < th[1]), f0 >= th[1]))
        print(line, flush=True)


if __name__ == "__main__":
    main()
