"""D-224 result check: is the re-render misfit invariant to the label's circular shift? 60 D-223 evaluation clips (results seen)."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, "scripts/analysis")


def one(args):
    import d223_area_pulse_probe as P
    i, pulses = args
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    z = np.load(P.CACHE / "eval" / f"{i:05d}.npz")
    y, peak = z["audio"].astype(np.float64), float(z["peak"])
    resp, gN = P._geom(d9, d)
    return {k: P.misfit(y, P.rerender(P.area_from(c, d["f0"], len(y), peak), resp, gN, len(y)), d["f0"])["all"]
            for k, c in pulses.items()}


def main():
    import d223_area_pulse_probe as P
    import d224_pulse_sources as Q
    me, mt = P._meta("eval"), P._meta("train")
    Lt = mt["label"][mt["valid"]].astype(float)
    null_min, null_pk = Lt.mean(0), Q.centre(Lt).mean(0)
    ids = np.flatnonzero(me["valid"])[:60]
    jobs = []
    for i in ids:
        lab = me["label"][i].astype(float)
        pk = Q.centre(lab[None])[0]
        jobs.append((int(i), {"label_minfirst": lab, "label_peak": pk, "label_shift32": np.roll(lab, 32),
                              "null_minfirst": null_min, "null_peak": null_pk, "null_peak_shift64": np.roll(null_pk, 64)}))
    with ProcessPoolExecutor(24) as ex:
        R = list(ex.map(one, jobs))
    for k in R[0]:
        print(f"{k:18s} median {np.median([r[k] for r in R]):.2f}")
    print("null min-first first/last points", null_min[:3].round(3), "peak-centred", null_pk[:3].round(3), null_pk.min().round(3))


if __name__ == "__main__":
    main()
