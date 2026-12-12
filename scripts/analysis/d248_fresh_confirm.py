r"""D-248 (D-247's stage 2): does D-247's chosen pulse recipe meet A3's bars on fresh evaluation draws?

Fresh draws: D-223's renderer with evaluation seed 5248, 1,500 draws (no training split), in D-244's four versions
(stationary; D-236's vibrato, drift and fast glides). Every feature and trunk pass is the existing one, unchanged, with
its cache redirected (environment, set by scripts/analysis/chains/d248.sh):
  D223_CACHE=cache/d248/d223  D223_SEED_EVAL=5248  D223_NEVAL=1500  D223_NTRAIN=0
  D224_CACHE  D225_CACHE  D233_CACHE  D234_CACHE  D235_CACHE  D236_CACHE  D243_CACHE  under cache/d248/
D-231's lag (cache/d231/feat_train.npz) is the training split's, as before. The empty training split is dropped from
D-223's set list in this process, so passes that loop over it see the evaluation draws only.

The chosen arm's 80-epoch checkpoints (runs/d247/ckpt, both trunks and seeds) are applied with no retraining; the
estimates are written as D-247's head files into D243_CACHE, then scored with D-247's (D-243's) scorer.

Commands: stage NAME (one feature pass; see STAGES) | estimate | score | report
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
assert os.environ.get("D223_NTRAIN") == "0" and "d248" in os.environ.get("D243_CACHE", ""), "run through chains/d248.sh"
import d223_area_pulse_probe as P  # noqa: E402

P.SETS.pop("train", None)  # the fresh draws are evaluation only

import d243_a3_pulse_head as H  # noqa: E402
import d247_norm_tv as D47  # noqa: E402

REP = Path(os.environ.get("D248_REP", ROOT / "reports/analysis/d248"))
D247_JSON = ROOT / "reports/analysis/d247/d247.json"
SEEDS, TRUNKS = D47.SEEDS, D47.TRUNKS
BAR, BAR_OQ = H.BAR, H.BAR_OQ


def _stage(name):
    import d224_pulse_sources as Q
    import d225_hb_pulse_head as R
    import d233_estimated_f0 as D33
    import d234_short_frames as D34
    import d235_all_short_frames as D35
    import d236_moving_f0 as D36
    {"trunk_h": Q.features, "inputs": Q.inputs, "f0_stat": D33.f0_pass, "pds": D34.feats, "prep": R.prep,
     "feats_stat": D35.feats, "f0_moving": D36.f0_pass, "feats_moving": D36.feats, "truth": H.truth}[name]()


def choice():
    ch = json.loads(D247_JSON.read_text())["readings"].get("choice")
    if not ch:
        raise SystemExit("D-247 chose no arm; D-248 does not run (its stage 2 is conditional on a choice)")
    return ch


def estimate():
    import torch
    ch = choice()
    for tk in TRUNKS:
        for seed in SEEDS:
            out = H.CACHE / f"head_{D47._name(ch, tk, seed)}.npz"
            if out.exists():
                continue
            ck = torch.load(D47.CKPT / f"{D47._name(ch, tk, seed)}_e080.pt", weights_only=False)
            assert ck["epoch"] == 80 and ck["arm"] == ch and ck["trunk"] == tk
            st = ck["state"]
            net = torch.nn.Sequential(torch.nn.Linear(st["0.weight"].shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                      torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                      torch.nn.Linear(256, H.NP)).double()
            net.load_state_dict(st)
            net.eval()
            est = {}
            with torch.no_grad():
                for v in H.VERSIONS:
                    Xe = H._inputs(tk, v)
                    ok = np.all(np.isfinite(H.Q._arm_X("eval", f"H_{tk}")), 1) if v == "stationary" else np.isfinite(Xe[:, 0])
                    XE = torch.from_numpy(np.nan_to_num((np.where(ok[:, None], Xe, 0) - ck["mx"]) / ck["sx"]).astype(np.float64))
                    e = torch.nn.functional.softplus(net(XE)).numpy()
                    e[~ok] = np.nan
                    est[v] = e
            np.savez(out, **{f"est_{v}": e for v, e in est.items()}, final_held=np.nan)
            print(f"estimates {D47._name(ch, tk, seed)}: " + ", ".join(f"{v} {int(np.isfinite(e[:, 0]).sum())}" for v, e in est.items()), flush=True)


def report():
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(248)
    ch = choice()
    Te = H._T("eval")
    ids = [i for i in H._ids("eval") if np.isfinite(Te["peak"][i])]
    S = [json.loads((H.CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids]
    tru = H.D8._shape(Te["area"][ids])
    oq_t = H.R.oq128(tru)
    V, K = H.VERSIONS, H.D36.KINDS

    def col(n, v):
        return np.array([s[v].get(n) if s[v].get(n) is not None else np.nan for s in S], float)
    J = {"choice": ch, "n_clips": len(S), "heads": {}, "seed_means": {}, "readings": {}}
    L = [f"D-248: D-247's chosen arm ({ch}, 80-epoch checkpoints, no retraining) on fresh evaluation draws (seed 5248). "
         f"{len(S)} clips; median re-render misfit (dB) with 95 % bootstrap intervals; OQ R^2 from the stationary estimates."]
    L.append("truth (floor): " + " / ".join(f"{v} {H._boot(col('truth', v), rng)[0]:.2f}" for v in V))
    for tk in TRUNKS:
        for seed in SEEDS:
            n = D47._name(ch, tk, seed)
            z = np.load(H.CACHE / f"head_{n}.npz")
            row = {v: H._boot(col(n, v), rng) for v in V}
            row["oq_r2"] = H._r2(oq_t, H.R.oq128(H.D8._shape(z["est_stationary"][ids])))
            J["heads"][n] = row
            L.append(f"{n}: " + ", ".join(f"{v} {row[v][0]:.2f} [{row[v][1]:.2f}, {row[v][2]:.2f}] (n {row[v][3]})" for v in V)
                     + f"; OQ R^2 {row['oq_r2']:.2f}")
    ok_all = True
    for tk in TRUNKS:
        hs = [J["heads"][D47._name(ch, tk, s)] for s in SEEDS]
        m = {v: float(np.mean([h[v][0] for h in hs])) for v in V}
        m["oq_r2"] = float(np.mean([h["oq_r2"] for h in hs]))
        J["seed_means"][tk] = m
        ok = all(m[k] <= BAR for k in K) and m["oq_r2"] >= BAR_OQ
        ok_all &= ok
        L.append(f"{tk} seed mean: " + ", ".join(f"{v} {m[v]:.2f}" for v in V) + f"; OQ R^2 {m['oq_r2']:.2f} -> "
                 + ("meets A3's bars" if ok else "misses A3's bars"))
    J["readings"]["adopt"] = bool(ok_all)
    L.append(f"Reading: A3's recipe ({ch}) " + ("is adopted (meets the bars on both trunks)." if ok_all else
             "is not adopted (misses a bar on at least one trunk)."))
    (REP / "d248.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d248.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stage":
        _stage(sys.argv[2])
    elif cmd == "score":
        D47.score()
    else:
        {"estimate": estimate, "report": report}[cmd]()
