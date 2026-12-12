"""D-247 feasibility (cited as seen): does the closing-rate reading matter for the re-render? (a) across D-244's LS1 heads (all recipes,
both trunks, seeds): closing-rate Spearman against the moving-f0 misfit; (b) within heads, per clip: |log closing-rate
ratio| against the clip's re-render misfit (vibrato), Spearman; and the misfit in quartiles of closing-rate error."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def main():
    import d228_unnormalised_head as D8
    import d229_derivative_head as D9
    rows = []
    for rep, sub in (("reports/analysis/d244/d244.json", "cache/d244"), ("reports/analysis/d244/long/d244_long.json", "cache/d244/long"),
                     ("reports/analysis/d244/long_w1l/d244_long_w1l.json", "cache/d244/long_w1l")):
        J = json.loads((ROOT / rep).read_text())
        for h, v in J["heads"].items():
            if "_LS1_" in h and "_C_" not in h:
                rows.append((h, sub, v))
    k0 = next(iter(rows))[2]
    print("head keys:", sorted(k0.keys())[:20])
    cr = np.array([r[2].get("closing_rate_rho", np.nan) for r in rows])
    mm = np.array([r[2].get("moving_mean", np.nan) for r in rows])
    oq = np.array([r[2].get("stationary_oq_r2", np.nan) for r in rows])
    m = np.isfinite(cr) & np.isfinite(mm)
    if m.sum() > 3:
        print(f"(a) {m.sum()} LS1 heads: Spearman(closing rho, moving misfit) {spearmanr(cr[m], mm[m]).statistic:+.2f}; (OQ R2, misfit) {spearmanr(oq[m], mm[m]).statistic:+.2f}")
    Te = dict(np.load(ROOT / "cache/d244/truth_eval.npz"))
    tru = D8._shape(np.nan_to_num(Te["area"]))
    cr_t, _ = D9.closure(tru)
    for h, sub, _ in rows:
        if not any(t in h for t in ("bi1_W1_LS1_s243", "bi1_W1L_LS1_s243", "bi1_W3L_LS1_s243", "bi1_W10L_LS1_s243")):
            continue
        z = np.load(ROOT / sub / f"head_{h}.npz")
        est = D8._shape(z["est_vibrato"])
        cr_e, _ = D9.closure(est)
        ids, err, mf = [], [], []
        for f in sorted((ROOT / sub / "score").glob("*.json")):
            i = int(f.stem)
            s = json.loads(f.read_text())
            x = s.get("vibrato", {}).get(h)
            if x is None or not np.isfinite(cr_e[i]) or cr_t[i] <= 0 or cr_e[i] <= 0:
                continue
            ids.append(i); err.append(abs(np.log(cr_e[i] / cr_t[i]))); mf.append(x)
        err, mf = np.array(err), np.array(mf)
        q = np.quantile(err, [.25, .5, .75])
        bins = [mf[err <= q[0]], mf[(err > q[0]) & (err <= q[1])], mf[(err > q[1]) & (err <= q[2])], mf[err > q[2]]]
        print(f"(b) {h}: n {len(mf)}; Spearman(|log closing ratio|, misfit) {spearmanr(err, mf).statistic:+.2f}; "
              f"median misfit by closing-error quartile " + " / ".join(f"{np.median(b):.2f}" for b in bins)
              + f"; median closing ratio est/true {np.median(cr_e[ids] / cr_t[ids]):.2f}")


if __name__ == "__main__":
    main()
