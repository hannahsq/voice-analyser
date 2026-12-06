r"""D-199 part 2, post hoc (labelled in the log): why LF's held-out timing failed. Compares the cascade's uncoupled LF flow
table with the references' measured (coupled) flow, and reruns the timing check with g = the measured flow."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/analysis")
import d199_source_fitted_aspiration as m
if __name__ == "__main__":
    out = Path("cache/d199")
    fit_rows = [r for e in m.ENGINES for r in m._split(m._load(out, e, "lf"), "lf", False)]
    held = [r for e in m.ENGINES for r in m._split(m._load(out, e, "lf"), "lf", True)]
    pk_tab = [m._peak_phase(m.model_flow("lf", r)) for r in held]
    pk_meas = [m._peak_phase(np.asarray(r["flow_profile"])) for r in held]
    pk_noise = [m._peak_phase(np.asarray(r["timing"])) for r in held]
    print("held-out LF peaks: table g median %.3f, measured flow %.3f, noise %.3f" % (np.median(pk_tab), np.median(pk_meas), np.median(pk_noise)))
    rc = [np.corrcoef(m.model_flow("lf", r), r["flow_profile"])[0, 1] for r in held]
    print("r(table g, measured flow) median %.3f" % np.median(rc))
    by = {}
    for r in held:
        by.setdefault(r["rd"] < 1.0, []).append(m._circ(m._peak_phase(m.model_flow("lf", r)), m._peak_phase(np.asarray(r["flow_profile"]))))
    print("table-vs-measured peak distance, Rd<1: %.3f (n %d), Rd>=1: %.3f (n %d)" % (np.median(by[True]), len(by[True]), np.median(by[False]), len(by[False])))
    # post hoc: g = the measured flow, as for the other sources
    X, fk = [], []
    for r in fit_rows:
        g = np.asarray(r["flow_profile"]) / np.max(r["flow_profile"])
        fk.append(m._fit_timing_clip(g, np.asarray(r["timing"]))); X.append(np.r_[1.0, m._terms("lf", r)])
    X, fk = np.array(X), np.array(fk)
    cf = np.linalg.lstsq(X, fk[:, 0], rcond=None)[0]; ck = np.linalg.lstsq(X, fk[:, 1], rcond=None)[0]
    rs, dp = [], []
    for r in held:
        x = np.r_[1.0, m._terms("lf", r)]
        g = np.asarray(r["flow_profile"]) / np.max(r["flow_profile"])
        p = m.timing_profile(g, float(np.clip(cf @ x, 0, .99)), float(max(ck @ x, .1)))
        rs.append(np.corrcoef(p, r["timing"])[0, 1]); dp.append(m._circ(m._peak_phase(p), m._peak_phase(np.asarray(r["timing"]))))
    print("post hoc, g = measured flow: median r %.3f, peak distance %.3f" % (np.median(rs), np.median(dp)))
