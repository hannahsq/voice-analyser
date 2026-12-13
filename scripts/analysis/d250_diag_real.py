"""D-250, exploratory after the result (not registered): D-250's direct F1-F3 readers (R, W; seed means) on the
Saarbruecken dev recordings' trunk features (D-238's per-recording h, as D-246's tract head used), against Praat's
Burg formants on the same cut (D-246's diagnostic), by vowel and recorded sex; every 3rd kept recording. Also
the synthetic /i/ breakdown by F1/f0 that motivated it (D-250's fresh clips)."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d246_real_round_trip as R  # noqa: E402


def _praat(f):
    import parselmouth
    a, person, sex, v, p = f
    c = R.S8.cut(a, v, p)
    if c is None:
        return None
    y = np.asarray(c[0], float)[:int(R.P.FS)]
    snd = parselmouth.Sound(y, sampling_frequency=R.P.FS)
    fm = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5000 if sex == "m" else 5500)
    ts = np.linspace(R.P.MEAS[0], R.P.MEAS[1], 30)
    pr = [np.nanmedian([fm.get_value_at_time(k, t) for t in ts]) for k in (1, 2, 3)]
    f0 = snd.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=600).selected_array["frequency"]
    return {"v": v, "sex": sex, "praat": pr, "f0": float(np.median(f0[f0 > 0])) if np.any(f0 > 0) else np.nan}


def _readers(H):
    import torch
    import d250_close_f1_probe as P50
    out = {}
    for arm in ("R", "W"):
        for tk in ("bi1", "bi2"):
            ps = []
            for s in P50.SEEDS:
                z = torch.load(P50.C50 / "readers" / f"{arm}_{tk}_s{s}.pt", map_location="cpu", weights_only=False)
                net = P50._net(arm, z["din"])
                net.load_state_dict(z["state"])
                net.eval()
                x = H[tk]
                ok = np.all(np.isfinite(x), 1)
                with torch.inference_mode():
                    p = net(torch.from_numpy(((np.where(ok[:, None], x, 0) - z["mx"]) / z["sx"]).astype(np.float32))).numpy()
                p[~ok] = np.nan
                ps.append(p)
            out[f"{arm} {tk}"] = 1000 * 2 ** np.mean(ps, 0)
    return out


if __name__ == "__main__":
    files, rows = R._rows()
    rows = rows[::3]
    z = np.load(ROOT / "cache/d238/trunk.npz")
    H = {tk: z[f"h_{tk}"].astype(np.float32) for tk in ("bi1", "bi2")}
    Rd = _readers(H)
    with ProcessPoolExecutor(12) as ex:
        pr = list(ex.map(_praat, [files[j] for j in rows], chunksize=4))
    L, res = ["Median F1/F2/F3 (Hz): Praat | readers (seed means); median cents reader - Praat; median f0 (Praat), F1/f0"], {}
    for v in ("a", "i", "u"):
        for s in ("m", "w"):
            k = [i for i, r in enumerate(pr) if r and r["v"] == v and r["sex"] == s]
            Pr = np.array([pr[i]["praat"] for i in k])
            f0 = np.array([pr[i]["f0"] for i in k])
            parts = []
            for name, M in Rd.items():
                X = M[[rows[i] for i in k]]
                ce = np.nanmedian(1200 * np.log2(X / Pr), 0)
                parts.append(f"{name} " + "/".join(f"{x:.0f}" for x in np.nanmedian(X, 0)) + " (" + "/".join(f"{c:+.0f}" for c in ce) + ")")
                res[f"{v} {s} {name}"] = {"median_Hz": np.nanmedian(X, 0).tolist(), "cents": ce.tolist()}
            res[f"{v} {s} praat"] = {"median_Hz": np.nanmedian(Pr, 0).tolist(), "f0": float(np.nanmedian(f0)), "n": len(k)}
            L.append(f"{v} {s} n {len(k)}: Praat " + "/".join(f"{x:.0f}" for x in np.nanmedian(Pr, 0))
                     + f", f0 {np.nanmedian(f0):.0f}, F1/f0 {np.nanmedian(Pr[:, 0] / f0):.2f} | " + "; ".join(parts))
    out = ROOT / "reports/analysis/d250"
    (out / "diag_real.json").write_text(json.dumps(res, indent=1))
    (out / "diag_real.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
