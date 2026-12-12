"""D-246 diagnostic, exploratory, after the result: the predicted tract's closed poles F1-F3 against Praat's Burg formants on the same 1 s cut, by vowel
and recorded sex (medians), every 3rd kept recording, bi1 and bi2."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d246_real_round_trip as R  # noqa: E402

def _job(args):
    f, prms = args
    import parselmouth
    import d220_tract_emulator as E
    a, person, sex, v, p = f
    c = R.S8.cut(a, v, p)
    if c is None:
        return None
    y = np.asarray(c[0], float)[:int(R.P.FS)]
    snd = parselmouth.Sound(y, sampling_frequency=R.P.FS)
    fm = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5000 if sex == "m" else 5500)
    ts = np.linspace(R.P.MEAS[0], R.P.MEAS[1], 30)
    pr = [np.nanmedian([fm.get_value_at_time(k, t) for t in ts]) for k in (1, 2, 3)]
    out = {"v": v, "sex": sex, "praat": pr}
    fmax = E._fmax()
    for tk, prm in prms.items():
        out[tk] = None if prm is None else E._poles4(E._shape(prm), fmax)[:3].tolist()
    return out

if __name__ == "__main__":
    files, rows = R._rows()
    rows = rows[::3]
    tr = R._tracts()
    with ProcessPoolExecutor(12) as ex:
        res = [r for r in ex.map(_job, [(files[j], {tk: tr[tk][j] for tk in ("bi1", "bi2")}) for j in rows], chunksize=4) if r]
    print("median F1 / F2 / F3 (Hz): Praat | bi1 tract | bi2 tract; median cents error tract - Praat (bi1)")
    for v in ("a", "i", "u"):
        for s in ("m", "w"):
            rr = [r for r in res if r["v"] == v and r["sex"] == s and r["bi1"] is not None]
            Pr = np.array([r["praat"] for r in rr]); B1 = np.array([r["bi1"] for r in rr]); B2 = np.array([r["bi2"] for r in rr])
            ce = 1200 * np.log2(B1 / Pr)
            print(f"{v} {s} n {len(rr):3d}: " + " | ".join("/".join(f"{x:.0f}" for x in np.nanmedian(M, 0)) for M in (Pr, B1, B2))
                  + "; cents " + "/".join(f"{x:+.0f}" for x in np.nanmedian(ce, 0)))
