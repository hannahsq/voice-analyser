r"""Mechanics check (no model; considering.md 2026-12-02, after D-170): which nasal-tract ingredients move KL's murmur toward real ones? Continuous model, Story's
size, the /m/ and /n/ anchors, ports 1.04 / 1.09 cm2. Ingredients from Dang, Honda & Suzuki (1994): portion lengths,
areas and perimeters (Table II averages), four sinuses (Table IV, subject 4: volume, ostium radius and length, position),
two passages after the nasopharynx, yielding walls. Murmur minus mean vowel on the VQT bins (D-170 post hoc's measure;
real Common Voice: level -5.1 dB; bands +5.0 -3.1 -3.0 -4.2 at 40-300 / 300-1000 / 1000-3000 / 3000-8000 Hz).

    python nose_ingredients.py > reports/analysis/nose_ingredients/nose_ingredients.txt
"""
import numpy as np

BANDS = ((40, 300), (300, 1000), (1000, 3000), (3000, 8000))
L_PORTION = (3.9, 4.4, 3.4)
A_PORTION = (2.0, 2.43, 1.35)
PF_PORTION = (1.16, 3.65, 2.08)
# Dang et al. Table IV (subject 4): volume cm3, ostium radius cm, ostium length cm, position cm
SINUSES = {"SS_R": (8.36, 0.098, 0.391, 4.2), "SS_L": (5.74, 0.130, 0.293, 4.2),
           "MS_R": (11.0, 0.154, 0.451, 6.0), "MS_L": (9.92, 0.128, 0.375, 6.3)}


def profile(dx):
    n = int(round(sum(L_PORTION) / dx))
    x = (np.arange(n) + 0.5) * dx
    e = np.cumsum(L_PORTION)
    xs = [0, e[0] - 0.5, e[0] + 0.5, e[1] - 0.5, e[1] + 0.5, e[2]]
    a = np.interp(x, xs, [A_PORTION[0]] * 2 + [A_PORTION[1]] * 2 + [A_PORTION[2]] * 2)
    pf = np.interp(x, xs, [PF_PORTION[0]] * 2 + [PF_PORTION[1]] * 2 + [PF_PORTION[2]] * 2)
    return x, a, pf


def helm_z(s, vol, r, length, q):
    from voice_analyser_synth.synth.tube import C_CM_S, RHO

    m = RHO * (length + 1.7 * r) / (np.pi * r * r)
    cinv = RHO * C_CM_S**2 / vol
    return np.sqrt(cinv * m) / q + s * m + cinv / s


def chain(s, areas, pfs, dx, walls, shunts):
    """Chain matrix of sections (areas, per-section perimeter factor) with shunt impedances after given sections."""
    from voice_analyser_synth.synth.branches import _mul
    from voice_analyser_synth.synth.tube import TubeShape, chain_matrix

    one, zero = np.ones_like(s), np.zeros_like(s)
    M = (one, zero, zero, one)
    cuts = sorted(shunts)
    start = 0
    for k in cuts + [len(areas) - 1]:
        seg = slice(start, k + 1)
        if k + 1 > start:
            M = _mul(M, chain_matrix(s, TubeShape(areas[seg], np.full(k + 1 - start, dx), np.asarray(pfs)[seg][:, None]), walls=walls))
        if k in shunts:
            for z in shunts[k]:
                M = _mul(M, (one, zero, 1.0 / z(s), one))
        start = k + 1
    return M


def nose_terms(s, port, dx, walls, sinuses, split, q, loss=1.0):
    """(Y_in at the port, nostril flow per port pressure) of the nasal system."""
    from voice_analyser_synth.synth.tube import _radiation

    x, a, pf = profile(dx)
    pf = pf * loss  # boundary losses scale with the perimeter: a loss multiplier
    head = np.r_[port, a]
    pfh = np.r_[pf[0], pf]
    xh = np.r_[0.0, x]
    sh = {}

    def add(idx, spec):
        sh.setdefault(int(idx), []).append(lambda s, spec=spec: helm_z(s, *spec[:3], q))

    nb = int(np.searchsorted(xh, L_PORTION[0]))  # bifurcation after the nasopharynx
    if not split:
        for name, spec in sinuses.items():
            add(np.searchsorted(xh, spec[3]), spec)
        A, B, C, D = chain(s, head, pfh, dx, walls, sh)
        zr = _radiation(s, a[-1])
        return (C * zr + D) / (A * zr + B), 1.0 / (A * zr + B)
    A0, B0, C0, D0 = chain(s, head[:nb], pfh[:nb], dx, walls, {})
    yb, out = 0.0, 0.0
    for side, share in (("L", 0.58), ("R", 0.42)):
        shs = {}
        for name, spec in sinuses.items():
            if name.endswith(side):
                shs.setdefault(int(np.searchsorted(xh[nb:], spec[3])), []).append(lambda s, spec=spec: helm_z(s, *spec[:3], q))
        Ai, Bi, Ci, Di = chain(s, head[nb:] * share, pfh[nb:], dx, walls, shs)
        zr = _radiation(s, a[-1] * share)
        yb = yb + (Ci * zr + Di) / (Ai * zr + Bi)
        out = out + 1.0 / (Ai * zr + Bi)
    den = A0 + B0 * yb
    return (C0 + D0 * yb) / den, out / den


def murmur_H(f, oral, j, port, dx, **kw):
    from voice_analyser_synth.synth import branches as br
    from voice_analyser_synth.synth.tube import TubeShape, chain_matrix

    s = 2j * np.pi * np.asarray(f)
    k0 = br.closure_section(oral.areas)
    lo = TubeShape(oral.areas[: j + 1], oral.lengths[: j + 1])
    hi = TubeShape(oral.areas[j + 1: k0], oral.lengths[j + 1: k0])
    _, _, Cl, Dl = chain_matrix(s, lo)
    Ah, _, Ch, _ = chain_matrix(s, hi)
    yn, out = nose_terms(s, port, dx, **kw)
    return Ah * out / (Cl * Ah + Dl * (Ch + yn * Ah))


def measure(Hm, Hv, f):
    dm = 20 * np.log10(np.abs(Hm))
    lv, bs = [], []
    for H in Hv:
        dv = 20 * np.log10(np.abs(H))
        lv.append(dm.mean() - dv.mean())
        bs.append([(dm[(f >= lo) & (f < hi)].mean() - dm.mean()) - (dv[(f >= lo) & (f < hi)].mean() - dv.mean()) for lo, hi in BANDS])
    return float(np.mean(lv)), np.mean(bs, 0)


def peaks(H, f, fmax=2000):
    d = 20 * np.log10(np.abs(H))
    i = np.flatnonzero((d[1:-1] > d[:-2]) & (d[1:-1] > d[2:])) + 1
    k = np.flatnonzero((d[1:-1] < d[:-2]) & (d[1:-1] < d[2:])) + 1
    return np.round(f[i][f[i] < fmax]).astype(int).tolist(), len(k[f[k] < fmax])


def main():
    from voice_analyser_synth.synth import branches as br
    from voice_analyser_synth.synth import kl, murmur, tube
    from vocal_analysis.features.vqt import bin_frequencies

    dx = kl.section_length()
    f = bin_frequencies()
    f = f[f < 8000]
    spk = tube.TubeSpeaker(tube.STORY_LENGTH_CM, np.ones(44), 1.0, 1.0, 1.0, 1.0)
    Hv = []
    for v in ("A", "i", "u", "E", "o"):
        a = kl.uniform_areas(tube.build_shape(*tube.STORY_VOWELS[v], tube.STORY_LENGTH_CM))
        Hv.append(tube.transfer(f, tube.TubeShape(a, np.full(len(a), dx))))
    one_sinus = {"MS": (33.0, 0.198, 0.41, 6.1)}  # both maxillary sinuses lumped (combined ostium area)
    variants = {
        "B  Dang geometry, one lumped sinus, rigid": dict(walls=False, sinuses=one_sinus, split=False, q=6.0),
        "C  + yielding walls": dict(walls=True, sinuses=one_sinus, split=False, q=6.0),
        "D  + four sinuses (Table IV)": dict(walls=True, sinuses=SINUSES, split=False, q=6.0),
        "E  + two passages (0.58 / 0.42)": dict(walls=True, sinuses=SINUSES, split=True, q=6.0),
        "E' sinus Q 3 (lossier ostia)": dict(walls=True, sinuses=SINUSES, split=True, q=3.0),
        "F2 E with nasal losses x2": dict(walls=True, sinuses=SINUSES, split=True, q=6.0, loss=2.0),
        "F4 E with nasal losses x4": dict(walls=True, sinuses=SINUSES, split=True, q=6.0, loss=4.0),
        "F8 E with nasal losses x8": dict(walls=True, sinuses=SINUSES, split=True, q=6.0, loss=8.0),
    }
    for place in ("m", "n"):
        s = murmur.murmur_shape(place, spk)
        a = kl._controls([s], kl.OVERSAMPLE, None, True)[0][0]
        oral = tube.TubeShape(a, np.full(len(a), dx))
        j = br.port_junction(br.port_position_cm(s), len(a), dx)
        print(f"== /{place}/")
        for name, kw in variants.items():
            H = murmur_H(f, oral, j, murmur.STH96_PORT_CM2[place], dx, **kw)
            lvl, b = measure(H, Hv, f)
            pk, nd = peaks(H, f)
            print(f"  {name}: level {lvl:+.1f} dB; bands " + " ".join(f"{x:+.1f}" for x in b) + f"; peaks < 2 kHz {pk}, dips {nd}")
    print("real (Common Voice): level -5.1 dB; bands +5.0 -3.1 -3.0 -4.2")


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
