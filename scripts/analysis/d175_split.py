r"""D-175: which half of CHIMERA's tract carries its 4 dB on /n/ in our continuous model (Part 1), and is our full
transfer comparable to Fujimura's rebuilt pole-zero spectra (Part 2)? No model. See decisions.md D-175.

Part 1 arms (current central nose, STH96's ports, Story's vowels through `tube.transfer`): C0 STH96 / STH96; C1
CHIMERA / CHIMERA; P CHIMERA's pharynx with STH96's oral part; O the reverse; E (reported) STH96 with its first 2.4 cm
taken from CHIMERA. Part 2 scores each arm, and D-174's best candidate, as the full transfer, rebuilt from all its
poles and zeros to 7.5 kHz (R-all), and rebuilt as Fujimura's fits were (R-fuj).

CHIMERA's nodes come from D-173's `shapes` output: $CHIMERA_SHAPES (a csv), else made with $CHIMERA_DRIVER.

    python d175_split.py WORK_DIR OUT_DIR
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

VOWELS = ("A", "i", "u", "E", "o")
TOP = {"m": 2300.0, "n": 3000.0}
FUJ = {"m": (4.05, -4.15, 0.65), "n": (4.3, -2.1, -2.0)}
CHIMERA_CLOSED = 2e-4
EPI_SECTIONS = 6
R_FUJ = {"m": dict(pole_max=2600.0, zero_max=2300.0, real_zeros=(1000.0, 2000.0), extra_poles=()),
         "n": dict(pole_max=3700.0, zero_max=3100.0, real_zeros=(),
                   extra_poles=((4500.0, 200.0), (5000.0, 200.0), (5500.0, 200.0), (7000.0, 200.0)))}


def main(work: Path, out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d174_fit as d174
    import fujimura_check as fc
    from voice_analyser_synth.synth import branches as br
    from voice_analyser_synth.synth import kl, murmur, tube
    from vocal_analysis.features.vqt import bin_frequencies

    d174.patch_branches(br)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    csv = os.environ.get("CHIMERA_SHAPES")
    if not csv:
        csv = str(work / "chimera_shapes.csv")
        env = {k: v for k, v in os.environ.items() if k not in ("D171", "VELUM")}
        subprocess.run([os.environ["CHIMERA_DRIVER"], "shapes", csv], env=env, check=True)
    ch = {}
    for r in Path(csv).read_text(encoding="utf-8").splitlines()[1:]:
        p = r.split(",")
        ph_len, or_len, n_ph, n_or = float(p[1]), float(p[2]), int(p[3]), int(p[4])
        a = np.array([float(x) for x in p[5:]])
        a[a < CHIMERA_CLOSED] = 0.0
        ch[p[0]] = dict(ph=a[:n_ph], ph_l=np.full(n_ph, ph_len / n_ph), oral=a[n_ph:], or_l=np.full(n_or, or_len / n_or))

    dx = kl.section_length()
    f = bin_frequencies()
    vt = [kl.uniform_areas(tube.build_shape(*tube.STORY_VOWELS[v], tube.STORY_LENGTH_CM)) for v in VOWELS]
    vow = np.array([20 * np.log10(np.abs(tube.transfer(f, tube.TubeShape(a, np.full(len(a), dx))))) for a in vt])
    spk = tube.TubeSpeaker(tube.STORY_LENGTH_CM, np.ones(44), 1.0, 1.0, 1.0, 1.0)
    n0 = br.nasal(tube.STORY_LENGTH_CM, dx)
    PH = tube.PHARYNX_SECTIONS

    def arms(pl: str) -> dict:
        s = murmur.murmur_shape(pl, spk)
        c = ch[pl]
        sa, sl = np.asarray(s.areas, float), np.asarray(s.lengths, float)
        epi_len = sl[:EPI_SECTIONS].sum()
        edges = np.r_[0.0, np.cumsum(c["ph_l"])]
        vol = np.r_[0.0, np.cumsum(c["ph"] * c["ph_l"])]
        xe = np.r_[0.0, np.cumsum(sl[:EPI_SECTIONS])]
        e_areas = np.diff(np.interp(xe, edges, vol)) / np.diff(xe)
        assert xe[-1] <= edges[-1] and abs(xe[-1] - epi_len) < 1e-9
        return {
            "C0": (sa, sl, sl[:PH].sum()),
            "C1": (np.r_[c["ph"], c["oral"]], np.r_[c["ph_l"], c["or_l"]], c["ph_l"].sum()),
            "P": (np.r_[c["ph"], sa[PH:]], np.r_[c["ph_l"], sl[PH:]], c["ph_l"].sum()),
            "O": (np.r_[sa[:PH], c["oral"]], np.r_[sl[:PH], c["or_l"]], sl[:PH].sum()),
            "E": (np.r_[e_areas, sa[EPI_SECTIONS:]], sl, sl[:PH].sum()),
        }

    def score(pl: str, areas, lengths, port_cm: float, nas) -> dict:
        a = kl._controls([tube.TubeShape(areas, lengths, 1.0)], kl.OVERSAMPLE, None, True)[0][0]
        oral = tube.TubeShape(a, np.full(len(a), dx))
        j = br.port_junction(port_cm, len(a), dx)
        port = murmur.STH96_PORT_CM2[pl]
        ref = fc.bands(vow, f, TOP[pl]).mean(0)
        full = 20 * np.log10(np.abs(br.murmur_transfer(f, oral, j, port, nas)))
        mu = br.murmur_poles(oral, j, port, nas, 7500.0)
        P = list(zip(mu.F, mu.B))
        Z = list(zip(mu.zeros_F, mu.zeros_B)) + [(mu.sinus_F, mu.sinus_B)]
        rall = 20 * np.log10(np.abs(fc.pz(f, P, Z)))
        rf = R_FUJ[pl]
        Pf = [p for p in P if p[0] <= rf["pole_max"]] + list(rf["extra_poles"])
        Zf = [z for z in Z if z[0] <= rf["zero_max"]]
        rfuj = 20 * np.log10(np.abs(fc.pz(f, Pf, Zf, rf["real_zeros"])))
        res = {k: [round(float(x), 2) for x in fc.bands(d, f, TOP[pl]) - ref] for k, d in (("full", full), ("R-all", rall), ("R-fuj", rfuj))}
        res["poles"] = [f"{F:.0f}({B:.0f})" for F, B in P[:6]]
        res["zeros"] = [f"{F:.0f}({B:.0f})" for F, B in Z]
        res["port_cm"] = round(port_cm, 2)
        res["length_cm"] = round(float(np.sum(lengths)), 2)
        return res

    def fmt(b):
        return " ".join(f"{x:+.1f}" for x in b)

    res = {}
    lines = ["D-175: murmur minus vowel, Fujimura's bands 100-300 / 300-1000 / 1000-TOP (dB); full transfer | R-all | R-fuj",
             "Fujimura: /m/ +4.05 -4.15 +0.65 (mean of his two sets), /n/ +4.3 -2.1 -2.0"]
    for pl in ("m", "n"):
        lines.append(f"== /{pl}/ (current central nose)")
        for key, (a, l, port_cm) in arms(pl).items():
            r = score(pl, a, l, port_cm, n0)
            res[f"{key}|{pl}"] = r
            lines.append(f"  {key:3s} full {fmt(r['full'])} | R-all {fmt(r['R-all'])} | R-fuj {fmt(r['R-fuj'])}; length {r['length_cm']} cm, "
                         f"port {r['port_cm']} cm; poles {' '.join(r['poles'])}; zeros {' '.join(r['zeros'])}")
    # D-174's best candidate: Dang's nose x1 with the 2.0 cm filled neck (/n/); /m/ unchanged in shape
    n1 = d174.dang_nose(br, dx)
    lines.append("== D-174's best candidate (Dang's nose x1; /n/ with the 2.0 cm filled neck)")
    for pl in ("m", "n"):
        s = murmur.murmur_shape(pl, spk)
        a = np.asarray(s.areas, float)
        if pl == "n":
            a = d174.n_variant(a, "F", 2.0, float(s.lengths[0]), tube.PHARYNX_SECTIONS)
        r = score(pl, a, np.asarray(s.lengths, float), float(np.sum(s.lengths[:tube.PHARYNX_SECTIONS])), n1)
        r["T4_R-fuj"] = bool(np.all(np.abs(np.array(r["R-fuj"]) - np.array(FUJ[pl])) <= 2.0))
        res[f"D174best|{pl}"] = r
        lines.append(f"  /{pl}/ full {fmt(r['full'])} | R-all {fmt(r['R-all'])} | R-fuj {fmt(r['R-fuj'])}; T4 on R-fuj: {r['T4_R-fuj']}")
    # readings
    fall = {k: res[f"C0|n"]["full"][2] - res[f"{k}|n"]["full"][2] for k in ("C1", "P", "O", "E")}
    carries = {k: fall[k] >= 3.0 for k in ("P", "O")}
    if carries["P"] and carries["O"]:
        v1 = "either"
    elif carries["P"]:
        v1 = "the pharynx"
    elif carries["O"]:
        v1 = "the oral part"
    elif fall["C1"] >= 3.0:
        v1 = "both together"
    else:
        v1 = "none (C1 itself under 3 dB)"
    lines.append("Part 1: /n/'s 1000-TOP band, fall from C0 (full): " + ", ".join(f"{k} {v:+.1f}" for k, v in fall.items()) + f" -> {v1}")
    meth = {pl: res[f"C0|{pl}"]["full"][2] - res[f"C0|{pl}"]["R-fuj"][2] for pl in ("m", "n")}
    v2 = "the method matters" if any(abs(v) >= 2.0 for v in meth.values()) else "the method doesn't matter"
    lines.append("Part 2: C0's 1000-TOP band, full minus R-fuj: " + ", ".join(f"/{pl}/ {v:+.1f}" for pl, v in meth.items()) + f" -> {v2}")
    res["readings"] = {"part1": v1, "part2": v2, "fall": fall, "method": meth}
    print("\n".join(lines))
    (out / "d175.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d175.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
