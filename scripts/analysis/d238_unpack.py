r"""D-238 pre-registration, step 1: list (and with --extract, unpack) the healthy dev persons' recordings from
Saarbrücken's healthy.zip: the healthy
dev persons (none in a disorder group), the vowels folder only (not the sentences or the free-text remarks).

Reads only AufnahmeID, SprecherID and Geschlecht from the overview (never the dates, the diagnosis or the notes).
Dev persons come from the bench's tiers.json (D-095 amendment 1). Every member path is checked (relative, no '..',
under a numeric recording folder) and the sizes are summed before anything is written. Extraction goes into a new
directory; the zip is opened read-only from where it is.

    python scripts/analysis/d238_unpack.py OVERVIEW_DIR ZIP_DIR [--extract OUT_DIR]
"""
import csv
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


DISORDER_CSVS = ("Rekurrensparese", "Funktionelle_Dysphonie", "Hypofunktionelle_Dysphonie", "Phonasthenie")


def dev_recordings(ov_dir: Path) -> dict[str, tuple[str, str]]:
    import voice_analyser_bench.eval as ev

    tiers = json.loads((Path(ev.__file__).parent / "tiers.json").read_text(encoding="utf-8"))["speakers"]
    disorder = set()  # persons in a disorder group: their stratum isn't healthy (D-095), so they're left out here
    for stem in DISORDER_CSVS:
        with open(ov_dir / f"{stem}.csv", encoding="utf-8-sig", newline="") as f:
            disorder |= {r["SprecherID"] for r in csv.DictReader(f)}
    out = {}
    with open(ov_dir / "healthy.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            p = r["SprecherID"]
            if tiers.get(f"saarbruecken:{p}") == "dev" and p not in disorder:
                out[r["AufnahmeID"]] = (p, r["Geschlecht"])
    return out


def main(ov_dir: Path, zip_dir: Path, out: Path | None) -> None:
    recs = dev_recordings(ov_dir)
    z = zipfile.ZipFile(zip_dir / "healthy.zip")
    members, bad = [], []
    for info in z.infolist():
        p = PurePosixPath(info.filename)
        if len(p.parts) < 3 or p.parts[0] not in recs or p.parts[1] != "vowels" or info.is_dir():
            continue
        if p.is_absolute() or ".." in p.parts or "\\" in info.filename or ":" in info.filename:
            bad.append(info.filename)
            continue
        members.append(info)
    persons = {recs[PurePosixPath(m.filename).parts[0]][0] for m in members}
    sexes = Counter(recs[a][1] for a in {PurePosixPath(m.filename).parts[0] for m in members})
    print(f"dev recordings in the overview: {len(recs)}; in the zip: {len({PurePosixPath(m.filename).parts[0] for m in members})}"
          f" ({len(persons)} persons; recordings by sex {dict(sexes)})")
    print(f"members: {len(members)}, {sum(m.file_size for m in members) / 1e9:.2f} GB uncompressed; unsafe paths: {len(bad)}")
    pattern = Counter("/".join(PurePosixPath(m.filename).parts[1:-1]) + "/*" + Path(m.filename).suffix for m in members)
    print("layout:", dict(pattern.most_common(8)))
    stems = Counter(Path(m.filename).stem.split("-", 1)[-1] for m in members)
    print("file kinds:", dict(sorted(stems.items())))
    if bad:
        print("refusing: unsafe member paths", bad[:5])
        return
    if out is not None:
        if out.exists() and any(out.iterdir()):
            print(f"refusing: {out} exists and isn't empty")
            return
        out.mkdir(parents=True, exist_ok=True)
        for m in members:
            z.extract(m, out)
        (out / "dev_index.json").write_text(json.dumps({a: {"person": p, "sex": s} for a, (p, s) in sorted(recs.items())},
                                                       indent=1))
        print(f"extracted to {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    dest = None
    if "--extract" in args:
        i = args.index("--extract")
        dest = Path(args[i + 1])
        del args[i:i + 2]
    main(Path(args[0]), Path(args[1]), dest)
