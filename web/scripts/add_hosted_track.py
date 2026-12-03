"""Adds a track to a cell type of the site, a methylation level or a set of chromatin states.

    python web/scripts/add_hosted_track.py DATA_DIR CELL ID FILE --label LABEL [--colour N] [--note TEXT]

FILE is a bigWig, or a BED or bedGraph file that may be gzip compressed. It is copied to
`cell_types/<CELL>/tracks/` and the catalog gets the track under the cell type as `tracks.<ID>`,
with a copy of the catalog as it was beside it, `catalog.json.before-track-<CELL>-<ID>`. A job of
the cell type then offers the track in Add a track. A track of that id that the cell type has is
not replaced. Remove it from the catalog by hand first.

The script reads the first megabases of chromosome 1 from the copy with the reader of the site and
prints what it holds. A file the site cannot read is reported and the catalog stays as it was.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))


def main() -> None:
    from gnome3d_web.tracks.read import TrackError, read_file  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("cell")
    ap.add_argument("id")
    ap.add_argument("file", type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--colour", type=int, default=0, help="the slot of the colour a job gives the track at first, 0 to 5")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    catalog_path = a.data_dir / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    cell = catalog.get("cell_types", {}).get(a.cell)
    if cell is None:
        sys.exit(f"{catalog_path} has no cell type {a.cell}. It has {', '.join(catalog.get('cell_types', {}))}.")
    if a.id in cell.get("tracks", {}):
        sys.exit(f"{a.cell} has the track {a.id}. Remove it from {catalog_path} first.")
    folder = a.data_dir / cell["dir"] / "tracks"
    folder.mkdir(parents=True, exist_ok=True)
    kept = folder / a.file.name
    if kept.exists():
        sys.exit(f"{kept} exists. Give the file another name or move the one that is there.")
    shutil.copyfile(a.file, kept)
    try:
        w = read_file(kept, "chr1", 0, 20_000_000)
    except TrackError as e:
        kept.unlink()
        sys.exit(f"{a.file}: {e.found} {e.fix}")
    what = f"{len(w.states)} states: {', '.join(s['name'] for s in w.states)}" if w.kind == "states" else w.kind
    print(f"{kept.name}: {what}, {len(w.start):,} rows in chr1:0-20,000,000")
    before = catalog_path.with_name(f"catalog.json.before-track-{a.cell}-{a.id}")
    if not before.exists():
        shutil.copyfile(catalog_path, before)
    cell.setdefault("tracks", {})[a.id] = {"label": a.label, "file": f"tracks/{kept.name}", "colour": a.colour, **({"note": a.note} if a.note else {})}
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n")
    print(f"{a.cell} has the track {a.id}, {a.label}")


if __name__ == "__main__":
    main()
