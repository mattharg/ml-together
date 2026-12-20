#!/usr/bin/env python3
"""Print a notebook's cells, their code, and their recorded output."""
import json
import sys

for path in sys.argv[1:]:
    with open(path) as f:
        nb = json.load(f)

    print(f"\n{'#' * 70}")
    print(f"# {path}")
    print(f"{'#' * 70}")

    for i, cell in enumerate(nb.get("cells", []), 1):
        print()
        print("=" * 70)
        print(f"CELL {i}  ({cell.get('cell_type', '?')})")
        print("=" * 70)
        print("".join(cell.get("source", [])))

        for out in cell.get("outputs", []):
            otype = out.get("output_type", "output")
            if "text" in out:
                print(f"\n[{otype}]")
                print("".join(out["text"]))
            elif "data" in out:
                text = out["data"].get("text/plain", "")
                if isinstance(text, list):
                    text = "".join(text)
                print(f"\n[{otype}]")
                print(text)
            elif "traceback" in out:
                print(f"\n[{otype}]")
                print("".join(out["traceback"]))



