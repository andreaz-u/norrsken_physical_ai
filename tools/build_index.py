"""Rebuild data/scenarios/index.csv from the scenario JSON files on disk (resume / partial pools)."""
import csv, json, sys
from multiprocessing import Pool
from hsutil import p
from sim.sampler import summary_row


def row(f):
    try:
        return summary_row(json.loads(f.read_text()))
    except Exception:
        return None


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data/scenarios/index.csv"
    files = sorted(p("data/scenarios").glob("scenario_*.json"))
    with Pool(7) as pool:
        rows = [r for r in pool.map(row, files, chunksize=64) if r]
    rows.sort(key=lambda r: r["id"])
    with open(p(out), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(len(rows), "->", out)
