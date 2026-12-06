"""Download the Tier B greyscale scans (#40) into data/matson/tier_b/.

Tier B = the 437 ids in results_tier_b_*.csv (Laure's baseline runs), minus the hand-coloured
lantern slides (their colour was painted on, #27) and the 'about-this-collection'
placeholder image, so 408 real greyscale scans. Writes the id
list to splits/tier_b.csv. Uses ingest.fetch (same User-Agent, retries) with a short pause.

Usage
  python scripts/fetch_tier_b.py
"""

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ingest import fetch  # noqa: E402

OUT = Path("data/matson/tier_b")
LIST = Path("splits/tier_b.csv")


def main():
    with open("results_tier_b_eccv16.csv", encoding="utf-8") as f:
        ids = sorted({r["id"] for r in csv.DictReader(f)})
    with open("matson.csv", encoding="utf-8") as f:
        meta = {r["id"]: r for r in csv.DictReader(f)}
    # drop hand-coloured slides, and the collection placeholder image (not a scan)
    keep = [i for i in ids if i.isdigit() and "hand-color" not in meta[i]["medium"].lower()]
    print(f"{len(ids)} Tier B ids, {len(ids) - len(keep)} dropped (hand-coloured + placeholder), {len(keep)} to fetch")

    LIST.parent.mkdir(exist_ok=True)
    with open(LIST, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "medium", "title"])
        w.writerows([i, meta[i]["medium"], meta[i]["title"]] for i in keep)

    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    for n, i in enumerate(keep, 1):
        dst = OUT / f"{i}.jpg"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        try:
            blob = fetch(meta[i]["image_url"])
            if not blob:
                raise RuntimeError("empty response")
            dst.write_bytes(blob)
        except Exception as exc:  # keep going, report at the end
            failed.append(i)
            print(f"  failed {i}: {exc}")
        time.sleep(0.3)
        if n % 50 == 0:
            print(f"{n}/{len(keep)}")
    have = len(list(OUT.glob("*.jpg")))
    print(f"done: {have}/{len(keep)} in {OUT}" + (f", {len(failed)} failed (rerun to retry)" if failed else ""))


if __name__ == "__main__":
    main()
