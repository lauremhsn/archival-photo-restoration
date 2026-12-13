"""grabs split images missing from disk (ingest.py --download stopped at --limit 300)."""

import argparse
import csv
import os
import time
from urllib import request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="matson.csv")
    ap.add_argument("--split", default="splits/colour_split.csv")
    ap.add_argument("--img-dir", default="data/matson/images")
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    meta = {r["id"]: r for r in csv.DictReader(open(args.csv, encoding="utf-8"))}
    split = list(csv.DictReader(open(args.split, encoding="utf-8")))

    missing = []
    for r in split:
        iid = r["id"]
        if not os.path.exists(os.path.join(args.img_dir, f"{iid}.jpg")):
            missing.append((iid, r["split"], (meta.get(iid) or {}).get("image_url", "").strip()))

    print(f"{len(split)} in split, {len(missing)} missing on disk")
    if not missing:
        return
    for iid, sp, url in missing:
        print(f"  {iid} [{sp}] {url or 'NO URL'}")

    if args.dry_run:
        return

    os.makedirs(args.img_dir, exist_ok=True)
    got, failed = [], []
    print()
    for iid, sp, url in missing:
        if not url:
            failed.append((iid, "no url"))
            continue
        for t in range(args.tries):
            try:
                req = request.Request(url, headers={"User-Agent": UA})
                with request.urlopen(req, timeout=60) as resp:
                    blob = resp.read()
                if len(blob) < 1000:
                    raise ValueError(f"{len(blob)} bytes, not an image")
                with open(os.path.join(args.img_dir, f"{iid}.jpg"), "wb") as fh:
                    fh.write(blob)
                print(f"  got {iid} ({len(blob)/1024:.0f} kb)")
                got.append(iid)
                break
            except Exception as e:
                if t == args.tries - 1:
                    print(f"  failed {iid}: {e}")
                    failed.append((iid, str(e)))
                else:
                    time.sleep(3 * (t + 1))
        time.sleep(1)

    print(f"\ngot {len(got)}, still missing {len(failed)}")
    for iid, why in failed:
        print(f"  {iid}: {why}")
    if failed:
        print("drop these from the split, re-stratify, rescore everything on the shorter list")


if __name__ == "__main__":
    main()
