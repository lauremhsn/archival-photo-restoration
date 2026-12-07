"""
counts the colour holdings instead of sampling for them.

the rule-of-three bound doesnt hold, the collection is sorted by format so colour sits in blocks.
loc.gov 403s the api even with a browser UA, so use --from-pages (page*.json we already have)
or save the facets json from the browser and pass --from-json.

  python census.py --from-pages .
  python census.py --from-json data/facets.json
"""

import argparse
import collections
import glob
import json
import re
import time
import urllib.parse
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36")
COLL = "https://www.loc.gov/collections/g-eric-and-edith-matson-photograph-collection/"
PPOC_FORMATS = "https://www.loc.gov/pictures/collection/matpc/index/formats/"

COLOUR_SERIES = ["LC-M303", "LC-M302", "LC-M343", "LC-M342"]
BW_SERIES = ["LC-M353", "LC-M352", "LC-M354", "LC-M351", "LC-M345"]
COLOUR_WORDS = ("color", "colour", "autochrome", "finlay", "transparenc", "slide")

HEADERS = {
    "User-Agent": UA,
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": COLL,
}


def get(url, params=None, tries=3):
    if params:
        url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            if attempt == tries - 1:
                print(f"  gave up on {url}: {e}")
                return None
            time.sleep(2 * (attempt + 1))


def parse_facets(d):
    out = {}
    for f in d.get("facets", []):
        name = f.get("type") or f.get("title") or "?"
        out[name] = {v.get("title"): v.get("count") for v in f.get("filters", [])}
    return out


def facets():
    print("trying the api (usually 403s)")
    d = get(COLL, {"fo": "json", "at": "facets"})
    return parse_facets(d) if d else None


def facets_from_file(path):
    with open(path, encoding="utf-8") as f:
        return parse_facets(json.load(f))


def medium_census(repo_dir):
    """counts media out of page*.json. no network."""
    recs = {}
    files = sorted(glob.glob(f"{repo_dir}/page*.json"))
    if not files:
        print(f"no page*.json in {repo_dir}")
        return None
    for p in files:
        with open(p, encoding="utf-8") as f:
            for r in json.load(f).get("results", []):
                if r.get("id"):
                    recs[r["id"]] = r
    print(f"{len(files)} page files, {len(recs)} unique records")

    med = collections.Counter()
    series = collections.Counter()
    for r in recs.values():
        it = r.get("item") or {}
        mv = it.get("medium") or it.get("medium_brief") or []
        if isinstance(mv, str):
            mv = [mv]
        med[(mv[0] if mv else "(no medium)")[:80]] += 1
        m = re.match(r"(LC-[A-Za-z0-9]+)", str(r.get("shelf_id") or ""))
        if m:
            series[m.group(1)] += 1

    print("\n== medium ==")
    for k, n in med.most_common(25):
        tag = "COLOUR" if any(w in k.lower() for w in ("color", "colour")) else ""
        hand = "  <- HAND-COLOURED, not ground truth" if "hand-color" in k.lower() else ""
        print(f"  {n:5d}  {k}{'  ' + tag if tag else ''}{hand}")

    print("\n== call number series ==")
    for k, n in series.most_common(20):
        kind = "colour" if k in COLOUR_SERIES else ("b&w" if k in BW_SERIES else "")
        print(f"  {n:5d}  {k} {kind}")

    auto = sum(n for k, n in med.items() if "autochrome" in k.lower())
    slides = sum(n for k, n in med.items() if "2 x 2" in k and "color" in k.lower())
    large = sum(n for k, n in med.items()
                if "transparency" in k.lower() and ("color" in k.lower() or "colour" in k.lower()))
    hand = sum(n for k, n in med.items() if "hand-color" in k.lower())
    print(f"\nautochromes: {auto}")
    print(f"2x2 colour slides: {slides}")
    print(f"large format colour transparencies: {large}")
    print(f"hand-coloured, keep out of ground truth: {hand}")
    return {"medium": dict(med), "series": dict(series)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--from-json", help="facets json saved from the browser")
    ap.add_argument("--from-pages", help="repo dir with page*.json, no network")
    args = ap.parse_args()

    report = {}

    if args.from_pages:
        report["medium_census"] = medium_census(args.from_pages)
    else:
        fc = facets_from_file(args.from_json) if args.from_json else facets()
        if fc:
            report["facets"] = fc
            print("\nfacets mentioning colour or a transparency format:")
            hits = 0
            for group, vals in fc.items():
                for title, count in (vals or {}).items():
                    if title and any(w in title.lower() for w in COLOUR_WORDS):
                        print(f"  [{group}] {title}: {count}")
                        hits += 1
            if not hits:
                print("  nothing matched, dump the dict and look by hand")
            print("\ngroups:", ", ".join(fc.keys()))
        else:
            print("api said no. use --from-pages . instead")
            print(f"or save {COLL}?fo=json&at=facets and pass --from-json")
            print(f"format browse page says Autochromes--Color is 34: {PPOC_FORMATS}")

    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nsaved {args.save}")


if __name__ == "__main__":
    main()
