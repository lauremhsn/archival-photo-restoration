"""copy baseline preds (outputs/baseline_<tag>/<id>_pred.jpg) into protocol shape (outputs/<tag>/<id>.png)."""
from pathlib import Path

from PIL import Image

from condcolor.protocol import split_ids

TAGS = ["eccv16", "eccv16_pre", "siggraph17", "siggraph17_pre"]


def main():
    ids = split_ids("test")
    for tag in TAGS:
        src, dst = Path(f"outputs/baseline_{tag}"), Path(f"outputs/{tag}")
        dst.mkdir(parents=True, exist_ok=True)
        missing = []
        for i in ids:
            f = src / f"{i}_pred.jpg"
            if not f.exists():
                missing.append(i)
                continue
            Image.open(f).convert("RGB").save(dst / f"{i}.png")
        print(f"{tag}: {len(ids) - len(missing)}/{len(ids)}" + (f", missing {missing}" if missing else ""))


if __name__ == "__main__":
    main()
