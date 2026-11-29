"""Build the evaluation set from the public CCSN cloud dataset (Zhang et al., 2018, GRL; HF: aduuuuuu/CCSN, MIT).

CCSN has 11 meteorological cloud types. We map them to the classes our cloud analyzer predicts:
    rain_cloud <- Cb (cumulonimbus), Ns (nimbostratus)                    [rain-bearing clouds]
    cloudy     <- Cu, Sc, St, As, Ac  (cumulus, stratocumulus, stratus, altostratus, altocumulus)
CCSN has no clear-sky class, so dataset/clear/ is filled separately (Pi camera or web photos).

Usage (needs pyarrow + pillow):
    python prepare_ccsn.py dataset_raw/ccsn.parquet dataset --per-class 30 --seed 42
"""
import argparse
import io
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

NAMES = ["Ac", "As", "Cb", "Cc", "Ci", "Cs", "Ct", "Cu", "Ns", "Sc", "St"]
MAP = {"rain_cloud": ["Cb", "Ns"], "cloudy": ["Cu", "Sc", "St", "As", "Ac"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("out")
    ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    table = pq.read_table(args.parquet)
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    by_type: dict[str, list[int]] = {}
    for i, lbl in enumerate(labels):
        by_type.setdefault(NAMES[lbl], []).append(i)
    print("CCSN counts:", {k: len(v) for k, v in sorted(by_type.items())})

    rng = random.Random(args.seed)
    for cls, types in MAP.items():
        folder = Path(args.out) / cls
        folder.mkdir(parents=True, exist_ok=True)
        per_type = [args.per_class // len(types) + (1 if j < args.per_class % len(types) else 0)
                    for j in range(len(types))]
        picked = Counter()
        for t, n in zip(types, per_type):
            for idx in rng.sample(by_type[t], n):
                img = Image.open(io.BytesIO(images[idx]["bytes"])).convert("RGB")
                img.save(folder / f"ccsn_{t}_{idx:04d}.jpg", quality=92)
                picked[t] += 1
        print(f"{cls}: {sum(picked.values())} images {dict(picked)}")


if __name__ == "__main__":
    main()
