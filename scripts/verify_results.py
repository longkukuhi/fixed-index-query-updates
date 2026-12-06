"""Check the release tables and recompute the VisualNews example from hits."""

import csv
import json
import math
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def require(condition, context):
    if not condition:
        raise ValueError(context)


def rows(name):
    with (REPO_ROOT / name).open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def percentage(hits, queries):
    return 100.0 * hits / queries


def check_percentage(actual, expected, key):
    require(math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-9),
            f"Incorrect percentage for {key}: {actual}")


def row_key(row):
    return tuple(row[field] for field in (
        "dataset", "backbone", "seed", "update", "weight_scale_lambda", "distillation_beta"
    ))


def verify_main(specs):
    results = {}
    for row in rows("main_results.csv"):
        key = row_key(row)
        require(key not in results, f"Duplicate row: {key}")
        n, gallery = int(row["queries"]), int(row["gallery_images"])
        expected = specs[row["dataset"]]
        require((n, gallery) == (expected["queries"], expected["gallery_images"]), key)
        before, after = (int(row[f"{arm}_hits_at_5"]) for arm in ("original", "update"))
        up, down = (int(row[f"{kind}_flips_at_5"]) for kind in ("positive", "negative"))
        require(0 <= before <= n and 0 <= after <= n and 0 <= up <= n-before and 0 <= down <= before, key)
        require(after - before == up - down, key)
        check_percentage(row["original_recall_at_5_pct"], percentage(before, n), key)
        check_percentage(row["update_recall_at_5_pct"], percentage(after, n), key)
        check_percentage(row["delta_recall_at_5_pp"], percentage(after-before, n), key)
        if row["ci95_source"]:
            require(float(row["ci95_low_pp"]) <= float(row["delta_recall_at_5_pp"]) <= float(row["ci95_high_pp"]), key)
        else:
            require(not row["ci95_low_pp"] and not row["ci95_high_pp"], key)
        results[key] = row
    require(Counter(key[2] for key in results) == {"42": 104, "43": 104, "44": 104}, "Training-seed coverage")
    return results


def verify_galleries(specs, main):
    keys = set()
    for row in rows("gallery_ablation.csv"):
        main_key = row_key(row)
        strategy = row["gallery_strategy"]
        depth, size = int(row["k"]), int(row["candidate_images"])
        key = main_key + (strategy, depth, size)
        require(key not in keys and main_key in main, f"Unpaired or duplicated gallery row: {key}")
        keys.add(key)
        spec = specs[row["dataset"]]
        n = int(row["queries"])
        require(n == spec["queries"] and 0 < depth <= size <= spec["gallery_images"], key)
        before, after = (float(row[f"{arm}_hits"]) for arm in ("original", "update"))
        full0, full1 = (int(row[f"full_{arm}_hits"]) for arm in ("original", "update"))
        require(full0 <= before <= n and full1 <= after <= n, f"Positive-preserving gallery changed hit bounds: {key}")
        if depth == 5:
            old = main[main_key]
            require((full0, full1) == (int(old["original_hits_at_5"]), int(old["update_hits_at_5"])), key)
        if strategy == "full_catalog":
            require((before, after, size) == (full0, full1, spec["gallery_images"]), key)
        if row["positive_flips"]:
            require(after - before == int(row["positive_flips"]) - int(row["negative_flips"]), key)
        if strategy == "calibrated_original_pool" and row["dataset"] == "visualnews" and size == 2000 and depth <= 10:
            require((before, after) == (full0, full1), key)
        check_percentage(row["delta_recall_pp"], percentage(after-before, n), key)
        check_percentage(row["full_delta_recall_pp"], percentage(full1-full0, n), key)
    require(len(keys) == 690, "Gallery-ablation coverage")
    return len(keys)


def main():
    specs = json.loads((REPO_ROOT / "data_sources.json").read_text(encoding="utf-8"))
    results = verify_main(specs)
    galleries = verify_galleries(specs, results)
    print(f"Verified {len(results)} paired results and {galleries} gallery rows.")
    print("VisualNews, CLIP ViT-L/14, seed 42, 19,995 queries, 542,246 candidates")
    base_key = ("visualnews", "CLIP ViT-L/14", "42")
    for name, variant_key in (("Ordinary LoRA", ("ordinary_lora", "1.0", "")),
                              ("Half-size LoRA", ("scaled_lora", "0.5", ""))):
        row = results[base_key + variant_key]
        n = int(row["queries"])
        before, after = (int(row[f"{arm}_hits_at_5"]) for arm in ("original", "update"))
        print(f"{name}: {before:,} → {after:,} hits, {percentage(after-before, n):+.2f} Recall@5 points")


if __name__ == "__main__":
    main()
