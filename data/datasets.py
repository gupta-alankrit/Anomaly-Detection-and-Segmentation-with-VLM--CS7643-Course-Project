"""VisA and MVTec records, defect types and the fixed lists of (query, reference) pairs.

Row numbers always refer to `manifest.csv` in the dataset's CLIP feature cache, so a row
number identifies the image, its cached CLIP features, its SAM features and its mask.
"""
import csv

import numpy as np

from config import CLIP_CACHE, DATA_ROOTS

PAIR_KEYS = ("category", "query", "reference", "trial", "label")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_records(dataset):
    """One dict per image: object, split (train/test), label (normal/anomaly), image, mask."""
    return read_csv(CLIP_CACHE[dataset] / "manifest.csv")


def defect_types(dataset, records):
    """image path -> defect type text. VisA: its annotation files. MVTec: the defect folder name."""
    if dataset == "mvtec":
        return {r["image"]: r["type"].replace("_", " ") for r in records if r["label"] == "anomaly"}
    types = {}
    for category in sorted({r["object"] for r in records}):
        for r in read_csv(DATA_ROOTS["visa"] / category / "image_anno.csv"):
            if r["label"] != "normal":
                types[r["image"]] = ", ".join(t.strip() for t in r["label"].split(","))
    return types


def category_pools(records):
    """Per category, the row numbers of: defective queries, healthy queries and healthy references.

    References are the dataset's training images (all healthy). Queries are its test images.
    """
    pools = {}
    for category in sorted({r["object"] for r in records}):
        rows = [(i, r) for i, r in enumerate(records) if r["object"] == category]
        pools[category] = dict(
            defect=np.array([i for i, r in rows if r["label"] == "anomaly"]),
            healthy_test=np.array([i for i, r in rows if r["label"] == "normal" and r["split"] == "test"]),
            reference=np.array([i for i, r in rows if r["label"] == "normal" and r["split"] == "train"]),
        )
    return pools


def build_pairs(train_pools, test_pools, test_records, seed, test_references, refs_per_defect, healthy_per_category):
    """Two fixed pair lists.

    test: every test image of the test dataset with `test_references` fixed random references
          (trial = which reference).
    mask: pairs of the training dataset used to train the mask head: every defective image with
          `refs_per_defect` random references, plus `healthy_per_category` healthy images.
    """
    rng = np.random.default_rng(seed)
    test, mask = [], []
    for category, p in test_pools.items():
        references = rng.choice(p["reference"], test_references, replace=False)
        queries = np.concatenate([p["healthy_test"], p["defect"]])
        for trial, reference in enumerate(references):
            test += [(category, int(q), int(reference), trial, int(test_records[q]["label"] == "anomaly"))
                     for q in queries]
    for category, p in train_pools.items():
        for q in p["defect"]:
            for reference in rng.choice(p["reference"], refs_per_defect, replace=False):
                mask.append((category, int(q), int(reference), -1, 1))
        healthy_pool = np.concatenate([p["healthy_test"], p["reference"]])
        healthy = rng.choice(healthy_pool, min(healthy_per_category, len(healthy_pool)), replace=False)
        for q in healthy:
            reference = rng.choice(p["reference"][p["reference"] != q])
            mask.append((category, int(q), int(reference), -1, 0))
    return as_table(test), as_table(mask)


def add_test_references(test, pools, total, seed):
    """The test table with `total` references per category. New references are appended as new trials,
    so the existing pairs keep their numbers."""
    rng = np.random.default_rng(seed + 1)
    columns = {k: list(v) for k, v in test.items()}
    for category in sorted(set(test["category"])):
        rows = np.flatnonzero(test["category"] == category)
        used = list(dict.fromkeys(test["reference"][rows]))
        first = rows[test["trial"][rows] == 0]
        order = rng.permutation(pools[category]["reference"])
        new = [r for r in order if r not in used][:max(0, total - len(used))]
        for trial, reference in enumerate(new, start=len(used)):
            for n in first:
                for key, value in zip(PAIR_KEYS, (category, test["query"][n], reference, trial, test["label"][n])):
                    columns[key].append(value)
    return {k: np.array(v) for k, v in columns.items()}


def shot_partners(category, query, trial, shots):
    """For testing with several references. [pairs, shots] pair numbers: the pair itself, then the same
    query with the next references of its category (wrapping around)."""
    n_references = int(trial.max()) + 1
    assert shots <= n_references, f"Only {n_references} test references; add more with run_vlm.py --test-references."
    where = {key: n for n, key in enumerate(zip(category, query, trial))}
    return np.array([[where[c, q, (t + j) % n_references] for j in range(shots)]
                     for c, q, t in zip(category, query, trial)])


def more_references(table, pools, shots, seed):
    """For training with several references. [pairs, shots] rows: each pair's own reference, then random
    other healthy images of its category."""
    rng = np.random.default_rng(seed)
    rows = []
    for category, query, first in zip(table["category"], table["query"], table["reference"]):
        pool = pools[category]["reference"]
        pool = pool[(pool != query) & (pool != first)]
        rows.append([first, *rng.choice(pool, shots - 1, replace=False)])
    return np.array(rows)


def as_table(pairs):
    columns = list(zip(*pairs))
    return dict(category=np.array(columns[0]), query=np.array(columns[1]), reference=np.array(columns[2]),
                trial=np.array(columns[3]), label=np.array(columns[4], bool))


def save_pairs(path, test, mask, train, test_name):
    np.savez(path, **{f"test_{k}": v for k, v in test.items()}, **{f"mask_{k}": v for k, v in mask.items()},
             train=train, test=test_name)


def load_pairs(path):
    """Returns (test table, mask-training table)."""
    with np.load(path) as z:
        return tuple({k: z[f"{part}_{k}"] for k in PAIR_KEYS} for part in ("test", "mask"))
