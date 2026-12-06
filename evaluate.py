"""Stage 4: test the complete pipeline on the test dataset.

    python evaluate.py --name visa_to_mvtec
    python evaluate.py --name visa_to_mvtec --shots 2   # two reference images per query (heads from train_mask.py --shots 2)
    python evaluate.py --name visa_to_mvtec_0ref --shots 0   # no reference image

Scores the anomaly map alone (no training) and every trained mask head found in the run folder.
Ablations that need no training:
    --layers 24        build the anomaly map from other CLIP layers (map-only; heads are skipped)
    --heads <folder>   score heads saved in another folder

Writes results.csv (per category, reference and seed), summary.csv and by_category.csv.
Reported (all defined in metrics.py): P-AUPR and P-AUROC, P-AUPR end to end (masks emptied where the VLM
answers No), Dice, mask area on healthy images, I-AUROC from the VLM, from the mask's peak and from both,
and the balanced accuracy of the Yes/No label.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import torch
from transformers import SamModel

import config
from data.datasets import write_csv
from data.mask_inputs import MaskInputs
from metrics import MEASURES, evaluate_group
from train_mask import build_head

MAP_ALONE = "anomaly map alone"
TITLES = dict(p_aupr="P-AUPR", p_aupr_end_to_end="end to end", p_auroc="P-AUROC", dice="Dice",
              dice_end_to_end="end to end", healthy_mask_area="Healthy area", i_auroc="I-AUROC",
              i_auroc_mask="from mask", i_auroc_both="both", label_balanced_accuracy="Label BAcc")


def score_version(data, groups, version, seed, scorer, cut):
    rows = []
    for (category, trial), index in groups.items():
        measures = evaluate_group(scorer(index), cut, data.truth(index), data.pair["label"][index], data.yes_score[index])
        rows.append(dict(arm=version, seed=seed, category=category, trial=trial, **measures))
    return rows


def spread(results, version, category=None):
    """[runs, measures] in %: one row per seed (per reference for the anomaly map alone)."""
    rows = [r for r in results if r["arm"] == version and category in (None, r["category"])]
    key = "trial" if version == MAP_ALONE else "seed"
    return 100 * np.array([[np.nanmean([r[m] for r in rows if r[key] == k]) for m in MEASURES]
                           for k in sorted({r[key] for r in rows})])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--heads", type=Path, default=None, help="folder with mask_head_*.pt (default: the run)")
    parser.add_argument("--layers", type=int, nargs="+", default=config.MASK["clip_layers"])
    parser.add_argument("--shots", type=int, default=1, help="reference images per query")
    parser.add_argument("--out", default=None, help="prefix of the output files (default: none)")
    args = parser.parse_args()

    cfg = config.MASK
    run = config.RUNS / args.name
    map_only = args.layers != cfg["clip_layers"]
    sam = SamModel.from_pretrained(cfg["sam_id"]).to("cuda").eval().requires_grad_(False)
    data = MaskInputs(run, sam, args.layers, args.shots)
    groups = data.test_groups()

    results = []
    if args.shots:   # without a reference image there is no anomaly map
        results = score_version(data, groups, MAP_ALONE, -1, lambda index: data.raw_map[index].float().cuda(), None)
    shots_of = lambda file: int((re.search(r"_shots(\d+)$", file.stem) or [0, 1])[1])   # heads are trained per number of shots
    files = [] if map_only else [f for f in sorted((args.heads or run).glob("mask_head_*.pt")) if shots_of(f) == args.shots]
    for file in files:
        state = torch.load(file, map_location="cuda", weights_only=False)
        head = build_head(sam, state["arm"], cfg).to("cuda")
        head.load_state_dict(state["head"])
        results += score_version(data, groups, state["arm"], state["seed"], lambda index: data.predict(head, index), 0.0)
        print(f"scored {file.name} (step {state['step']})", flush=True)

    prefix = f"{args.out}_" if args.out else ("layers_" + "_".join(map(str, args.layers)) + "_" if map_only else "")
    prefix = prefix if args.shots == 1 else f"shots{args.shots}_{prefix}"
    write_csv(run / f"{prefix}results.csv", results)
    versions = list(dict.fromkeys(r["arm"] for r in results))
    print(f"\n{data.test}, trained on {data.train}, {args.shots} reference(s) per query (%). Mean ± SD over seeds (over references for the map alone).")
    print(f"{'Version':22}" + "".join(f"{TITLES[m]:>15}" for m in MEASURES))
    summary, by_category = [], []
    for version in versions:
        a = spread(results, version)
        m, s = a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(len(MEASURES))
        summary.append(dict(version=version, runs=len(a), **dict(zip(MEASURES, m)), **{k + "_sd": v for k, v in zip(MEASURES, s)}))
        digits = lambda k: 2 if k == "healthy_mask_area" else 1
        print(f"{version:22}" + "".join(f"{'–':>15}" if np.isnan(v) else f"{v:8.{digits(k)}f} ± {e:4.{digits(k)}f}"
                                        for k, v, e in zip(MEASURES, m, s)))
        for category in sorted({r["category"] for r in results}):
            by_category.append(dict(category=category, arm=version, **dict(zip(MEASURES, spread(results, version, category).mean(0)))))
    write_csv(run / f"{prefix}summary.csv", summary)
    write_csv(run / f"{prefix}by_category.csv", by_category)
    print("Written to", run)


if __name__ == "__main__":
    main()
