"""Print every results table of the two README files, from the summary files of the runs.

    python experiments/additional/tables.py                        # from the summaries stored in experiments/additional/results/
    python experiments/additional/tables.py --results ../results   # from your own runs (folders final/ and dinov2/)

All values are in %. P-AUPR is mean ± SD over the three mask-head seeds.
"""
import argparse
import csv
from pathlib import Path

SETUPS = {"visa_to_mvtec": "VisA → MVTec AD", "mvtec_to_visa": "MVTec AD → VisA", "visa_split": "Within VisA"}
CROSS = ("visa_to_mvtec", "mvtec_to_visa")
KS = (0, 1, 2, 4)
FULL = {0: "seg+query features", 1: "seg+map+residual", 2: "seg+map+residual", 4: "seg+map+residual"}
MAP_ALONE = "anomaly map alone"


def read(path):
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {r[next(iter(r))]: r for r in rows}   # keyed by the first column (version or category)


class Results:
    def __init__(self, root):
        self.root = Path(root)

    def run(self, setup, k, averaged=False):
        """(run folder name, prefix of its mask summary, name of its text summary) for a setup and K."""
        if k == 1:
            return setup, "", "text_summary.csv"
        if k == 0:
            return f"{setup}_0ref", "shots0_", "text_summary.csv"
        if averaged:   # the K = 1 VLM asked once per reference
            return setup, f"shots{k}_", f"shots{k}_text_summary.csv"
        return f"{setup}_vlm{k}", f"shots{k}_", "text_summary.csv"

    def mask(self, setup, k, version=None, averaged=False, kind="final"):
        name, prefix, _ = self.run(setup, k, averaged)
        return read(self.root / kind / name / f"{prefix}summary.csv").get(version or FULL[k])

    def text(self, setup, k, averaged=False):
        name, _, file = self.run(setup, k, averaged)
        return read(self.root / "final" / name / file).get("mean")


def value(row, key, digits=1):
    return "–" if row is None or row[key] in ("", "nan") else f"{float(row[key]):.{digits}f}"


def spread(row, key="p_aupr"):
    return "–" if row is None else f"{float(row[key]):.1f} ± {float(row[key + '_sd']):.1f}"


def table(title, header, rows):
    print(f"\n**{title}**\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=Path(__file__).resolve().parent / "results",
                        help="folder that holds final/<run>/ and dinov2/<run>/")
    r = Results(parser.parse_args().results)

    print("## Main pipeline (README.md)")
    table("FlawTrace, I-AUROC / P-AUPR", ["Transfer", *(f"K = {k}" for k in KS)],
          [[SETUPS[s], *(f"{value(r.mask(s, k), 'i_auroc')} / {value(r.mask(s, k), 'p_aupr')}" for k in KS)] for s in CROSS])
    table("Further measures", ["Transfer", "K", "BAcc", "Precision", "Recall", "P-AUPR ± SD", "P-AUROC", "Dice", "ROUGE-L"],
          [[SETUPS[s], str(k), value(r.text(s, k), "label_balanced_accuracy"), value(r.text(s, k), "label_precision"),
            value(r.text(s, k), "label_recall"), spread(r.mask(s, k)), value(r.mask(s, k), "p_auroc"),
            value(r.mask(s, k), "dice_end_to_end"), value(r.text(s, k), "type_rouge_l")] for s in CROSS for k in KS])

    print("\n## Additional experiments (experiments/additional/README.md)")
    table("1. Within VisA", ["K", "I-AUROC", "BAcc", "Precision", "Recall", "P-AUPR ± SD", "P-AUROC", "Dice", "ROUGE-L"],
          [[str(k), value(r.mask("visa_split", k), "i_auroc"), value(r.text("visa_split", k), "label_balanced_accuracy"),
            value(r.text("visa_split", k), "label_precision"), value(r.text("visa_split", k), "label_recall"),
            spread(r.mask("visa_split", k)), value(r.mask("visa_split", k), "p_auroc"),
            value(r.mask("visa_split", k), "dice_end_to_end"), value(r.text("visa_split", k), "type_rouge_l")] for k in KS])

    inputs = [(1, "seg", "`<SEG>`"), (1, "seg+residual", "`<SEG>` + residual"), (1, "seg+map", "`<SEG>` + map"),
              (1, "map+residual", "map + residual"), (1, "seg+map+residual", "`<SEG>` + map + residual (pipeline)"),
              (1, MAP_ALONE, "anomaly map alone, no training"),
              (0, "seg", "`<SEG>`"), (0, "seg+query features", "`<SEG>` + query features (pipeline)")]
    table("2. Inputs of the mask decoder, P-AUPR ± SD", ["K", "Decoder inputs", *SETUPS.values()],
          [[str(k), label, *(spread(r.mask(s, k, version)) for s in SETUPS)] for k, version, label in inputs])

    table("3. Mask loss, P-AUPR ± SD", ["Setup", "K", "Weighted BCE + Dice (pipeline)", "Focal + Dice"],
          [[SETUPS[s], str(k), spread(r.mask(s, k)), spread(r.mask(s, k, FULL[k] + "+focal"))] for s in SETUPS for k in KS])

    rows = []
    for s in SETUPS:
        for k in (2, 4):
            for averaged, label in ((False, "one VLM per K (pipeline)"), (True, "K = 1 VLM, scores averaged")):
                m, t = r.mask(s, k, averaged=averaged), r.text(s, k, averaged)
                rows.append([SETUPS[s], str(k), label, value(m, "i_auroc"), value(t, "label_balanced_accuracy"),
                             spread(m), value(m, "dice_end_to_end"), value(t, "type_rouge_l")])
    table("4. How the VLM uses K = 2 and 4 references", ["Setup", "K", "VLM", "I-AUROC", "BAcc", "P-AUPR ± SD", "Dice", "ROUGE-L"], rows)

    rows = []
    for s in SETUPS:
        for k in KS:
            clip_map, dino_map = (r.mask(s, k, MAP_ALONE, kind=kind) for kind in ("final", "dinov2"))
            rows.append([SETUPS[s], str(k), value(clip_map, "p_aupr"), value(dino_map, "p_aupr"),
                         spread(r.mask(s, k)), spread(r.mask(s, k, kind="dinov2"))])
    table("5. Patch encoder, P-AUPR (trained mask ± SD)", ["Setup", "K", "Map alone, CLIP", "Map alone, DINOv2",
                                                          "Trained mask, CLIP", "Trained mask, DINOv2"], rows)


if __name__ == "__main__":
    main()
