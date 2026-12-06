"""The mask branch with DINOv2 features in place of CLIP's. The VLM's outputs of the run are reused.

    python experiments/additional/dinov2/run_dino.py --name visa_to_mvtec               # train the mask head (3 seeds), then evaluate
    python experiments/additional/dinov2/run_dino.py --name visa_to_mvtec_vlm4 --shots 4
    python experiments/additional/dinov2/run_dino.py --name visa_to_mvtec_0ref --shots 0

Needs the DINOv2 cache of both datasets of the run (cache_dino_features.py).
Nothing of the run is changed: heads and results go to results/dinov2/<name>/.
Training continues where it stopped if the same command is started again.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # the pipeline's code
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config                             # noqa: E402
import data.mask_inputs as mask_inputs    # noqa: E402
import evaluate                           # noqa: E402
import train_mask                         # noqa: E402
from dino_features import DinoComparison  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--shots", type=int, default=1)
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--steps", type=int, default=None)
parser.add_argument("--out", default=None, help="folder under results/dinov2/ (default: the run's name)")
parser.add_argument("--evaluate-only", action="store_true")
args = parser.parse_args()

out = config.PROJECT / "results/dinov2" / (args.out or args.name)
out.mkdir(parents=True, exist_ok=True)

# The three places where the pipeline touches CLIP features or the run folder.
mask_inputs.PatchComparison = DinoComparison
head_file = train_mask.head_file
train_mask.head_file = lambda run, version, seed, shots=1: head_file(out, version, seed, shots)
write_csv = evaluate.write_csv
evaluate.write_csv = lambda path, rows: write_csv(out / Path(path).name, rows)

common = ["--name", args.name, "--shots", str(args.shots)]
if not args.evaluate_only:
    sys.argv = ["train_mask.py", *common, "--seeds", *map(str, args.seeds)] + (["--steps", str(args.steps)] if args.steps else [])
    train_mask.main()
sys.argv = ["evaluate.py", *common, "--heads", str(out)]
evaluate.main()
print("DINOv2 results written to", out, "(not to the run folder printed above)")
