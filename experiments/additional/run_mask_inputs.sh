#!/usr/bin/env bash
# Mask-input ablation: which prompts of the mask decoder matter. Only mask heads are trained (three seeds
# each); the VLM outputs of the finished runs are reused. Needs the K = 1 and K = 0 runs of each setup.
#
#   bash experiments/additional/run_mask_inputs.sh                       # the three setups
#   bash experiments/additional/run_mask_inputs.sh visa_to_mvtec         # only this one
#
# Each version is a new row in the run's summary.csv; the full version comes from the main pipeline.
set -eo pipefail
cd "$(dirname "$0")/../.."
if [ $# -eq 0 ]; then set -- visa_to_mvtec mvtec_to_visa visa_split; fi

for NAME in "$@"; do
    # K = 1
    python train_mask.py --name $NAME --no-residual              # <SEG> + anomaly map
    python train_mask.py --name $NAME --no-seg                   # anomaly map + residual
    python train_mask.py --name $NAME --no-map                   # <SEG> + residual
    python train_mask.py --name $NAME --no-map --no-residual     # <SEG> only
    python evaluate.py   --name $NAME
    # K = 0 (no anomaly map exists): <SEG> only, against <SEG> + query features of the main pipeline
    python train_mask.py --name ${NAME}_0ref --shots 0 --no-residual
    python evaluate.py   --name ${NAME}_0ref --shots 0
done
