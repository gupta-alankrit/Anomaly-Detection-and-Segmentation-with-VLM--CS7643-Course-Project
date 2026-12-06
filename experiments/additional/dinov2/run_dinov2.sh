#!/usr/bin/env bash
# DINOv2 ViT-L/14 in place of CLIP ViT-L/14 for the patch comparison (anomaly map and residual features).
# Only mask heads are trained (three seeds each); the VLM outputs of the finished runs are reused.
#
#   bash experiments/additional/dinov2/run_dinov2.sh                     # the three setups
#   bash experiments/additional/dinov2/run_dinov2.sh visa_to_mvtec       # only this one
#
# Nothing of the runs is changed: heads and results go to results/dinov2/<run>/.
set -eo pipefail
cd "$(dirname "$0")/../../.."
if [ $# -eq 0 ]; then set -- visa_to_mvtec mvtec_to_visa visa_split; fi

python experiments/additional/dinov2/cache_dino_features.py --dataset visa     # about 114 GB
python experiments/additional/dinov2/cache_dino_features.py --dataset mvtec    # about 56 GB
for NAME in "$@"; do
    python experiments/additional/dinov2/run_dino.py --name $NAME
    python experiments/additional/dinov2/run_dino.py --name ${NAME}_0ref --shots 0
    python experiments/additional/dinov2/run_dino.py --name ${NAME}_vlm2 --shots 2
    python experiments/additional/dinov2/run_dino.py --name ${NAME}_vlm4 --shots 4
done
