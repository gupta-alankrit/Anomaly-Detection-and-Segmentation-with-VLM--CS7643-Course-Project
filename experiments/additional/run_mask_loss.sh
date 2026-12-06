#!/usr/bin/env bash
# Mask loss: 20 x focal + Dice (the loss of our milestone model) in place of 2 x weighted BCE + 0.5 x Dice.
# Only mask heads are trained (three seeds each), on the finished runs of every K.
#
#   bash experiments/additional/run_mask_loss.sh                     # the three setups
#   bash experiments/additional/run_mask_loss.sh mvtec_to_visa       # only this one
#
# The focal heads are new rows ("+focal") in the run's summary files.
set -eo pipefail
cd "$(dirname "$0")/../.."
if [ $# -eq 0 ]; then set -- visa_to_mvtec mvtec_to_visa visa_split; fi

focal() {   # run name, K
    python train_mask.py --name $1 --shots $2 --focal
    python evaluate.py   --name $1 --shots $2
}
for NAME in "$@"; do
    focal $NAME 1
    focal ${NAME}_0ref 0
    focal ${NAME}_vlm2 2
    focal ${NAME}_vlm4 4
done
