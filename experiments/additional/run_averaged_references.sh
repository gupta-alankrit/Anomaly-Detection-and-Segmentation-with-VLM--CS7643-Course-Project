#!/usr/bin/env bash
# K = 2 and 4 without training a new VLM: the one-reference VLM is asked once per reference and its
# Yes/No scores are averaged; <SEG> and the text come from the first reference. The patch comparison
# uses all K references, so the mask head is trained again for each K (three seeds).
# Needs the finished K = 1 run of each setup.
#
#   bash experiments/additional/run_averaged_references.sh                   # the three setups
#   bash experiments/additional/run_averaged_references.sh visa_to_mvtec     # only this one
#
# Results are written into the K = 1 run folder with the prefix shots<K>_.
set -eo pipefail
cd "$(dirname "$0")/../.."
if [ $# -eq 0 ]; then set -- visa_to_mvtec mvtec_to_visa visa_split; fi

for NAME in "$@"; do
    for K in 2 4; do
        python train_mask.py    --name $NAME --shots $K
        python evaluate.py      --name $NAME --shots $K
        python evaluate_text.py --name $NAME --shots $K
    done
done
