#!/usr/bin/env bash
# The complete FlawTrace pipeline for one transfer direction, with K = 1, 0, 2 and 4 reference images.
#
#   bash run_pipeline.sh visa_to_mvtec        # train on VisA, test on MVTec AD
#   bash run_pipeline.sh mvtec_to_visa        # train on MVTec AD, test on VisA
#   bash run_pipeline.sh visa_to_mvtec 1 4    # only these K
#
# One model is trained per K. K = 1 comes first: it fixes the four test references of every category,
# and K = 2 and 4 use the same ones. Every stage continues where it stopped if the script is started again.
set -eo pipefail
cd "$(dirname "$0")"

SETUP=$1
case $SETUP in
    visa_to_mvtec) TRAIN=visa ;;
    mvtec_to_visa) TRAIN=mvtec ;;
    *) echo "Usage: bash run_pipeline.sh visa_to_mvtec|mvtec_to_visa [K ...]"; exit 1 ;;
esac
shift
if [ $# -eq 0 ]; then set -- 1 0 2 4; fi

for K in "$@"; do
    case $K in
        1)  NAME=$SETUP
            python train_vlm.py --name $NAME --train $TRAIN
            python run_vlm.py   --name $NAME --test-references 4 ;;       # Yes/No results, text check, <SEG> states
        0)  NAME=${SETUP}_0ref
            python train_vlm.py --name $NAME --train $TRAIN --no-reference
            python run_vlm.py   --name $NAME ;;
        2|4) NAME=${SETUP}_vlm$K
            python train_vlm.py --name $NAME --train $TRAIN --shots $K --pairs-from $SETUP
            python run_vlm.py   --name $NAME ;;
        *)  echo "K must be 0, 1, 2 or 4"; exit 1 ;;
    esac
    python train_mask.py    --name $NAME --shots $K    # mask head, three seeds
    python evaluate.py      --name $NAME --shots $K    # I-AUROC, P-AUPR, P-AUROC, Dice, balanced accuracy
    python evaluate_text.py --name $NAME               # precision, recall, F1 and ROUGE-L of the defect type
done
