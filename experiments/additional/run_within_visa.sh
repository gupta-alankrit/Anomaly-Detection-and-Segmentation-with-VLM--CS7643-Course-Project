#!/usr/bin/env bash
# Within VisA: train on 8 categories, test on cashew and pcb1 (capsules and pcb3 were the validation
# categories during development), with K = 1, 0, 2 and 4 reference images.
#
#   bash experiments/additional/run_within_visa.sh          # all K
#   bash experiments/additional/run_within_visa.sh 1 0      # only these K (K = 1 first: K = 2 and 4 use its test references)
#
# Every stage continues where it stopped if the script is started again.
set -eo pipefail
cd "$(dirname "$0")/../.."
SPLIT="--train visa --test visa --steps 600
       --train-categories candle chewinggum fryum macaroni1 macaroni2 pcb2 pcb4 pipe_fryum
       --test-categories cashew pcb1"
if [ $# -eq 0 ]; then set -- 1 0 2 4; fi

for K in "$@"; do
    case $K in
        1)  NAME=visa_split
            python train_vlm.py --name $NAME $SPLIT --test-references 5 ;;
        0)  NAME=visa_split_0ref
            python train_vlm.py --name $NAME $SPLIT --no-reference ;;
        2|4) NAME=visa_split_vlm$K
            python train_vlm.py --name $NAME $SPLIT --test-references 5 --shots $K --pairs-from visa_split ;;
        *)  echo "K must be 0, 1, 2 or 4"; exit 1 ;;
    esac
    python run_vlm.py       --name $NAME               # Yes/No results, text check, <SEG> states
    python train_mask.py    --name $NAME --shots $K    # mask head, three seeds
    python evaluate.py      --name $NAME --shots $K
    python evaluate_text.py --name $NAME
done
