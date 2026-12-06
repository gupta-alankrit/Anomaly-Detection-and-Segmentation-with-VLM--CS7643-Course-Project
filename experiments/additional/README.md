# Additional experiments

Experiments with the FlawTrace pipeline that are not in our report: a third setup (within VisA) and
four comparisons that change one part of the pipeline at a time. All of them reuse the code of the
main pipeline; the scripts here only call it with other switches.

| # | Question | Script |
|---|---|---|
| 1 | How does the pipeline do when train and test categories come from the same dataset? | `run_within_visa.sh` |
| 2 | Which prompts of the mask decoder matter? | `run_mask_inputs.sh` |
| 3 | Weighted BCE or focal loss for the mask? | `run_mask_loss.sh` |
| 4 | For K = 2 and 4, train a VLM per K or reuse the K = 1 VLM? | `run_averaged_references.sh` |
| 5 | CLIP or DINOv2 features for the patch comparison? | `dinov2/run_dinov2.sh` |

Every table below is printed by `python experiments/additional/tables.py` from the summary files in
`experiments/additional/results/` (copies of the `*summary.csv` files of our runs). Run all scripts from the
repository folder, after the main pipeline (`run_pipeline.sh`) for the setups you want.

## Conditions

### Setups

| Setup | Trained on | Tested on | Test queries (healthy / defective) | Test references per category | VLM steps |
|---|---|---|---|---|---|
| VisA → MVTec AD | 12 VisA categories | 15 MVTec AD categories | 1,725 (467 / 1,258) | 4 | 1,200 |
| MVTec AD → VisA | 15 MVTec AD categories | 12 VisA categories | 2,162 (962 / 1,200) | 4 | 1,200 |
| Within VisA | candle, chewinggum, fryum, macaroni1, macaroni2, pcb2, pcb4, pipe_fryum | cashew, pcb1 | 350 (150 / 200) | 5 | 600 |

- **Queries and references.** Test queries are all test images of the target categories. References are
  healthy images of the dataset's training split, drawn once at random per category and then fixed.
  K = 1 uses each reference in turn, K = 2 each reference with the next one, and K = 4 all four
  (within VisA: five windows of four). K = 0 uses no reference.
- **Within VisA.** capsules and pcb3 were the validation categories during development and are in
  neither list.
- **Mask-decoder training pairs.** Every defective image of the training categories, twice with
  different random healthy references (once at K = 0), plus up to 100 healthy images per category.
- **Aggregation.** Each measure is computed per category and reference set and then averaged. For
  trained masks, ± is the SD over three mask-decoder seeds. For the anomaly map alone, which has no
  training, ± is the SD over the reference sets. All values are in %.
- **Measures.** P-AUPR and P-AUROC use the decoder's pixel scores. Dice is of the final mask, which is
  emptied when the VLM answers No. BAcc, precision and recall are of the Yes/No decision. ROUGE-L
  compares the written and the annotated defect type on defective images.

### Model

The same as the main pipeline unless a table says otherwise (all values are in `config.py`):

| Part | Model | State |
|---|---|---|
| Patch comparison | CLIP ViT-L/14 (OpenAI 336-px weights run at 518 px, 37 × 37 patches, blocks 6, 12, 18, 24) | Frozen, features cached |
| Text and decision | Qwen3-VL-2B-Instruct, LoRA rank 16 (α 32, dropout 0.05) on the language model's attention | LoRA trained: AdamW, learning rate 1e-4, 8 queries per step |
| Mask | SAM ViT-B: image encoder and mask decoder | Encoder frozen and cached; decoder and prompt layers trained: AdamW, 500 steps, 16 queries per step, 3 seeds |

Experiments 2, 3 and 5 train only mask decoders; they reuse the VLM outputs of the finished runs.
Experiment 4 trains no VLM for its second variant.

### Compute

- One NVIDIA RTX 5000 Ada (32 GB). The VLM runs in bfloat16; CLIP, DINOv2 and SAM features are computed
  in float32 and stored as float16.
- VLM training, from our logs: K = 0 about 30 min, K = 1 74 min, K = 2 about 85 min and K = 4 130 to 160 min
  for 1,200 steps; peak memory 13.7 GB at K = 2 and 19.3 GB at K = 4. Within VisA (600 steps): 14, 54 and
  98 min for K = 0, 2 and 4.
- One mask decoder (500 steps): 1 to 5 min. An experiment that only trains mask decoders takes minutes
  per run once the features are cached.
- Disk: CLIP features 171 GB and SAM features 19 GB for both datasets; DINOv2 features 170 GB more.
- Software: Python 3.12, PyTorch 2.14.1, Transformers 5.22.2, PEFT 0.22.0, OpenCLIP 3.3.0
  (`requirements.txt`).

## 1. Within VisA

Train on eight VisA categories, test on cashew and pcb1.

    bash experiments/additional/run_within_visa.sh

| K | I-AUROC | BAcc | Precision | Recall | P-AUPR ± SD | P-AUROC | Dice | ROUGE-L |
|---|---|---|---|---|---|---|---|---|
| 0 | 89.0 | 77.2 | 90.2 | 68.5 | 45.1 ± 8.8 | 95.5 | 34.1 | 39.5 |
| 1 | 91.9 | 80.7 | 84.0 | 86.8 | 52.2 ± 8.2 | 96.1 | 40.3 | 53.2 |
| 2 | 94.1 | 71.1 | 100.0 | 42.2 | 57.5 ± 8.7 | 97.9 | 23.2 | 42.5 |
| 4 | 95.3 | 89.1 | 91.7 | 88.0 | 51.5 ± 4.9 | 97.2 | 36.4 | 50.3 |

- I-AUROC rises with every added reference.
- ROUGE-L is 39.5 to 53.2%, against less than 4% across datasets: within one dataset the defect names
  of the training categories are also used for the test categories.
- At K = 2 the fixed Yes/No rule answers No too often (recall 42.2%), which also lowers the Dice of the
  final mask.
- With two test categories the SD over seeds is 5 to 9 points, so differences between rows are not reliable.
- **The K = 1 VLM is a development checkpoint.** It was trained for 600 steps starting from an earlier
  600-step LoRA, not from the original weights. `run_within_visa.sh 1` trains from the original
  weights for 600 steps; we did not run that, so it will not give this exact row. K = 0, 2 and 4 were
  trained with the script's commands.

## 2. Inputs of the mask decoder

The decoder is trained with some of its prompts removed. Without `<SEG>` it gets one learned prompt for
all images; without the map it gets SAM's "no mask" embedding.

    bash experiments/additional/run_mask_inputs.sh

P-AUPR ± SD:

| K | Decoder inputs | VisA → MVTec AD | MVTec AD → VisA | Within VisA |
|---|---|---|---|---|
| 1 | `<SEG>` | 20.6 ± 1.8 | 8.6 ± 0.8 | 40.3 ± 7.0 |
| 1 | `<SEG>` + residual | 41.3 ± 2.8 | 36.1 ± 1.6 | 44.2 ± 5.5 |
| 1 | `<SEG>` + map | 46.3 ± 0.3 | 29.1 ± 1.1 | 59.9 ± 6.1 |
| 1 | map + residual | 44.6 ± 3.3 | 40.3 ± 2.6 | 53.5 ± 9.4 |
| 1 | `<SEG>` + map + residual (pipeline) | 45.4 ± 0.9 | 40.2 ± 1.7 | 52.2 ± 8.2 |
| 1 | anomaly map alone, no training | 53.8 ± 1.0 | 29.7 ± 1.3 | 39.7 ± 1.7 |
| 0 | `<SEG>` | 19.2 ± 2.4 | 6.7 ± 1.7 | 36.7 ± 11.0 |
| 0 | `<SEG>` + query features (pipeline) | 38.4 ± 4.1 | 21.0 ± 5.6 | 45.1 ± 8.8 |

- The reference comparison carries the mask: `<SEG>` alone is the weakest trained version in every setup.
- `<SEG>` adds nothing measurable: map + residual without it is within one SD of the full version.
- The residual helps on MVTec AD → VisA (29.1 → 40.2) and not in the other two setups.
- On VisA → MVTec AD the anomaly map alone, without any training, is better than every trained
  decoder. A likely reason is that the decoder is trained on VisA, where defects are small, and does
  not carry the map's evidence over to the larger MVTec AD defects.

## 3. Mask loss

20 × focal loss (α = 0.75, γ = 2) + Dice, the mask loss of our milestone model, in place of
2 × BCE (defect pixels × 5) + 0.5 × Dice.

    bash experiments/additional/run_mask_loss.sh

P-AUPR ± SD:

| Setup | K | Weighted BCE + Dice (pipeline) | Focal + Dice |
|---|---|---|---|
| VisA → MVTec AD | 0 | 38.4 ± 4.1 | 37.4 ± 0.9 |
| VisA → MVTec AD | 1 | 45.4 ± 0.9 | 47.6 ± 1.1 |
| VisA → MVTec AD | 2 | 44.5 ± 4.6 | 45.8 ± 0.5 |
| VisA → MVTec AD | 4 | 50.4 ± 0.6 | 49.5 ± 3.3 |
| MVTec AD → VisA | 0 | 21.0 ± 5.6 | 23.2 ± 1.9 |
| MVTec AD → VisA | 1 | 40.2 ± 1.7 | 33.6 ± 0.7 |
| MVTec AD → VisA | 2 | 43.1 ± 0.9 | 39.8 ± 2.5 |
| MVTec AD → VisA | 4 | 44.0 ± 1.8 | 37.1 ± 1.2 |
| Within VisA | 0 | 45.1 ± 8.8 | 29.7 ± 5.3 |
| Within VisA | 1 | 52.2 ± 8.2 | 49.0 ± 5.5 |
| Within VisA | 2 | 57.5 ± 8.7 | 48.4 ± 11.6 |
| Within VisA | 4 | 51.5 ± 4.9 | 56.0 ± 10.6 |

Weighted BCE is higher in 8 of the 12 cases, by up to 15.4 points; focal loss is higher in 4, by at
most 4.5 points. The pipeline keeps weighted BCE.

## 4. How the VLM uses K = 2 and 4 references

The pipeline trains one VLM per K, with all K references in one prompt. The alternative needs no new
VLM: the K = 1 VLM is asked once per reference and its Yes/No scores are averaged; `<SEG>` and the text
come from the first reference. In both variants the patch comparison uses all K references and the
mask decoder is trained for that K.

    bash experiments/additional/run_averaged_references.sh

| Setup | K | VLM | I-AUROC | BAcc | P-AUPR ± SD | Dice | ROUGE-L |
|---|---|---|---|---|---|---|---|
| VisA → MVTec AD | 2 | one VLM per K (pipeline) | 97.2 | 88.2 | 44.5 ± 4.6 | 40.3 | 3.3 |
| VisA → MVTec AD | 2 | K = 1 VLM, scores averaged | 96.3 | 87.4 | 47.7 ± 0.2 | 42.7 | 3.3 |
| VisA → MVTec AD | 4 | one VLM per K (pipeline) | 97.5 | 89.4 | 50.4 ± 0.6 | 48.5 | 3.3 |
| VisA → MVTec AD | 4 | K = 1 VLM, scores averaged | 96.3 | 87.5 | 49.9 ± 2.3 | 47.3 | 3.8 |
| MVTec AD → VisA | 2 | one VLM per K (pipeline) | 89.9 | 74.4 | 43.1 ± 0.9 | 25.9 | 2.1 |
| MVTec AD → VisA | 2 | K = 1 VLM, scores averaged | 89.2 | 79.4 | 39.9 ± 4.2 | 29.5 | 2.9 |
| MVTec AD → VisA | 4 | one VLM per K (pipeline) | 92.6 | 79.8 | 44.0 ± 1.8 | 29.8 | 2.4 |
| MVTec AD → VisA | 4 | K = 1 VLM, scores averaged | 89.6 | 79.3 | 45.0 ± 1.2 | 30.5 | 2.9 |
| Within VisA | 2 | one VLM per K (pipeline) | 94.1 | 71.1 | 57.5 ± 8.7 | 23.2 | 42.5 |
| Within VisA | 2 | K = 1 VLM, scores averaged | 93.6 | 83.0 | 59.4 ± 10.4 | 41.7 | 53.2 |
| Within VisA | 4 | one VLM per K (pipeline) | 95.3 | 89.1 | 51.5 ± 4.9 | 36.4 | 50.3 |
| Within VisA | 4 | K = 1 VLM, scores averaged | 93.7 | 84.2 | 60.9 ± 9.5 | 38.5 | 53.2 |

- A VLM trained per K has the higher I-AUROC in all six cases, by 0.5 to 3.0 points. This is why the
  pipeline uses it.
- At K = 4 its balanced accuracy is also higher in all three setups. At K = 2 it answers No too
  often in two setups (74.4 against 79.4, and 71.1 against 83.0).
- No P-AUPR difference is larger than the larger of the two seed SDs.
- The within-VisA rows of the second variant use the development K = 1 VLM described in Section 1.

## 5. Patch encoder: DINOv2 in place of CLIP

DINOv2 ViT-L/14 at 518 px (same 37 × 37 grid, blocks 6, 12, 18, 24) replaces CLIP for the patch
comparison only. The VLM outputs and the SAM decoder are unchanged, and the mask decoder is trained
again. This is not Experiment 3 of our report, which also changed the VLM input and the decoder.

    bash experiments/additional/dinov2/run_dinov2.sh

P-AUPR; the trained mask with ± SD over seeds:

| Setup | K | Map alone, CLIP | Map alone, DINOv2 | Trained mask, CLIP | Trained mask, DINOv2 |
|---|---|---|---|---|---|
| VisA → MVTec AD | 0 | – | – | 38.4 ± 4.1 | 44.3 ± 1.4 |
| VisA → MVTec AD | 1 | 53.8 | 58.9 | 45.4 ± 0.9 | 48.3 ± 0.7 |
| VisA → MVTec AD | 2 | 56.1 | 61.5 | 44.5 ± 4.6 | 47.8 ± 2.5 |
| VisA → MVTec AD | 4 | 59.0 | 64.2 | 50.4 ± 0.6 | 51.6 ± 2.5 |
| MVTec AD → VisA | 0 | – | – | 21.0 ± 5.6 | 26.5 ± 7.1 |
| MVTec AD → VisA | 1 | 29.7 | 36.5 | 40.2 ± 1.7 | 37.5 ± 0.7 |
| MVTec AD → VisA | 2 | 33.7 | 39.7 | 43.1 ± 0.9 | 39.5 ± 2.0 |
| MVTec AD → VisA | 4 | 36.8 | 42.4 | 44.0 ± 1.8 | 41.8 ± 4.4 |
| Within VisA | 0 | – | – | 45.1 ± 8.8 | 32.1 ± 7.9 |
| Within VisA | 1 | 39.7 | 30.1 | 52.2 ± 8.2 | 43.5 ± 10.0 |
| Within VisA | 2 | 44.8 | 31.9 | 57.5 ± 8.7 | 43.2 ± 10.5 |
| Within VisA | 4 | 47.5 | 32.7 | 51.5 ± 4.9 | 44.0 ± 8.6 |

- The DINOv2 anomaly map alone is better than CLIP's in both cross-dataset setups (by 5 to 7 points)
  and worse within VisA (by 10 to 15 points).
- With the trained decoder, DINOv2 is higher on VisA → MVTec AD at every K, lower on MVTec AD → VisA
  for K ≥ 1, and lower within VisA at every K. There is no consistent gain, so the pipeline keeps CLIP.
- DINOv2 features are computed in full precision; in half precision the tokens of blocks 18 and 24
  came out wrong.

## Switches that exist but were not run

`train_vlm.py --no-type` (answer without the defect type), `train_vlm.py --steps 0` (the original VLM
without LoRA training) and `evaluate.py --layers` (anomaly map from other CLIP layers) are in the code,
but we have no results for them.

## Files

| File | Content |
|---|---|
| `run_within_visa.sh` | Experiment 1: the pipeline within VisA, for every K |
| `run_mask_inputs.sh`, `run_mask_loss.sh` | Experiments 2 and 3: mask decoders with other inputs or another loss |
| `run_averaged_references.sh` | Experiment 4: K = 2 and 4 with the K = 1 VLM |
| `dinov2/cache_dino_features.py` | Experiment 5: cache DINOv2 features in the layout of the CLIP cache |
| `dinov2/dino_features.py`, `dinov2/run_dino.py`, `dinov2/run_dinov2.sh` | Experiment 5: mask decoder on DINOv2 features, then evaluation |
| `tables.py` | Prints every table of this file and of the main README |
| `results/final/<run>/`, `results/dinov2/<run>/` | Summary files of our runs (`*summary.csv`), as written by `evaluate.py` and `evaluate_text.py` |
