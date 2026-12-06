# FlawTrace

**Vision-Language Anomaly Detection and Segmentation with Composite Healthy References**

Alankrit Gupta, Aaron Pinder, Auryn Yamamura · CS 7643 Deep Learning course project, Georgia Tech, Fall 2026

Given `K` healthy reference images of an object category and a query image of the same category,
FlawTrace gives three outputs:

1. **Decision:** is the query defective (the model's Yes/No answer, no threshold to tune).
2. **Text:** a sentence that names the object and the type of defect.
3. **Mask:** the defective pixels.

It is trained on the categories of one dataset and tested on categories it has never seen, with
`K` = 0, 1, 2 or 4 references.

![The FlawTrace pipeline](assets/pipeline.png)

## Pipeline

| Stage | What it does | Trained |
|---|---|---|
| CLIP ViT-L/14 at 518 px (37 × 37 patches, blocks 6, 12, 18, 24) | Matches every query patch to its most similar patch over all `K` references. Gives the signed residual (query minus matched patch) and an anomaly map (mean cosine distance, divided by its median, on a log scale). | No |
| Qwen3-VL-2B-Instruct + LoRA | Reads the raw reference and query images and a question. Answers `Yes. This {name} has a defect: {types}. <SEG>` or `No. This {name} has no defect.` | LoRA only |
| SAM ViT-B mask decoder | Predicts the mask. Sparse prompt: the hidden state of `<SEG>`. Dense prompt: the anomaly map and the residual. | Decoder and prompt layers |

- The decision is the sign of `log p(Yes) − log p(No)` at the first answer position. I-AUROC uses the same score.
- The final mask is emptied when the answer is No.
- At `K = 0` there is nothing to match: the decoder gets the query's own CLIP features and no anomaly map.
- One model is trained per `K`. The VLM is trained first, then the mask decoder on the saved `<SEG>` states.

## Results

Trained on one dataset and tested on the other, so every test category is unseen. All values in %.
I-AUROC / P-AUPR:

| Transfer | Method | K = 0 | K = 1 | K = 2 | K = 4 |
|---|---|---|---|---|---|
| VisA → MVTec AD | AdaptCLIP | 93.5 / 38.3 | 94.5 / 53.7 | 95.7 / 55.1 | 96.6 / 57.2 |
| VisA → MVTec AD | FlawTrace | 93.3 / 38.4 | 96.2 / 45.4 | 97.2 / 44.5 | 97.5 / 50.4 |
| MVTec AD → VisA | AdaptCLIP | 84.8 / 26.1 | 90.5 / 38.9 | 92.2 / 40.7 | 93.1 / 41.8 |
| MVTec AD → VisA | FlawTrace | 85.3 / 21.0 | 88.8 / 40.2 | 89.9 / 43.1 | 92.6 / 44.0 |

AdaptCLIP values are those reported by its authors (Gao et al., AAAI 2026). It gives a score and a map,
but no decision without a threshold and no text.

Further measures of FlawTrace:

| Transfer | K | BAcc | Precision | Recall | P-AUPR ± SD | P-AUROC | Dice | ROUGE-L |
|---|---|---|---|---|---|---|---|---|
| VisA → MVTec AD | 0 | 80.6 | 87.7 | 92.7 | 38.4 ± 4.1 | 87.2 | 38.2 | 1.9 |
| VisA → MVTec AD | 1 | 87.0 | 92.1 | 92.8 | 45.4 ± 0.9 | 89.4 | 39.0 | 3.3 |
| VisA → MVTec AD | 2 | 88.2 | 93.4 | 94.0 | 44.5 ± 4.6 | 89.1 | 40.3 | 3.3 |
| VisA → MVTec AD | 4 | 89.4 | 93.9 | 94.0 | 50.4 ± 0.6 | 91.2 | 48.5 | 3.3 |
| MVTec AD → VisA | 0 | 77.1 | 80.9 | 82.7 | 21.0 ± 5.6 | 94.6 | 13.2 | 0.9 |
| MVTec AD → VisA | 1 | 79.2 | 90.3 | 68.6 | 40.2 ± 1.7 | 95.0 | 26.2 | 2.9 |
| MVTec AD → VisA | 2 | 74.4 | 97.3 | 50.5 | 43.1 ± 0.9 | 94.5 | 25.9 | 2.1 |
| MVTec AD → VisA | 4 | 79.8 | 95.9 | 64.2 | 44.0 ± 1.8 | 94.3 | 29.8 | 2.4 |

- **BAcc, precision, recall:** of the Yes/No decision, with defective as the positive class.
- **P-AUPR, P-AUROC:** from the decoder's pixel scores; ± is the SD over three mask-decoder seeds.
- **Dice:** of the final mask (emptied on No), on defective images.
- **ROUGE-L:** between the written and the annotated defect type, on defective images. Defect names do
  not transfer between the two datasets.

These are Tables 2 and 3 of our report. `python experiments/additional/tables.py` prints them from the summary files
in `experiments/additional/results/`. More experiments (within VisA, decoder inputs, mask loss, DINOv2) are in
[`experiments/additional/`](experiments/additional/README.md).

## Setup

    pip install -r requirements.txt

Tested with Python 3.12 and one NVIDIA RTX 5000 Ada (32 GB).

Datasets, caches and results are looked up under one root folder: the folder that contains this
repository, or `FLAWTRACE_ROOT` if that variable is set. All paths are listed at the top of `config.py`.

| Path under the root | Content |
|---|---|
| `baselines/adaptclip/datasets/visa/` | VisA with `split_csv/1cls.csv` and each category's `image_anno.csv` |
| `baselines/adaptclip/datasets/mvtec/` | MVTec AD with `meta.json` (as written by AdaptCLIP's dataset preparation) |
| `data/feature_cache/` | Cached CLIP and SAM features, written by this code: about 190 GB for both datasets |
| `data/hf_cache/` | Downloaded Qwen3-VL weights |
| `results/final/<run>/` | Checkpoints and results of every run |

## Run

Cache the CLIP features once per dataset:

    python cache_clip_features.py --dataset visa
    python cache_clip_features.py --dataset mvtec

Then run one transfer direction for all `K`:

    bash run_pipeline.sh visa_to_mvtec        # train on VisA, test on MVTec AD
    bash run_pipeline.sh mvtec_to_visa        # train on MVTec AD, test on VisA
    bash run_pipeline.sh visa_to_mvtec 1 4    # only some K

`K = 1` must come first: it fixes the four test references of every category, and `K = 2` and `4`
use the same ones. Every stage continues where it stopped if the command is started again.

The stages for `K = 1`, if you prefer to run them one by one:

    python train_vlm.py     --name visa_to_mvtec --train visa        # 1. train the LoRA
    python run_vlm.py       --name visa_to_mvtec --test-references 4 # 2. Yes/No scores, text, <SEG> states
    python train_mask.py    --name visa_to_mvtec                     # 3. train the mask decoder (three seeds)
    python evaluate.py      --name visa_to_mvtec                     # 4. decision and mask measures
    python evaluate_text.py --name visa_to_mvtec                     #    precision, recall, F1, ROUGE-L

| K | Run name | What changes |
|---|---|---|
| 0 | `<setup>_0ref` | `train_vlm.py --no-reference`; mask stages with `--shots 0` |
| 1 | `<setup>` | as above |
| 2, 4 | `<setup>_vlm<K>` | `train_vlm.py --shots K --pairs-from <setup>`; mask stages with `--shots K` |

How the test references are used: each target category has four fixed healthy test references.
`K = 1` uses each of them in turn, `K = 2` four pairs of them, `K = 4` all four at once.
Results are averaged over these reference sets, then over categories.

### Outputs

Every run folder `results/final/<run>/` holds:

| File | Content |
|---|---|
| `config.json`, `pairs.npz` | Settings and the fixed lists of (query, reference) pairs |
| `checkpoint_<step>/`, `train_log.csv` | LoRA checkpoints with the full training state |
| `test_scores.csv`, `test_results.csv` | Yes/No score and written text of every test pair; decision measures per category |
| `mask_head_*.pt` | Trained mask decoders, one per seed |
| `summary.csv`, `text_summary.csv` | The final tables of the mask and of the decision and text (`summary.csv` is named `shots<K>_summary.csv` for K ≠ 1); `results.csv` and `by_category.csv` give the detail |

## Training settings

| | VLM (LoRA) | Mask decoder |
|---|---|---|
| Trainable | LoRA on the language model's attention (rank 16, α 32, dropout 0.05) | SAM mask decoder, map-input layers, new prompt layers |
| Loss | Next-token cross-entropy on the answer, first token (Yes/No) × 5 | 2 × BCE (defect pixels × 5) + 0.5 × Dice |
| Batch | 8 queries from 8 categories, 4 healthy and 4 defective | 12 defective and 4 healthy queries |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0.01 | AdamW, 1e-4 (SAM parts) and 1e-3 (new layers), weight decay 0.01 |
| Schedule | 30 warm-up steps, then constant; 1,200 steps | 50 warm-up steps, then constant; 500 steps; 3 seeds |
| Other | Gradient norm clipped at 1; bfloat16; category name omitted in 20% of examples | Gradient norm clipped at 1 |

The final checkpoint is used; nothing is selected on the test dataset. All values are in `config.py`.

Compute on one RTX 5000 Ada (32 GB), from our logs:

| Stage | Time | Peak GPU memory (PyTorch) |
|---|---|---|
| VLM training, 1,200 steps | K = 0: about 30 min · K = 1: 74 min (one run logged) · K = 2: about 85 min · K = 4: 130 to 160 min | 13.7 GB at K = 2, 19.3 GB at K = 4 |
| VLM scoring of the test and mask-training pairs | 10 min (K = 0) to 100 min | not logged |
| Mask decoder, 500 steps | 1 to 5 min per seed | not logged |

## Files

| File | Content |
|---|---|
| `config.py` | Paths, prompts and every setting |
| `cache_clip_features.py` | Stage 0: cache CLIP features |
| `train_vlm.py`, `run_vlm.py` | Stages 1 and 2: the VLM |
| `train_mask.py` | Stage 3: the mask decoder |
| `evaluate.py`, `evaluate_text.py` | Stage 4: results |
| `arch/vlm.py` | The VLM: loss, Yes/No score, `<SEG>` state |
| `arch/clip_features.py` | Patch matching, anomaly map and residual |
| `arch/sam_head.py` | Mask decoder with its prompts, and the mask loss |
| `data/datasets.py` | Records, defect types, fixed lists of (query, reference) pairs |
| `data/mask_inputs.py` | Collects a pair's SAM features, `<SEG>` state, anomaly map and true mask |
| `metrics.py` | Every reported measure |
| `run_pipeline.sh` | All stages for one transfer direction and all `K` |
| `experiments/additional/` | Further experiments, their results and the summary files behind every table |

## Notes on what this repository covers

- This code produced the full-pipeline results of our report (Experiment 0, Tables 2 and 3).
  Experiments 1 to 3 of the report (multiscale matching, decoder against raw map, DINOv2 with its own
  decoder) were run with a separate experiment runner; its code belongs in `experiments/`.
  `experiments/additional/` holds further experiments that are not in the report.
- The `K = 1` VLM of VisA → MVTec AD was trained in the development notebook that this code was
  packaged from, with the same settings; `train_vlm.py` was not run again for it. The pair lists that
  this code builds are identical to the ones of our runs.
- Models and data: [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), CLIP through
  [OpenCLIP](https://github.com/mlfoundations/open_clip), [SAM](https://huggingface.co/facebook/sam-vit-base),
  VisA and MVTec AD. The 518-pixel CLIP input and the cross-dataset protocol follow AdaptCLIP; the
  `<SEG>` prompt follows LISA.

## License

MIT, see `LICENSE`.
