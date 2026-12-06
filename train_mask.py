"""Stage 3: train the mask head on the training dataset.

    python train_mask.py --name visa_to_mvtec                # the full pipeline: <SEG> + map + backbone features
    python train_mask.py --name visa_to_mvtec --no-residual  # without backbone features
    python train_mask.py --name visa_to_mvtec --shots 2      # two reference images per query
    python train_mask.py --name visa_to_mvtec_0ref --shots 0 # no reference image (VLM trained with --no-reference):
                                                             # no anomaly map; the query's own CLIP features
                                                             # take the place of the difference features

Ablations (any combination):
    --no-seg        no <SEG> state (one learned prompt for all images instead)
    --no-map        no anomaly map
    --no-residual   no CLIP difference features
    --focal         the mask loss of our milestone model (20 x focal + Dice) in place of weighted BCE + Dice

Each update uses 16 pairs: 12 defective (random categories) and 4 healthy.
Loss: 2 x pixel BCE (defect pixels x 5) + 0.5 x Dice.

Writes results/final/<name>/mask_head_<version>_seed<k>.pt, with the full training state.
Run the same command again to continue an interrupted training.
"""
import argparse
import time

import numpy as np
import torch
from transformers import SamModel

import config
from arch.sam_head import MaskHead, focal_mask_loss, mask_loss
from data.mask_inputs import MaskInputs
from reproducibility import restore_rng, rng_state, seed_run


def version_name(use_seg, use_map, use_residual, shots=1):
    features = "residual" if shots else "query features"   # without a reference there is nothing to subtract
    parts = [name for name, used in (("seg", use_seg), ("map", use_map and shots > 0), (features, use_residual)) if used]
    return "+".join(parts) or "image only"


def build_head(sam, version, cfg):
    return MaskHead(sam, "seg" in version, "map" in version, "residual" in version or "features" in version, layers=len(cfg["clip_layers"]),
                    feature_width=cfg["feature_width"], feature_dropout=cfg["feature_dropout"])


def head_file(run, version, seed, shots=1):
    shot = "" if shots == 1 else f"_shots{shots}"
    return run / f"mask_head_{version.replace('+', '_').replace(' ', '_')}_seed{seed}{shot}.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--no-seg", action="store_true")
    parser.add_argument("--no-map", action="store_true")
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--focal", action="store_true", help="the milestone model's mask loss: 20 x focal + Dice")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=config.MASK["steps"])
    parser.add_argument("--shots", type=int, default=1, help="reference images per query")
    args = parser.parse_args()

    cfg = dict(config.MASK, steps=args.steps)
    run = config.RUNS / args.name
    version = version_name(not args.no_seg, not args.no_map, not args.no_residual, args.shots)
    version += "+focal" if args.focal else ""
    sam = SamModel.from_pretrained(cfg["sam_id"]).to("cuda").eval().requires_grad_(False)
    data = MaskInputs(run, sam, cfg["clip_layers"], args.shots)
    sam.vision_encoder = None   # only the decoder is needed from here on
    torch.cuda.empty_cache()

    label, category = data.pair["label"][data.train_pairs], data.pair["category"][data.train_pairs]
    healthy = data.train_pairs[~label]
    defective = {c: data.train_pairs[label & (category == c)] for c in sorted(set(category))}
    categories = list(defective)
    print(f"version: {version} · {args.shots} reference(s) per query · train on {data.train}: {int(label.sum())} defective and {len(healthy)} healthy pairs")

    for seed in args.seeds:
        file = head_file(run, version, seed, args.shots)
        state = torch.load(file, map_location="cuda", weights_only=False) if file.exists() else None
        if state and state["step"] >= args.steps:
            print(f"seed {seed}: already trained")
            continue
        rng = seed_run(seed)
        head = build_head(sam, version, cfg).to("cuda")
        new = head.new_parameters()
        from_sam = [p for p in head.parameters() if all(p is not q for q in new)]
        optimizer = torch.optim.AdamW([dict(params=from_sam, lr=cfg["lr_decoder"]), dict(params=new, lr=cfg["lr_new"])],
                                      weight_decay=cfg["weight_decay"])
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / cfg["warmup_steps"]))
        log, first = [], 1
        if state:   # continue exactly where this head stopped
            head.load_state_dict(state["head"])
            optimizer.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["schedule"])
            restore_rng(rng, state)
            log, first = state["log"], state["step"] + 1
            print(f"seed {seed}: resumed from step {state['step']}")

        def save(step):
            torch.save(dict(arm=version, seed=seed, shots=args.shots, step=step, head=head.state_dict(), optimizer=optimizer.state_dict(),
                            schedule=schedule.state_dict(), log=log, settings=cfg, **rng_state(rng)), file)

        started = time.time()
        for step in range(first, args.steps + 1):
            head.train()
            n_defective = cfg["batch"] - cfg["healthy_in_batch"]
            index = np.concatenate([[rng.choice(defective[c]) for c in rng.choice(categories, n_defective)],
                                    rng.choice(healthy, cfg["healthy_in_batch"], replace=False)])
            inputs, truth = data.batch(index, head.features is not None)
            if args.focal:
                loss, bce, dice = focal_mask_loss(head(*inputs), truth)
            else:
                loss, bce, dice = mask_loss(head(*inputs), truth, cfg["bce_weight"], cfg["dice_weight"],
                                            cfg["defect_pixel_weight"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), cfg["clip_norm"])
            optimizer.step()
            schedule.step()
            log.append(dict(arm=version, seed=seed, step=step, loss=float(loss), bce=bce, dice=dice))
            if step % 250 == 0 or step == args.steps:
                print(f"{version} · seed {seed} · step {step} · loss {np.mean([r['loss'] for r in log[-100:]]):.3f} · "
                      f"{(time.time() - started) / 60:.1f} min", flush=True)
                save(step)
        del head, optimizer
        torch.cuda.empty_cache()
    print("Done. Next: evaluate.py --name", args.name, "" if args.shots == 1 else f"--shots {args.shots}")


if __name__ == "__main__":
    main()
