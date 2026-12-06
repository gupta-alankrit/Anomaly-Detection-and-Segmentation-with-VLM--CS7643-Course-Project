"""Cache frozen DINOv2 ViT-L/14 patch features at 518 pixels (37 x 37 patches) for VisA or MVTec.

    python experiments/additional/dinov2/cache_dino_features.py --dataset visa
    python experiments/additional/dinov2/cache_dino_features.py --dataset mvtec

Same layout as the CLIP cache (cache_clip_features.py), so the pipeline reads it unchanged:
layer_06/12/18/24.npy hold the patch tokens after those transformer blocks (no final layer norm, class
token removed, not normalized, float16), one row per line of the CLIP cache's manifest.csv. The manifest,
the padding flags and the ground-truth masks do not depend on the encoder; they are linked from the CLIP cache.

Size: 11.2 MB per image -> VisA about 113 GB, MVTec about 56 GB. Run the same command again to resume.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # the pipeline's code
from config import CLIP_CACHE, DATA_ROOTS   # noqa: E402
from data.datasets import load_records     # noqa: E402

SIZE, GRID, WIDTH, LAYERS = 518, 37, 1024, (6, 12, 18, 24)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet, as DINOv2 expects
HUB = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
SHARED = ("manifest.csv", "valid.npy", "mask_256.npy")


def dino_cache(dataset):
    return CLIP_CACHE[dataset].parent / f"{dataset}_dinov2_vit_l14_518"


def build_model():
    source = dict(repo_or_dir=str(HUB), source="local") if HUB.exists() else dict(repo_or_dir="facebookresearch/dinov2")
    return torch.hub.load(model="dinov2_vitl14", **source).cuda().eval().requires_grad_(False)


class Images(torch.utils.data.Dataset):
    def __init__(self, root, records):
        self.root, self.records = Path(root), records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        with Image.open(self.root / self.records[i]["image"]) as im:   # black pad right/bottom to a square, as for CLIP
            im = im.convert("RGB")
            w, h = im.size
            im = ImageOps.expand(im, (0, 0, max(w, h) - w, max(w, h) - h)).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
        return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=("visa", "mvtec"), required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="cache only the first n rows (quick check)")
    a = p.parse_args()

    source, cache = CLIP_CACHE[a.dataset], Path(a.out or dino_cache(a.dataset))
    records = load_records(a.dataset)
    n = a.limit or len(records)
    done, state = cache / "complete.json", cache / "progress.json"
    if done.exists():
        print("Complete cache already available:", cache)
        return
    need = n * len(LAYERS) * GRID * GRID * WIDTH * 2 / 2**30
    cache.mkdir(parents=True, exist_ok=True)
    print(f"{n} images · {need:.1f} GiB · {cache}", flush=True)
    if state.exists():
        start = json.loads(state.read_text())["next_row"]
        arrays = {l: np.load(cache / f"layer_{l:02d}.npy", mmap_mode="r+") for l in LAYERS}
    else:
        assert shutil.disk_usage(cache).free / 2**30 > need + 20, "Not enough free disk space."
        start = 0
        arrays = {l: np.lib.format.open_memmap(cache / f"layer_{l:02d}.npy", mode="w+", dtype="float16",
                                               shape=(n, GRID * GRID, WIDTH)) for l in LAYERS}
        for name in SHARED:   # the same for every encoder
            if not (cache / name).exists():
                (cache / name).symlink_to((source / name).resolve())
        (cache / "config.json").write_text(json.dumps(dict(
            dataset=a.dataset, model="DINOv2 ViT-L/14 (torch hub dinov2_vitl14)", rows=n, image_size=SIZE, grid=[GRID, GRID],
            layers=list(LAYERS), preprocessing="RGB; black pad right/bottom to square; PIL bicubic to 518; ImageNet normalization",
            layer_NN="patch tokens after transformer block NN, without the final layer norm; class token removed; not normalized",
            dtype_forward="CUDA float32, stored as float16", shared_with_clip_cache=list(SHARED)), indent=2))
        state.write_text(json.dumps(dict(next_row=0)))

    model = build_model()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(Images(DATA_ROOTS[a.dataset], records), range(start, n)),
                                         batch_size=a.batch, num_workers=a.workers, shuffle=False)
    row = flushed = start
    began = time.time()
    with torch.inference_mode():
        for x in loader:
            # Full precision on purpose: under half precision the tokens of blocks 18 and 24 come out wrong.
            out = model.get_intermediate_layers(x.cuda(non_blocking=True), n=[l - 1 for l in LAYERS], norm=False)
            end = row + len(x)
            for l, tokens in zip(LAYERS, out):
                data = tokens.to(torch.float16).cpu().numpy()
                assert data.shape == (len(x), GRID * GRID, WIDTH) and np.isfinite(data).all(), f"Invalid layer {l} at row {row}"
                arrays[l][row:end] = data
            row = end
            if row - flushed >= 512 or row == n:
                for v in arrays.values():
                    v.flush()
                state.write_text(json.dumps(dict(next_row=row)))
                flushed = row
                rate = (row - start) / (time.time() - began)
                print(f"{row}/{n} · {rate:.1f} images/s · about {(n - row) / rate / 60:.0f} min left · "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    done.write_text(json.dumps(dict(rows=n)))
    print("Ready:", cache)


if __name__ == "__main__":
    main()
