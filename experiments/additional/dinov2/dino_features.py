"""DINOv2 ViT-L/14 patch features in place of CLIP's, read from the cache written by cache_dino_features.py.

The comparison itself (nearest patch, anomaly map, signed residual) is the pipeline's own
(arch/clip_features.PatchComparison); only the folder the features come from changes.
"""
import numpy as np

from arch.clip_features import PatchComparison
from cache_dino_features import dino_cache


class DinoComparison(PatchComparison):
    def __init__(self, dataset, layers):
        folder = dino_cache(dataset)
        assert (folder / "complete.json").exists(), f"Run experiments/additional/dinov2/cache_dino_features.py --dataset {dataset} first."
        self.layers = [np.load(folder / f"layer_{l:02d}.npy", mmap_mode="r") for l in layers]
        self.valid = np.load(folder / "valid.npy", mmap_mode="r")
        self.mask256 = np.load(folder / "mask_256.npy", mmap_mode="r")
