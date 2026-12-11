"""Reading the BioMassters subset, handling missing values, normalising, and caching model-ready arrays."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import convolve, uniform_filter
from tifffile import imread

S1_BANDS = ["ASC VV", "ASC VH", "DSC VV", "DSC VH"]
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
CHANNELS = S1_BANDS + S2_BANDS + ["CLP"]      # channel order of the cache
MASKS = ["ASC", "DSC", "S2", "CLP"]          # where each input is present
GROUPS = {"VV": [0, 2], "VH": [1, 3], "Visible (B2–B4)": [4, 5, 6], "Red-edge (B5–B7)": [7, 8, 9],
          "NIR (B8, B8A)": [10, 11], "SWIR (B11, B12)": [12, 13]}
FOLDERS = {"train": "AGB_training_set", "val": "AGB_training_set", "test": "AGB_test_set"}


def local_mean_std(img, size=5):
    """img: (H, W, C) -> local mean and std per channel. Missing (NaN) pixels are left out."""
    valid = np.isfinite(img)
    n = uniform_filter(valid.astype(float), (size, size, 1))
    n[n < 1e-6] = np.nan
    x = np.where(valid, img, 0.0)
    mean = uniform_filter(x, (size, size, 1)) / n
    sq = uniform_filter(x ** 2, (size, size, 1)) / n
    return mean, np.sqrt(np.maximum(sq - mean ** 2, 0))


def read_tile(folder, row):
    """15 channels with missing values as NaN, the reference biomass, and the pixels that can be scored.

    The rules are those of project.ipynb: S1 values of -9999 or 0 are missing; S2 is missing where all
    10 bands are 0 or where it holds constant filler; a pixel is scored if it has ascending S1, S2 and a
    finite reference.
    """
    s1 = imread(folder / row.s1_file).astype(float)
    s2 = imread(folder / row.s2_file).astype(float)
    agb = imread(folder / row.agb_file).astype(float)
    s2, clp = s2[..., :10], s2[..., 10]
    s1[(s1 == -9999) | (s1 == 0)] = np.nan
    constant = (local_mean_std(s2)[1] < 0.1).all(-1)
    s2_missing = (s2 == 0).all(-1) | (convolve(constant.astype(float), np.ones((5, 5))) > 0)
    s2[s2_missing] = np.nan
    clp[(clp == 255) | s2_missing] = np.nan
    valid = np.isfinite(s1[..., :2]).all(-1) & ~s2_missing & np.isfinite(agb)
    return np.concatenate([s1, s2, clp[..., None]], axis=-1), agb, valid


def to_physical(img):
    """S1 stays in dB, clipped to [-50, 5]; S2 becomes reflectance in [0, 1]; CLP becomes a fraction."""
    out = img.copy()
    out[..., :4] = np.clip(out[..., :4], -50, 5)
    out[..., 4:14] = np.clip(out[..., 4:14] / 10000, 0, 1)
    out[..., 14] /= 100
    return out


def prepare(root=".", cache="cache"):
    """Read every tile once and save normalised inputs, masks, reference and scored pixels per split.

    Each channel is standardised with the mean and standard deviation of the training tiles only,
    ignoring missing pixels. Missing inputs are then set to 0, the training mean, and flagged in masks.
    """
    root, cache = Path(root), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(root / "split.csv").set_index("chip_id").split
    raw = {}
    for name in ("train", "val", "test"):
        folder = root / FOLDERS[name]
        meta = pd.read_csv(folder / "metadata.csv")
        meta = meta[meta.chip_id.map(split) == name].reset_index(drop=True)
        tiles = [read_tile(folder, row) for row in meta.itertuples()]
        raw[name] = dict(x=np.stack([to_physical(t[0]) for t in tiles]).astype(np.float32),
                         y=np.stack([t[1] for t in tiles]).astype(np.float32),
                         valid=np.stack([t[2] for t in tiles]), chip_id=meta.chip_id.to_numpy().astype(str))

    x = raw["train"]["x"]
    mean = np.array([np.nanmean(x[..., c]) for c in range(x.shape[-1])])
    std = np.array([np.nanstd(x[..., c]) for c in range(x.shape[-1])])
    stats = dict(channels=CHANNELS, mean=mean.tolist(), std=std.tolist())
    (cache / "stats.json").write_text(json.dumps(stats, indent=1))

    for name, d in raw.items():
        x = d.pop("x")
        ok = np.stack([np.isfinite(x[..., c]) for c in (0, 2, 4, 14)], axis=1)       # ASC, DSC, S2, CLP
        x = np.nan_to_num((x - mean) / std).transpose(0, 3, 1, 2).astype(np.float16)
        np.savez(cache / f"{name}.npz", x=x, ok=ok, **d)
        print(f"{name}: {len(x)} tiles, {d['valid'].mean():.2%} of pixels scored")
    return stats


SENSORS = {"S1": [0, 1, 2, 3], "S2": list(range(4, 14)), "S1+S2": list(range(14))}


class Tiles:
    """One split held in memory, with the input channels of a sensor set.

    Channels come as an S1 block (its bands, then a mask of where descending S1 exists) followed by an
    S2 block (its bands, then a mask of where S2 exists), so that fusion models can split them.
    `drop` removes cache channels, for retraining without a band group.
    """

    def __init__(self, split, sensors="S1+S2", cache="cache", clp=False, drop=()):
        d = np.load(Path(cache) / f"{split}.npz")
        x, ok = d["x"], d["ok"]
        bands = [b for b in SENSORS[sensors] if b not in drop]
        s1 = [b for b in bands if b < 4]
        s2 = [b for b in bands if b >= 4] + ([14] if clp and sensors != "S1" else [])
        blocks, self.channels, self.position = [], [], {}
        if s1:
            blocks += [x[:, s1], ok[:, [1]]]
            self.channels += [CHANNELS[b] for b in s1] + ["DSC present"]
        self.n_s1 = len(self.channels)
        if s2:
            blocks += [x[:, s2], ok[:, [2]]] + ([ok[:, [3]]] if 14 in s2 else [])
            self.channels += [CHANNELS[b] for b in s2] + ["S2 present"] + (["CLP present"] if 14 in s2 else [])
        for b in s1 + s2:
            self.position[b] = self.channels.index(CHANNELS[b])
        self.x = torch.from_numpy(np.concatenate([b.astype(np.float16) for b in blocks], 1))
        self.y = torch.from_numpy(d["y"])                   # reference biomass in Mg/ha, NaN if missing
        self.valid = torch.from_numpy(d["valid"])           # pixels that are scored
        self.chip_id = d["chip_id"]

    def __len__(self):
        return len(self.x)


if __name__ == "__main__":
    prepare()
