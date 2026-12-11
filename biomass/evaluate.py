"""Scores, confidence intervals and input-importance analyses for saved runs.

All models are scored on the same pixels: those with ascending S1, S2 and a finite reference.
Intervals resample whole test tiles (4,000 draws, seed 0), as in project.ipynb.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import GROUPS, Tiles
from .models import build
from .train import SCALE, predict

RANGES = [-np.inf, 0, 50, 100, 150, 200, 300, np.inf]
RANGE_NAMES = ["0", "0–50", "50–100", "100–150", "150–200", "200–300", "above 300"]


def reference(split="test", cache="cache"):
    d = np.load(Path(cache) / f"{split}.npz")
    return np.nan_to_num(d["y"]).astype(np.float64), d["valid"], d["chip_id"]


def cloud_probability(split="test", cache="cache"):
    """S2 cloud probability per pixel (0 to 1), NaN where it is missing."""
    d = np.load(Path(cache) / f"{split}.npz")
    stats = json.loads((Path(cache) / "stats.json").read_text())
    k = stats["channels"].index("CLP")
    clp = d["x"][:, k].astype(np.float32) * stats["std"][k] + stats["mean"][k]
    return np.where(d["ok"][:, 3], clp, np.nan)


def has_dsc(split="test", cache="cache"):
    """Whether each tile has descending S1."""
    return np.load(Path(cache) / f"{split}.npz")["ok"][:, 1].any((1, 2))


def load_result(name, runs="runs"):
    return json.loads((Path(runs) / name / "result.json").read_text())


def load_pred(name, split="test", runs="runs"):
    return np.load(Path(runs) / name / f"{split}_pred.npy").astype(np.float64)


def scores(pred, y, valid):
    """The scores of project.ipynb, pooled over the scored pixels."""
    e, yy = (pred - y)[valid], y[valid]
    forest = yy > 0
    sse = np.where(valid, pred - y, 0) ** 2
    per_tile = np.sqrt(sse.sum((1, 2)) / valid.sum((1, 2)))
    return {"RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)), "bias": np.mean(e),
            "R²": 1 - np.sum(e ** 2) / np.sum((yy - yy.mean()) ** 2),
            "R², forest": 1 - np.sum(e[forest] ** 2) / np.sum((yy[forest] - yy[forest].mean()) ** 2),
            "mean per-tile RMSE": per_tile.mean(),
            "RMSE, reference clipped at 500": np.sqrt(np.mean((pred[valid] - np.minimum(yy, 500)) ** 2))}


def tile_errors(pred, y, valid):
    """Squared error summed per tile, and scored pixels per tile."""
    return (np.where(valid, pred - y, 0) ** 2).sum((1, 2)), valid.sum((1, 2))


def bootstrap(sse, n_pixels, draws=4000, seed=0):
    """Pooled RMSE on resamples of whole tiles; the same resamples for every model."""
    idx = np.random.default_rng(seed).integers(0, len(sse), (draws, len(sse)))
    return np.sqrt(sse[idx].sum(1) / n_pixels[idx].sum(1))


def interval(values, digits=1):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def by_range(pred, y, valid):
    """RMSE and bias per range of reference biomass, and the share of pixels in each range."""
    yy, e = y[valid], (pred - y)[valid]
    group = pd.cut(yy, RANGES, labels=RANGE_NAMES)
    err = pd.Series(e).groupby(group, observed=False)
    return pd.DataFrame({"share of pixels (%)": err.size() / len(e) * 100,
                         "RMSE": err.apply(lambda x: np.sqrt(np.mean(x ** 2))), "bias": err.mean()})


def load_model(name, runs="runs", cache="cache", split="test"):
    """A trained network with the tiles it expects, in evaluation mode."""
    r = load_result(name, runs)
    c = r["config"]
    drop = [b for g, bands in GROUPS.items() if g.split(" (")[0] in c["drop"] for b in bands]
    tiles = Tiles(split, c["sensors"], cache, c["clp"], drop)
    model = build(c["model"].replace("-imagenet", ""), tiles.x.shape[1], tiles.n_s1, c["base"], c["depth"])
    model.load_state_dict(torch.load(Path(runs) / name / "best.pt", map_location="cpu"))
    return model.eval(), tiles


def permutation_importance(model, tiles, groups=GROUPS, repeats=5, seed=0):
    """Increase of RMSE when one band group is swapped between tiles.

    Each tile receives the group's channels of another tile, so the group keeps realistic spatial
    patterns and values but loses its link with the reference. Masks are left in place.
    Returns a table with one row per group and repeat: RMSE, and squared error per tile.
    """
    rng = np.random.default_rng(seed)
    y, valid = tiles.y.nan_to_num(0).double().numpy(), tiles.valid.numpy()
    base = predict(model, tiles, "cpu").double().numpy()
    rows = [{"group": "none", "repeat": 0, "sse": tile_errors(base, y, valid)[0]}]
    original = tiles.x
    for group, bands in groups.items():
        channels = [tiles.position[b] for b in bands if b in tiles.position]
        if not channels:
            continue
        for k in range(repeats):
            order = rng.permutation(len(tiles))
            while np.any(order == np.arange(len(tiles))):                 # no tile keeps its own values
                order = rng.permutation(len(tiles))
            x = original.clone()
            x[:, channels] = original[order][:, channels]
            tiles.x = x
            pred = predict(model, tiles, "cpu").double().numpy()
            rows.append({"group": group, "repeat": k, "sse": tile_errors(pred, y, valid)[0]})
    tiles.x = original
    n_pixels = valid.sum((1, 2))
    table = pd.DataFrame(rows)
    table["RMSE"] = [np.sqrt(s.sum() / n_pixels.sum()) for s in table.sse]
    return table, n_pixels


def integrated_gradients(model, x, valid, baseline=None, steps=64, chunk=8):
    """Integrated gradients of the mean predicted biomass of one tile, per input channel and pixel.

    The baseline input defaults to all zeros, i.e. the training mean of every band with all masks off.
    The straight path from it to x is sampled at `steps` midpoints, `chunk` at a time. Returns an array
    (channels, 256, 256) in Mg/ha that sums approximately to f(x) - f(baseline), f being the tile's
    mean prediction.
    """
    x = x.float()
    baseline = torch.zeros_like(x) if baseline is None else baseline.float()
    total = torch.zeros_like(x)
    for alphas in ((torch.arange(steps) + 0.5) / steps).split(chunk):
        path = (baseline + alphas[:, None, None, None] * (x - baseline)[None]).requires_grad_(True)
        out = model(path)[:, valid].mean(1).sum() * SCALE
        total += torch.autograd.grad(out, path)[0].sum(0)
    return ((x - baseline) * total / steps).numpy()


def tile_mean_prediction(model, x, valid):
    """f in integrated_gradients: the mean prediction over the scored pixels of one tile, in Mg/ha."""
    with torch.no_grad():
        return (model(x.float()[None])[0][valid].mean() * SCALE).item()
