"""Predictions of the classical baselines of project.ipynb, saved like the deep learning runs.

Re-creates the final Random Forests of the notebook (S1, S2, S1 + S2; bands, indices and window
statistics at 5, 15 and 41 pixels; up to 4,000 training pixels per tile) and the training mean (M0),
with the same samples and seeds, so that every model is scored on exactly the same pixels.
Scores all training, validation and test tiles; maps are saved for validation and test.
Example:  python -m biomass.baseline
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .data import FOLDERS, local_mean_std, read_tile

WINDOWS = (5, 15, 41)
SENSORS = {"S1": [0, 1, 2, 3], "S2": list(range(4, 14)), "S1+S2": list(range(14))}
INDICES = {"NDVI": (10, 6), "NDRE": (11, 7), "NDMI": (10, 12), "NBR": (10, 13)}
RATIOS = {"ASC VH-VV": (1, 0), "DSC VH-VV": (3, 2)}
RF = dict(n_estimators=100, min_samples_leaf=20, max_samples=0.3, n_jobs=-1, random_state=67, max_features=1 / 3)


def nd(a, b):
    return (a - b) / (a + b + 1e-8)


def tile_stack(img):
    stack = {"raw": img.reshape(-1, 14)}
    for w in WINDOWS:
        mean, std = local_mean_std(img, w)
        stack[f"mean{w}"], stack[f"std{w}"] = mean.reshape(-1, 14), std.reshape(-1, 14)
    return stack


def features(stack, bands):
    raw = stack["raw"]
    cols = [raw[:, bands]]
    for a, b in INDICES.values():
        if a in bands and b in bands:
            cols.append(nd(raw[:, a], raw[:, b])[:, None])
    for a, b in RATIOS.values():
        if a in bands and b in bands:
            cols.append((raw[:, a] - raw[:, b])[:, None])
    for w in WINDOWS:
        cols += [stack[f"mean{w}"][:, bands], stack[f"std{w}"][:, bands]]
    return np.concatenate(cols, axis=1)


def tiles_of(root, split, name):
    folder = Path(root) / FOLDERS[name]
    meta = pd.read_csv(folder / "metadata.csv")
    return folder, meta[meta.chip_id.map(split) == name].reset_index(drop=True)


def sample(folder, meta, n_pixels, seed):
    rng = np.random.default_rng(seed)
    parts, ref = [], []
    for row in meta.itertuples():
        img, agb, valid = read_tile(folder, row)
        k = rng.permutation(np.flatnonzero(valid))[:n_pixels]
        parts.append({name: a[k].astype(np.float32) for name, a in tile_stack(img[..., :14]).items()})
        ref.append(agb.reshape(-1)[k])
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}, np.concatenate(ref)


def scores(pred, y, valid):
    err = np.where(valid, pred - y, np.nan)
    e, yy = err[valid], y[valid]
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)),
                r2=float(1 - np.sum(e ** 2) / np.sum((yy - yy.mean()) ** 2)),
                tile_sse=np.nansum(err ** 2, axis=(1, 2)).tolist(), tile_n=valid.sum((1, 2)).tolist())


def main(root=".", out="runs"):
    split = pd.read_csv(Path(root) / "split.csv").set_index("chip_id").split
    train_folder, train_meta = tiles_of(root, split, "train")
    _, y_1000 = sample(train_folder, train_meta, 1000, seed=67)       # the notebook's M0 uses this sample
    stack, y = sample(train_folder, train_meta, 4000, seed=67)
    forests = {}
    for sensor, bands in SENSORS.items():
        start = time.perf_counter()
        forests[sensor] = RandomForestRegressor(**RF).fit(features(stack, bands), y)
        forests[sensor].fit_seconds = time.perf_counter() - start
        print(f"Random Forest {sensor}: trained in {forests[sensor].fit_seconds:.0f} s", flush=True)

    for name in ("train", "val", "test"):
        folder, meta = tiles_of(root, split, name)
        n = len(meta)
        ref, valid = np.zeros((n, 256, 256)), np.zeros((n, 256, 256), bool)
        maps = {s: np.zeros((n, 256, 256), np.float32) for s in forests}
        seconds = dict.fromkeys(forests, 0.0)
        for j, row in enumerate(meta.itertuples()):
            img, agb, ok = read_tile(folder, row)
            ref[j], valid[j] = np.nan_to_num(agb), ok
            start = time.perf_counter()
            tile = {k: a[ok.ravel()] for k, a in tile_stack(img[..., :14]).items()}
            window_seconds = time.perf_counter() - start
            for s, forest in forests.items():
                start = time.perf_counter()
                maps[s][j][ok] = forest.predict(features(tile, SENSORS[s]))
                seconds[s] += time.perf_counter() - start + window_seconds
        runs = {f"rf_{s.replace('+', '')}": (maps[s], seconds[s] / n, forests[s].fit_seconds) for s in forests}
        runs["mean_m0"] = (np.full((n, 256, 256), y_1000.mean(), np.float32), 0.0, 0.0)
        for run, (pred, per_tile, fit_seconds) in runs.items():
            path = Path(out) / run
            path.mkdir(parents=True, exist_ok=True)
            if name != "train":                                       # training maps are not kept
                np.save(path / f"{name}_pred.npy", np.where(valid, pred, 0).astype(np.float32))
            result_file = path / "result.json"
            result = json.loads(result_file.read_text()) if result_file.exists() else {}
            result.update({name: scores(pred, ref, valid), f"{name}_seconds_per_tile": per_tile,
                           "fit_seconds": fit_seconds, "config": {"name": run, "model": run}})
            result_file.write_text(json.dumps(result, indent=1))
            print(f"{run} {name} RMSE {result[name]['rmse']:.2f}")


if __name__ == "__main__":
    main()
