"""Compute cost of every model, measured on an otherwise idle machine.

Training times logged during the runs depend on whatever else the machine was doing, so the cost
table uses this benchmark instead: parameters, GFLOPs per tile, seconds per training step (batch 8,
forward, backward and update) and seconds to map one tile. A laptop slows down as it heats up, so the
models are timed in turns over several rounds, and each time is the median over all rounds.
Example:  python -m biomass.benchmark --out runs/benchmark.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from .models import build

SETTINGS = {  # name -> (model, input channels, S1 channels)
    "unet_S1": ("unet", 5, 5), "unet_S2": ("unet", 11, 0), "unet_S1S2": ("unet", 16, 5),
    "mid_S1S2": ("mid", 16, 5), "late_S1S2": ("late", 16, 5), "resnet18_S1S2": ("resnet18", 16, 5),
}


def timed(fn, repeats):
    fn()                                                          # warm-up
    times = []
    for _ in range(repeats):
        tic = time.perf_counter()
        fn()
        times.append(time.perf_counter() - tic)
    return float(np.median(times))


def setup(model_name, c_in, n_s1, base=16, batch=8):
    """The model, its FLOPs, and the two functions to time: one training step and mapping one tile."""
    torch.manual_seed(0)
    model = build(model_name, c_in, n_s1, base)
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        model.eval()(torch.zeros(1, c_in, 256, 256))
    x, y, one = torch.randn(batch, c_in, 256, 256), torch.rand(batch, 256, 256), torch.randn(1, c_in, 256, 256)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def step():
        model.train()
        loss = (model(x) - y).pow(2).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()

    def map_tile():
        model.eval()
        with torch.no_grad():
            model(one)

    info = {"parameters": sum(p.numel() for p in model.parameters()), "GFLOPs per tile": counter.get_total_flops() / 1e9}
    return info, step, map_tile


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/benchmark.csv")
    p.add_argument("--threads", type=int, default=0, help="CPU threads, 0 for the default")
    p.add_argument("--repeats", type=int, default=5, help="timings per model and round")
    p.add_argument("--rounds", type=int, default=4, help="rounds over all models")
    p.add_argument("--only", default="", help="only settings whose name contains this text")
    a = p.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    chosen = {name: setup(*spec) for name, spec in SETTINGS.items() if a.only in name}
    steps, maps = {name: [] for name in chosen}, {name: [] for name in chosen}
    for _ in range(a.rounds):
        for name, (_, step, map_tile) in chosen.items():
            steps[name].append(timed(step, a.repeats))
            maps[name].append(timed(map_tile, a.repeats))
    rows = {name: {**info, "seconds per training step": float(np.median(steps[name])),
                   "seconds to map a tile": float(np.median(maps[name]))} for name, (info, _, _) in chosen.items()}
    for name, row in rows.items():
        print(name, {k: round(v, 3) for k, v in row.items()}, flush=True)
    table = pd.DataFrame(rows).T
    table["threads"] = torch.get_num_threads()
    table.to_csv(a.out)


if __name__ == "__main__":
    main()
