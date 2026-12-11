"""Train one model on the training tiles, select its epoch on the validation tiles, and score it.

Example:  python -m biomass.train --name s1s2_unet_seed0 --sensors S1+S2 --model unet --seed 0
Everything about a run is written to runs/<name>/: settings, learning curve, weights, predictions, scores.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from .data import GROUPS, Tiles
from .models import build

SCALE = 100.0   # the network predicts biomass / 100, so that its targets are of order 1


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--sensors", default="S1+S2", choices=["S1", "S2", "S1+S2"])
    p.add_argument("--model", default="unet", choices=["unet", "mid", "late", "resnet18", "resnet18-imagenet"])
    p.add_argument("--base", type=int, default=32, help="channels of the first U-Net level")
    p.add_argument("--depth", type=int, default=4, help="number of poolings in the U-Net")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay")
    p.add_argument("--warmup", type=int, default=3, help="epochs of linear learning-rate warm-up")
    p.add_argument("--loss", default="mse", choices=["mse", "huber"])
    p.add_argument("--delta", type=float, default=50.0, help="Huber threshold in Mg/ha")
    p.add_argument("--clip", type=float, default=500.0, help="training targets are clipped at this value")
    p.add_argument("--no-augment", action="store_true", help="turn off random flips and 90-degree rotations")
    p.add_argument("--clp", action="store_true", help="add the S2 cloud probability as an input")
    p.add_argument("--drop", action="append", default=[], choices=[g.split(" (")[0] for g in GROUPS],
                   help="band group to leave out; repeat for several")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="cache")
    p.add_argument("--out", default="runs")
    p.add_argument("--threads", type=int, default=0, help="CPU threads, 0 for the default")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def dihedral(t, k, flip):
    """One of the 8 rotations and reflections of the last two axes."""
    t = torch.rot90(t, k, dims=(-2, -1))
    return torch.flip(t, dims=(-1,)) if flip else t


def masked_loss(pred, y, valid, kind, delta):
    if kind == "mse":
        return F.mse_loss(pred[valid], y[valid])
    return F.huber_loss(pred[valid], y[valid], delta=delta / SCALE)


@torch.no_grad()
def predict(model, tiles, device, batch=8):
    """Biomass in Mg/ha for every pixel of every tile, negative values set to 0."""
    model.eval()
    out = [model(tiles.x[i:i + batch].to(device).float()).float().cpu() for i in range(0, len(tiles), batch)]
    return (torch.cat(out) * SCALE).clamp(min=0)


def scores(pred, tiles):
    """Pooled scores over the scored pixels, plus squared error and pixel count per tile."""
    v = tiles.valid
    err = (pred - tiles.y).double()
    e, y = err[v], tiles.y[v].double()
    sse = torch.where(v, err, 0) ** 2
    return dict(rmse=e.pow(2).mean().sqrt().item(), mae=e.abs().mean().item(), bias=e.mean().item(),
                r2=1 - (e.pow(2).sum() / (y - y.mean()).pow(2).sum()).item(),
                tile_sse=sse.sum((1, 2)).tolist(), tile_n=v.sum((1, 2)).tolist())


def main(argv=None):
    args = parse(argv)
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)

    drop = [b for g, bands in GROUPS.items() if g.split(" (")[0] in args.drop for b in bands]
    data = {s: Tiles(s, args.sensors, args.cache, args.clp, drop) for s in ("train", "val", "test")}
    train = data["train"]
    model = build(args.model, train.x.shape[1], train.n_s1, args.base, args.depth).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    with FlopCounterMode(display=False) as counter:
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, train.x.shape[1], 256, 256, device=device))
    gflops = counter.get_total_flops() / 1e9

    steps = math.ceil(len(train) / args.batch)
    total, warm = args.epochs * steps, args.warmup * steps
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
    rng = torch.Generator().manual_seed(args.seed)
    target = (train.y.clamp(max=args.clip) / SCALE).nan_to_num(0)

    log, best, best_rmse = [], None, float("inf")
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tic, losses = time.perf_counter(), []
        order = torch.randperm(len(train), generator=rng)
        for i in range(0, len(train), args.batch):
            idx = order[i:i + args.batch]
            x, y, v = train.x[idx].float(), target[idx], train.valid[idx]
            if not args.no_augment:
                ks = torch.randint(0, 4, (len(idx),), generator=rng).tolist()
                flips = torch.randint(0, 2, (len(idx),), generator=rng).tolist()
                x = torch.stack([dihedral(a, k, f) for a, k, f in zip(x, ks, flips)])
                y = torch.stack([dihedral(a, k, f) for a, k, f in zip(y, ks, flips)])
                v = torch.stack([dihedral(a, k, f) for a, k, f in zip(v, ks, flips)])
            x, y, v = x.to(device), y.to(device), v.to(device)
            loss = masked_loss(model(x), y, v, args.loss, args.delta)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            losses.append(loss.item())
        train_time = time.perf_counter() - tic
        val_rmse = scores(predict(model, data["val"], device), data["val"])["rmse"]
        if val_rmse < best_rmse:
            best_rmse, best_epoch, best = val_rmse, epoch, copy.deepcopy(model.state_dict())
        log.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_rmse=val_rmse,
                        lr=schedule.get_last_lr()[0], epoch_seconds=train_time))
        print(f"{args.name} epoch {epoch:3d}  loss {log[-1]['train_loss']:.4f}  val RMSE {val_rmse:6.2f}"
              f"  best {best_rmse:6.2f} ({best_epoch})  {train_time:5.1f} s", flush=True)
    fit_seconds = time.perf_counter() - start

    model.load_state_dict(best)
    torch.save(best, out / "best.pt")
    pd.DataFrame(log).to_csv(out / "log.csv", index=False)
    result = dict(config=vars(args), channels=train.channels, params=n_params, gflops_per_tile=gflops,
                  device=str(device), fit_seconds=fit_seconds, best_epoch=best_epoch,
                  seconds_per_epoch=float(np.mean([r["epoch_seconds"] for r in log])))
    for split, tiles in data.items():
        tic = time.perf_counter()
        pred = predict(model, tiles, device, batch=1)
        result[f"{split}_seconds_per_tile"] = (time.perf_counter() - tic) / len(tiles)
        result[split] = scores(pred, tiles)
        if split != "train":
            np.save(out / f"{split}_pred.npy", pred.numpy().astype(np.float16))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(f"{args.name}: train {result['train']['rmse']:.2f}  val {result['val']['rmse']:.2f}  "
          f"test {result['test']['rmse']:.2f}  (epoch {best_epoch}, {fit_seconds / 60:.1f} min)")


if __name__ == "__main__":
    main()
