"""The registered experiments, and a runner that trains those not done yet.

    python -m biomass.experiments list                 show every run and whether it is done
    python -m biomass.experiments run                  train every missing run, in order
    python -m biomass.experiments run --match mid_     only runs whose name contains "mid_"
    python -m biomass.experiments run --index 3        only run number 3 (for a SLURM job array)

Runs are ordered by priority: first one seed of every setting, then two more seeds of the main
settings, then two more seeds of the band-group runs, and last the ImageNet-pretrained encoder.
The pretrained runs are skipped until the ImageNet weights are downloaded, once, with
    python -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')"
"""
import argparse
import subprocess
import sys
from pathlib import Path

import torch
import torchvision

COMMON = ["--epochs", "100", "--base", "16"]
GROUP_KEYS = ["VV", "VH", "Visible", "Red-edge", "NIR", "SWIR"]
MAIN = {  # setting -> training arguments
    "unet_S1": ["--model", "unet", "--sensors", "S1"],
    "unet_S2": ["--model", "unet", "--sensors", "S2"],
    "unet_S1S2": ["--model", "unet", "--sensors", "S1+S2"],
    "mid_S1S2": ["--model", "mid", "--sensors", "S1+S2"],
    "late_S1S2": ["--model", "late", "--sensors", "S1+S2"],
    "resnet18_S1S2": ["--model", "resnet18", "--sensors", "S1+S2"],
    "unet_S1S2_huber": ["--model", "unet", "--sensors", "S1+S2", "--loss", "huber"],
}
GROUPS = {f"unet_S1S2_no-{g}": ["--model", "unet", "--sensors", "S1+S2", "--drop", g] for g in GROUP_KEYS}
PRETRAINED = {"resnet18-imagenet_S1S2": ["--model", "resnet18-imagenet", "--sensors", "S1+S2"]}


def registry():
    """Run name -> training arguments, most important first."""
    order = [(MAIN | GROUPS, [0]), (MAIN, [1, 2]), (GROUPS, [1, 2]), (PRETRAINED, [0, 1, 2])]
    runs = {}
    for settings, seeds in order:
        for seed in seeds:
            for setting, args in settings.items():
                name = f"{setting}_s{seed}"
                runs[name] = ["--name", name, *COMMON, *args, "--seed", str(seed)]
    return runs


def imagenet_ready():
    """Whether the ImageNet ResNet-18 weights are already in the local torch cache."""
    url = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.url
    return (Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]).exists()


def done(name, out="runs"):
    return (Path(out) / name / "result.json").exists()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["list", "run"])
    p.add_argument("--match", default="", help="only runs whose name contains this text")
    p.add_argument("--index", type=int, help="only the run with this number")
    p.add_argument("--out", default="runs")
    a, extra = p.parse_known_args(argv)  # options not listed here are passed on to biomass.train
    chosen = [(i, n, r) for i, (n, r) in enumerate(registry().items())
              if a.match in n and (a.index is None or i == a.index)]
    for i, name, args in chosen:
        if a.action == "list":
            print(f"{i:3d}  {'done' if done(name, a.out) else '    '}  {name}")
        elif done(name, a.out):
            continue
        elif "imagenet" in name and not imagenet_ready():
            print(f"=== run {i}: {name} skipped, the ImageNet weights are not downloaded", flush=True)
        else:
            print(f"=== run {i}: {name}", flush=True)
            code = subprocess.run([sys.executable, "-m", "biomass.train", *args, "--out", a.out, *extra]).returncode
            if code:
                print(f"=== run {i}: {name} failed with exit code {code}", flush=True)


if __name__ == "__main__":
    main()
