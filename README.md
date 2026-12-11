# IPEO_biomass_gr19

Above-ground forest biomass per 10 m pixel from Sentinel-1 radar and Sentinel-2 optical images, with a Random Forest and U-Nets in PyTorch. EPFL ENV-540 (Image Processing for Earth Observation), project 2, group 19.

The data are a subset of BioMassters (Nascetti et al., NeurIPS 2023): 240 training and 60 test tiles of 256 × 256 pixels in Finland, one date each, with a LiDAR-based biomass map as reference.

## Contents

| Path | What it is |
|---|---|
| `project.ipynb` | Classical part: data checks, the fixed split, Random Forest, linear regression and PLS on S1, S2 and S1 + S2, band groups, test evaluation and maps |
| `deep_learning.ipynb` | Deep learning part: every table and figure for the U-Nets, read from the saved runs |
| `biomass/data.py` | Reads the tiles with the notebook's missing-data rules, normalises them and caches them in `cache/` |
| `biomass/models.py` | U-Net, mid- and late-fusion U-Nets, and a U-Net decoder on a ResNet-18 encoder |
| `biomass/train.py` | Trains one network and saves everything about it in `runs/<name>/` |
| `biomass/experiments.py` | The list of all runs, and a runner that trains those not done yet |
| `biomass/baseline.py` | Re-creates the notebook's Random Forests and the training mean, scored on the same pixels as the networks |
| `biomass/benchmark.py` | Compute cost of every network on an idle machine |
| `biomass/evaluate.py` | Scores, tile-bootstrap intervals, band-group swapping and Integrated Gradients |
| `scripts/slurm_array.run` | Runs the list of networks as a job array on the SCITAS GPU cluster |
| `split.csv` | The fixed split: 204 training, 36 validation and 60 test tiles |

## Setup

Python 3.10 or newer (tested with 3.13 on a laptop and 3.10 on SCITAS izar).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the two dataset folders in the repository root: `AGB_training_set/` and `AGB_test_set/`, each with its `metadata.csv` and one folder per tile.

## Running

Every command runs from the repository root.

1. **Classical part:** run `project.ipynb` from top to bottom (about 25 minutes on a laptop CPU). It writes `split.csv` if it is missing.
2. **Deep learning part:**

   ```bash
   python -m biomass.data              # normalise and cache the tiles (about 3 minutes, 0.7 GB in cache/)
   python -m biomass.baseline          # Random Forests and training mean on the same pixels (about 15 minutes)
   python -m biomass.experiments list  # the 42 registered networks
   python -m biomass.experiments run   # train every network not trained yet (runs/)
   python -m biomass.benchmark         # compute cost on an otherwise idle machine (runs/benchmark.csv)
   ```

   Then run `deep_learning.ipynb` from top to bottom (about 6 minutes on a laptop CPU). It trains nothing: it reads `runs/`.

On a laptop CPU one U-Net takes about half an hour, so the whole list takes about a day. `python -m biomass.experiments run --match unet_S1S2` trains a subset, and every run can be started on its own:

```bash
python -m biomass.train --name unet_S1S2_s0 --model unet --sensors S1+S2 --base 16 --epochs 100 --seed 0
```

`python -m biomass.train --help` lists every option.

**On SCITAS izar** (GPU): `scripts/slurm_array.run` starts with the one-time setup (modules, environment, cache). Then, from the repository root,

```bash
mkdir -p logs
sbatch --array=0-$(( $(python -m biomass.experiments list | wc -l) - 1 ))%8 scripts/slurm_array.run
```

trains one run of the list per array task, 8 at a time, on one V100 each (about 2 minutes per U-Net). Finished runs are skipped, so the same command fills in missing ones. The ImageNet-pretrained runs need the weights downloaded once beforehand, on the login node:

```bash
python -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')"
```

Without them the runner skips those runs.

## Results

RMSE in Mg/ha on the 3,861,538 scored pixels of the 60 test tiles: pixels with ascending S1, S2 and a reference. Networks: mean ± standard deviation over 3 seeds. Intervals: 95%, from 4,000 resamples of whole test tiles.

| Model | Inputs | Test RMSE | 95% interval |
|---|---|---|---|
| Training mean (M0) | none | 69.65 | [65.3, 74.1] |
| Random Forest | S1 | 51.71 | [47.5, 55.9] |
| Random Forest | S2 | 44.52 | [41.3, 47.6] |
| Random Forest | S1 + S2 | 41.97 | [38.8, 45.2] |
| U-Net | S1 | 47.69 ± 0.10 | [43.8, 51.5] |
| U-Net | S2 | 43.03 ± 1.08 | [39.7, 46.2] |
| U-Net, bands stacked | S1 + S2 | 40.76 ± 0.68 | [37.7, 43.8] |
| U-Net, mid fusion (one encoder per sensor) | S1 + S2 | **39.36 ± 0.09** | [36.4, 42.3] |
| U-Net, late fusion (one U-Net per sensor) | S1 + S2 | 40.54 ± 0.21 | [37.5, 43.6] |
| U-Net decoder on a ResNet-18 encoder | S1 + S2 | 40.47 ± 0.19 | [37.4, 43.6] |
| Same, encoder pretrained on ImageNet | S1 + S2 | 40.15 ± 0.05 | [37.1, 43.2] |
| U-Net, Huber loss | S1 + S2 | 41.14 ± 0.47 | [38.0, 44.3] |

- **Ensemble.** Averaging the maps of the three mid-fusion seeds gives 38.73.
- **Notebooks.**
  - `project.ipynb` covers the classical models.
  - `deep_learning.ipynb` covers paired differences between models, errors per biomass range, maps, clouds, compute cost, and which band groups the U-Net uses and needs.
- **Saved outputs.** Both notebooks are saved with their outputs. `cache/` and `runs/` are not in the repository (about 1 GB); the commands above re-create them.
