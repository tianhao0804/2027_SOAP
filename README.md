# SOAP-guided fine-tuning for disordered pyrochlores

Code, data and models for **Efficient modeling of ultra-complex structurally disordered materials via machine learning interatomic potentials (MLIPs)** by Tianhao Li and coauthors.

The repository contains the 504 ordered crystals selected by SOAP distance, the DFT evaluation configurations, ten fine-tuned CHGNet models and the ML-EFA database of 544 pyrochlore oxyiodides A₂Tc₂O₆I. EFA (entropy forming ability) is the inverse of the degeneracy-weighted standard deviation of configurational energies.

## Quick start

Run from the repository root with Python 3.11 or 3.12. The two examples need only NumPy.

```bash
python -m pip install numpy
python -m examples.selection       # reproduces the 504 selected IDs in order
python -m examples.calculate_efa   # ML-EFA of (CaCoMnV)2Tc2O6I and its subsampling convergence
```

For prediction and training install the full environment. Training used the CHGNet 0.4.0 package with pretrained weights 0.3.0.

```bash
python -m pip install -r requirements.txt
python -m src.predict --seed 6 --set A                       # validation MAE of one model
python -m src.predict --seed all --structure POSCAR          # energies of a new geometry, eV/atom
python -m src.finetune --smoke                               # two-epoch test run
python -m src.finetune --device cuda --seed 0                # full run, output in runs/seed_0/
```

Only the validation set A is used to choose the training size and the checkpoint (lowest energy MAE among epochs 10, 20, …, 200). Retrained models can differ slightly with hardware and software versions.

## Contents

| Path | Contents |
|---|---|
| `models/seed_0.pth` … `seed_9.pth` | Fine-tuned CHGNet state dictionaries. `manifest.csv` gives the selected epoch and the validation MAE (meV/atom) of each file. |
| `data/training/pool.tsv.gz` | Candidate ordered crystals from the CHAOS binary and ternary pools (AFLOW LIB2 and LIB3). `dmin` is the minimum SOAP distance to set A; `eligible` marks entries that pass the quality checks. |
| `data/training/thresholds.csv` | Distance cutoffs and the resulting training sizes. The N = 504 model uses 759.7931 (select eligible rows with `dmin` strictly below the cutoff). |
| `data/training/structures.jsonl.gz`, `ids.txt` | The 504 training structures in selection order. |
| `data/training/config.json` | Fine-tuning settings. |
| `data/evaluation/structures.jsonl.gz` | DFT pyrochlore configurations: A = validation (293 configurations, 64 compositions), B = new configurations of known compositions (212), C = unseen compositions (242), E = inverted site arrangement (544 configurations, 11 compositions). |
| `data/database/pyrochlores_544.csv` | ML-EFA database. `composition` lists the four equimolar A-site cations, `EFA` and `EFA_sd` are the mean and standard deviation over the ten models (`EFA_0`–`EFA_9`), `n_tiles` and `sumDG` give the number of tiles and their total degeneracy, `d_r`, `d_chi`, `d_VEC`, `d_mass` and `rA_rB` are the composition descriptors and `top10` flags the highest ML-EFA decile. |
| `data/example/pyrochlore.csv.gz` | All 6,536 tiles of (CaCoMnV)₂Tc₂O₆I with degeneracy `DG` and the energies of the ten models. |

Energies are in eV/atom and EFA in (eV/atom)⁻¹. Each JSONL record holds the database identifier, lattice vectors (Å), species, fractional coordinates, energy per atom, forces (eV/Å), stress (kbar, VASP sign convention) and magnetic moments. SOAP descriptors use DScribe with periodic boundaries, a 6 Å cutoff, n_max = l_max = 6 and inner averaging (`src/soap_selection.py`).

## Using the models

```python
from pymatgen.core import Structure
from src.data import MODELS
from src.predict import energies, load_model

model = load_model(MODELS / "seed_6.pth")
energy = energies(model, [Structure.from_file("POSCAR")])[0]  # eV/atom
```

Database energies are single points on structures relaxed with pretrained CHGNet 0.3.0 (FIRE, variable cell, force tolerance 0.1 eV/Å, at most 500 steps). For the ensemble ML-EFA compute EFA separately for each model on a common tile list and average the ten values (`src/efa.py`). The models were tested only on pyrochlores in the chemical space of the paper.

## License

The code is released under the [MIT license](LICENSE). The pretrained model is provided by [CHGNet](https://github.com/CederGroupHub/chgnet) under its own terms.
