# Signed Functional Connectivity Graphs for Alzheimer's Classification

Gauri Saraf and Gunn Madan · Graph Machine Learning, Fall 2026 (Dr. Esra Akbas)

Does splitting brain connections by **sign and strength** help a graph neural network tell Alzheimer's disease (AD) apart from normal controls (NC)?

Each brain region is a node and each correlation between two regions is an edge. We compare three graph representations of the same connectivity matrix:

| Representation | Graphs |
|---|---|
| Regular | all correlations |
| Two graphs | positive, negative |
| Four graphs | high positive, low positive, high negative, low negative |

Each graph goes through its own GNN branch (GIN by default, GCN as a check). The branch outputs are mean-pooled, concatenated and classified.

---

## Contents

1. [Quick start](#quick-start)
2. [Data](#data)
3. [Running the code](#running-the-code)
4. [Reproducing the results](#reproducing-the-results)
5. [Using your own dataset](#using-your-own-dataset)
6. [Results](#results)
7. [Project structure](#project-structure)
8. [References](#references)

---

## Quick start

Works on macOS, Windows and Linux with Python 3.10 or newer. Everything runs on a normal laptop CPU, no GPU needed.

```bash
git clone --recurse-submodules https://github.com/katthegreat/Alzheimers-GNN.git
cd Alzheimers-GNN

python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python src/train.py                    # four graphs, GIN, about 1 to 2 minutes
```

The scripts find the project folder themselves, so they can be run from any directory.

---

## Data

**No data is stored in this repository.** ADNI and OASIS-3 do not allow redistribution, so `data/`, `results/` and `figures/` stay on your own computer and are ignored by git.

### MNMI_AD (used for all experiments)

[MNMI_AD](https://github.com/Guoshi-Li/MNMI_AD) provides 46 × 46 functional connectivity matrices computed from ADNI resting-state fMRI: 48 AD, 48 NC and 48 MCI subjects. We classify AD vs NC (96 subjects). MCI is only used as unlabeled data in one pretraining experiment.

It is linked as a git submodule and downloads into `data/raw/MNMI_AD` when you clone with `--recurse-submodules`. If the folder is empty:

```bash
git submodule update --init --recursive
```

| File | Used for |
|---|---|
| `DATA/FC/FC_AD*.mat`, `FC_NC*.mat` | connectivity matrices (AD = 1, NC = 0) |
| `DATA/FC/FC_MCI*.mat` | unlabeled pretraining data (optional) |
| `SUBJECT/MNMI_SUBJECT_INFO.xlsx` | age, sex and MMSE |

`FC_AD1.mat` is the first AD row of the spreadsheet, `FC_AD2.mat` the second, and so on (same for NC). This was checked against the MMSE scores in `ANALYSIS/MMSE_SCORE.mat`.

### OASIS-3

OASIS-3 only releases resting-state fMRI as raw scans, with no connectivity matrices, so it is not used for training. `src/inspect_data.py` lists candidate fMRI scans from the OASIS-3 metadata. Access requires your own approval from the dataset provider.

---

## Running the code

Check the data and the graphs:

```bash
python src/load_dataset.py         # 96 subjects, 48 AD / 48 NC
python src/validate_graphs.py      # symmetry, value range, empty graphs, edge counts
python src/build_graphs.py         # the three representations for one subject
python src/gnn_model.py            # model sizes for every encoder and representation
```

Train and evaluate (5-fold cross-validation, repeated 3 times):

```bash
python src/train.py --representation four_graphs --encoder gin
```

| Option | Values | Default |
|---|---|---|
| `--representation` | `regular`, `two_graphs`, `four_graphs` | `four_graphs` |
| `--encoder` | `gin`, `gcn`, `gine` | `gin` |
| `--cutoff` | `median`, `fixed` (\|r\| = 0.5) | `median` |
| `--layers` | number of GNN layers | `2` |
| `--hidden` | hidden size | `32` |
| `--node_features` | `identity`, `profile`, `split_profile` | `identity` |
| `--shared_encoder` | one branch shared by all graphs | off |
| `--pretrain_epochs` | contrastive pretraining epochs (GraphCL style) | `0` |
| `--pretrain_with_mci` | add MCI subjects to pretraining | off |
| `--repeats` | cross-validation repeats | `3` |
| `--data_dir`, `--labels` | use another dataset (see below) | MNMI_AD |

Each run prints accuracy, precision, recall, F1 and AUC (mean ± standard deviation over the test folds) and saves fold scores and per-subject predictions to `results/`.

**Median cutoff.** The proposal split at |r| = 0.5, but that left the high negative graph empty for 36 of 96 subjects. The default cutoff is now the median positive and median negative correlation of the training subjects in each fold (about r > 0.385 and r < -0.136), so test subjects never influence it.

---

## Reproducing the results

```bash
python src/experiments.py                # everything, about 1.5 to 2 hours on a laptop
python src/experiments.py main cutoff    # or only some groups
```

| Group | What it runs |
|---|---|
| `main` | 3 representations × GIN and GCN |
| `cutoff` | four graphs with the fixed 0.5 cutoff |
| `size` | regular models with about as many parameters as the four-graph models |
| `depth` | 1 and 3 GNN layers |
| `shared` | one encoder shared by all graphs |
| `features` | connection-profile node features |
| `split_features` | each branch only gets its part of the connection profile |
| `pretrain` | contrastive pretraining |
| `pretrain_mci` | pretraining with the MCI subjects added |
| `repeats10` | `main` with 10 repeats (50 test folds) |

Then:

```bash
python src/visuals.py                                   # figures and tables
python src/stats.py --all-main --suffix _repeats10      # significance tests
python src/demographics.py four_graphs_gin_median_repeats10
```

- `visuals.py` saves to `~/Downloads/poster_figures` (change with `--out <folder>`).
- `stats.py` compares runs fold by fold with the Wilcoxon test, the paired t-test and the corrected resampled t-test (Nadeau and Bengio). All runs share the same seeds, so their folds line up.
- `demographics.py` checks age and sex balance and breaks results down by sex and age group.

Long runs on a Mac: put `caffeinate -i` in front of the command so the laptop does not sleep.

Results can differ by about 1 to 2% between machines because of floating point differences between PyTorch builds.

---

## Using your own dataset

Any set of square connectivity matrices works, of any size.

1. Put one matrix per subject in a folder as `.mat`, `.npy`, `.csv` or `.txt`.
2. Add a `labels.csv` with one row per subject (1 = patient, 0 = control):

```
file,label
sub001.npy,1
sub002.npy,0
```

3. Run with `--labels` (and `--data_dir` if the matrices are in a different folder from the labels file):

```bash
python src/train.py --labels path/to/labels.csv
python src/experiments.py main -- --labels path/to/labels.csv
```

The number of brain regions, the cutoffs and the model input size are all taken from the data. Result files get the labels file name as a prefix, so they never overwrite the MNMI_AD results.

---

## Results

AD vs NC, 96 subjects, median cutoff, 5-fold cross-validation × 3 repeats:

| Representation | GIN accuracy | GIN AUC | GCN accuracy | GCN AUC |
|---|---|---|---|---|
| Regular | 48.9% | 0.50 | 53.8% | 0.85 |
| Two graphs | 63.9% | 0.67 | 68.8% | 0.80 |
| Four graphs | **68.7%** | **0.73** | **75.3%** | 0.83 |

- Four graphs beat the regular graph significantly with both encoders (corrected t-test, 10 repeats). Four vs two graphs is higher on average but not significant.
- With one shared encoder (8,866 parameters vs 5,794 for regular), four graphs reach 72.6% with GIN, so the gain is not just model size.
- The pattern holds with 1, 2 and 3 GNN layers. Fixed and median cutoffs perform about the same.
- With connection-profile node features, all three representations score about 64 to 68%.
- Contrastive pretraining gave no significant improvement.
- AD and NC are balanced in age and sex. Accuracy is similar for men and women but lower for subjects aged 80 and over.

---

## Project structure

```
Alzheimers-GNN/
├── src/
│   ├── load_dataset.py        loads matrices and labels (MNMI_AD or your own data)
│   ├── build_graphs.py        median cutoffs and the three graph representations
│   ├── validate_graphs.py     checks every subject's graphs
│   ├── gnn_model.py           GIN / GCN / GINE encoders and the multi-branch model
│   ├── train.py               cross-validated training and evaluation
│   ├── experiments.py         runs all experiments
│   ├── stats.py               paired significance tests
│   ├── demographics.py        age and sex balance, results by subgroup
│   ├── visuals.py             figures and results tables
│   ├── graph_construction.py  early four-graph prototype on a toy matrix
│   └── inspect_data.py        lists candidate OASIS-3 fMRI scans
├── data/                      local only
│   └── raw/MNMI_AD/           git submodule
├── results/                   local only, one json per run
├── requirements.txt
└── README.md
```

---

## References

- G. Shi et al. Contrastive Hierarchical Augmentation Learning for Modeling Cognitive and Multimodal Brain Network. IEEE TCSS, 2025.
- Y. You et al. Graph Contrastive Learning with Augmentations. NeurIPS, 2020.
- C. Nadeau and Y. Bengio. Inference for the Generalization Error. Machine Learning, 2003.
- MNMI_AD: https://github.com/Guoshi-Li/MNMI_AD
- ADNI: https://adni.loni.usc.edu/
- OASIS-3: https://sites.wustl.edu/oasisbrains/
