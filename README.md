# Subject-Independent Alzheimer's Disease Classification from EEG with REVE and Learnable Channel-to-Channel Attention

Code for the article

> Karakaş, M. F. (2026). Subject-Independent Alzheimer's Disease Classification From EEG Signals Using A Pretrained Foundation Model With Learnable Channel-To-Channel Attention. *Enginoscope*, *2*, 1–16.
> https://dergipark.org.tr/en/pub/enginoscope/article/1882868

Alzheimer's disease (AD) and healthy controls (C) are classified from resting-state EEG with
leave-one-subject-out (LOSO) evaluation. The proposed model places a learnable
Channel-to-Channel (C2C) attention module in front of the frozen **REVE** EEG foundation model
and trains it end-to-end, together with a linear head, on subject-level embeddings. It is compared
with a frozen-REVE linear-probe baseline and with linear probing of three other EEG foundation
models: **BIOT**, **LaBraM** and **LEAD**.

This repository contains code only. No data, model weights or results are included.

## Pipeline

| Step | Script | Description |
|---|---|---|
| 1 | `reve_pipeline/build_window_cache.py` | ds004504 derivatives → 0.5–99.5 Hz band-pass → 200 Hz → µV → per-channel z-score (clipped ±15 SD) → 2 s windows, 1 s step |
| 2 | `reve_pipeline/runner/phase1_baseline_torchprobe_loso.py` | **Baseline**: frozen REVE → subject mean pooling → linear layer (PyTorch) |
| 3 | `reve_pipeline/runner/phase2_c2c_end2end_loso.py` | **Proposed**: C2C attention → frozen REVE → subject mean pooling → LayerNorm → linear head, trained end-to-end in every fold |
| 4 | `benchmark/{BIOT,LaBraM,LEAD}/run_*_benchmark.py` | Linear probing: frozen backbone → subject mean embedding → StandardScaler + SVC |
| 5 | `analysis/*.py` | Summary table, grouped bar chart, statistical tests |

Every run writes `fold_results.csv`, `confusion_matrix.*` and `run_meta.json` (all settings,
metrics and bootstrap standard deviations over 1000 resamples).

## Repository structure

```
alzheimer-classification-reve/
├── reve_pipeline/
│   ├── build_window_cache.py              # EEG preprocessing -> window cache (.pkl per subject)
│   ├── common/
│   │   ├── paths.py                       # all paths, configurable through environment variables
│   │   ├── labels.py                      # participants.tsv / participants.txt reader
│   │   ├── subjects.py                    # matches cached subjects with labels
│   │   ├── cache_io.py                    # window cache loading and sub-sampling
│   │   ├── reve_embed.py                  # REVE loading and window embeddings
│   │   ├── c2c_attention.py               # Channel-to-Channel attention module
│   │   ├── pooling.py                     # subject-level pooling
│   │   ├── metrics.py                     # accuracy, balanced accuracy, MCC, F1, sensitivity, specificity
│   │   └── run_io.py                      # writes fold results, confusion matrix and run metadata
│   └── runner/
│       ├── phase1_baseline_torchprobe_loso.py
│       ├── phase2_c2c_end2end_loso.py
│       └── count_params.py                # frozen / trainable parameter counts
├── benchmark/
│   ├── common/benchmark_utils.py          # shared LOSO-SVM evaluation
│   ├── BIOT/run_biot_benchmark.py
│   ├── LaBraM/run_labram_benchmark.py
│   └── LEAD/run_lead_benchmark.py
├── analysis/
│   ├── analyze.py                         # summary table of all models
│   ├── plot_grouped_bar.py                # grouped bar chart of all models
│   ├── statistical_test.py                # baseline vs. proposed: paired t-test and exact McNemar test
│   └── statistical_test_all.py            # baseline vs. proposed: paired permutation test, all metrics
├── scripts/
│   ├── fetch_benchmarks.sh                # clones BIOT / LaBraM / LEAD at the tested commits
│   └── fetch_benchmarks.ps1
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10 was used.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version (https://pytorch.org/get-started/locally/).
REVE is downloaded from Hugging Face (`brain-bzh/reve-base`, `brain-bzh/reve-positions`) on first use.

### Benchmark models

```bash
bash scripts/fetch_benchmarks.sh                                    # Linux/macOS
powershell -ExecutionPolicy Bypass -File scripts\fetch_benchmarks.ps1   # Windows
```

This clones BIOT, LaBraM and LEAD into `benchmark/<model>/repo/` at the commits the wrappers were
tested with. The BIOT and LaBraM checkpoints come with their repositories. The LEAD checkpoint is
obtained as described in the LEAD repository and saved as `benchmark/LEAD/checkpoints/checkpoint.pth`.

## Data

The experiments use **OpenNeuro ds004504** (resting-state EEG of 36 AD, 23 FTD and 29 healthy
subjects, 19 channels); the AD and healthy-control subjects are used.
https://openneuro.org/datasets/ds004504

## Configuration

All locations are set with environment variables; nothing has to be edited in the code.

| Variable | Default | Purpose |
|---|---|---|
| `DS004504_ROOT` | – (required) | root of the ds004504 dataset |
| `PARTICIPANTS_FILE` | `$DS004504_ROOT/participants.tsv` | labels (`participants.tsv`, or a two-column `subject label` text file) |
| `REVE_WINDOW_DIR` | `cache/windows` | window cache |
| `REVE_RESULTS_DIR` | `results` | run outputs |
| `BIOT_REPO_DIR`, `LABRAM_REPO_DIR`, `LEAD_REPO_DIR` | `benchmark/<model>/repo` | cloned benchmark repositories |
| `BIOT_CKPT`, `LABRAM_CKPT`, `LEAD_CKPT` | inside the repositories / `benchmark/LEAD/checkpoints/checkpoint.pth` | checkpoints |

Example (Windows PowerShell):

```powershell
$env:DS004504_ROOT = "D:\data\ds004504"
```

Example (Linux/macOS):

```bash
export DS004504_ROOT=/data/ds004504
```

## Usage

Run all commands from the repository root.

```bash
# 1) preprocessing (once)
python -m reve_pipeline.build_window_cache

# 2) REVE baseline and proposed model
python -m reve_pipeline.runner.phase1_baseline_torchprobe_loso
python -m reve_pipeline.runner.phase2_c2c_end2end_loso

# 3) foundation-model benchmarks
python benchmark/BIOT/run_biot_benchmark.py
python benchmark/LaBraM/run_labram_benchmark.py
python benchmark/LEAD/run_lead_benchmark.py

# 4) analysis
python analysis/analyze.py               # -> results/summary_table.csv
python analysis/plot_grouped_bar.py      # -> results/grouped_metrics_barplot.png
python analysis/statistical_test.py      # baseline vs. proposed
python analysis/statistical_test_all.py  # permutation test, all metrics

# optional: parameter counts of the proposed model
python -m reve_pipeline.runner.count_params
```

Outputs are written to `results/<labels>/` (for example `results/A-C/phase2_c2c_run_<timestamp>/`).
The experiment settings (target labels, seed, epochs, learning rate, window sampling, C2C size)
are defined at the top of each script.

## Note on the published version

**LaBraM benchmark.** LaBraM assigns a spatial position embedding to every channel by electrode
name. In the version used for the article, the electrode indices were written in a fixed order
that did not match the channel order of the window cache, so channels received the position
embeddings of other electrodes. In this repository the indices are built from the channel order
stored in the cache. The LaBraM results obtained with this code therefore differ from the LaBraM
results reported in the article. The other models are not affected.

## References

If you use this code, please cite the article above and the works it builds on:

```bibtex
@article{karakas2026reve,
  title   = {Subject-Independent Alzheimer's Disease Classification From EEG Signals Using A Pretrained Foundation Model With Learnable Channel-To-Channel Attention},
  author  = {Karaka{\c{s}}, Mehmet Fatih},
  journal = {Enginoscope},
  volume  = {2},
  pages   = {1--16},
  year    = {2026},
  url     = {https://dergipark.org.tr/en/pub/enginoscope/article/1882868}
}

@inproceedings{elouahidi2025reve,
  title     = {{REVE}: A Foundation Model for {EEG} -- Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects},
  author    = {El Ouahidi, Yassine and Lys, Jonathan and Th{\"o}lke, Philipp and Farrugia, Nicolas and Pasdeloup, Bastien and Gripon, Vincent and Jerbi, Karim and Lioi, Giulia},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}

@inproceedings{yang2023biot,
  title     = {{BIOT}: Biosignal Transformer for Cross-data Learning in the Wild},
  author    = {Yang, Chaoqi and Westover, M. Brandon and Sun, Jimeng},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023}
}

@inproceedings{jiang2024labram,
  title     = {Large Brain Model for Learning Generic Representations with Tremendous {EEG} Data in {BCI}},
  author    = {Jiang, Wei-Bang and Zhao, Li-Ming and Lu, Bao-Liang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}

@article{wang2025lead,
  title   = {{LEAD}: An {EEG} Foundation Model for Alzheimer's Disease Detection},
  author  = {Wang, Yihe and Huang, Nan and Mammone, Nadia and Cecchi, Marco and Zhang, Xiang},
  journal = {arXiv preprint arXiv:2502.01678},
  year    = {2025}
}

@article{miltiadous2023dataset,
  title   = {A Dataset of Scalp {EEG} Recordings of Alzheimer's Disease, Frontotemporal Dementia and Healthy Subjects from Routine {EEG}},
  author  = {Miltiadous, Andreas and Tzimourta, Katerina D. and Afrantou, Theodora and Ioannidis, Panagiotis and Grigoriadis, Nikolaos and Tsalikakis, Dimitrios G. and Angelidis, Pantelis and Tsipouras, Markos G. and Glavas, Euripidis and Giannakeas, Nikolaos and Tzallas, Alexandros T.},
  journal = {Data},
  volume  = {8},
  number  = {6},
  pages   = {95},
  year    = {2023}
}
```

Model sources: REVE https://brain-bzh.github.io/reve/ · BIOT https://github.com/ycq091044/BIOT ·
LaBraM https://github.com/935963004/LaBraM · LEAD https://github.com/DL4mHealth/LEAD

## License

MIT, see [LICENSE](LICENSE). The benchmark models and the dataset are distributed under their own licenses.

> Generative AI models were used to assist with code organization, refactoring and review during development.
