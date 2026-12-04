# SIWY — TabPFN for Permutation Inputs (TSP)

Empirical analysis of In-Context Learning (ICL) models (`TabPFN`) on permutation-structured tabular data, using the Euclidean Traveling Salesperson Problem (TSP) tour-cost regression task.

---

## Project Organization

```text
├── configs/
│   └── benchmark.yaml                <- Single YAML config for datasets, models, and outputs
├── data/
│   └── raw/                          <- Immutable .npz TSP splits (read-only) + SHA-256 manifest.json
├── notebooks/
│   └── linear_probing.ipynb          <- Layer-wise linear probes on TabPFN hidden representations
├── reports/
│   ├── benchmark_results.csv         <- Raw per-(city, seed, context, model) results
│   ├── benchmark_summary.csv         <- Aggregated mean/std metrics across seeds
│   ├── figures/                      <- Generated PNG plots
│   └── runs/                         <- TensorBoard event logs (gitignored)
├── src/
│   ├── config.py                     <- Typed YAML config loader and path helpers
│   ├── enums.py                      <- Shared domain StrEnums (models, metrics, columns, files)
│   ├── data/
│   │   ├── tsp_dataset.py            <- Scalable TSP generator, successor encoding, SHA-256 I/O
│   │   └── make_dataset.py           <- CLI to build and verify immutable datasets in data/raw/
│   ├── experiments/
│   │   ├── permutation_benchmark.py  <- Main benchmark (TabPFN + baselines, CSV + TensorBoard)
│   │   └── context_order.py          <- Context-order permutation sensitivity test
│   ├── models/
│   │   └── train_model.py            <- Initial 7-city prototype comparison
│   └── visualization/
│       └── visualize.py              <- Plot generator reading benchmark CSV results
├── requirements.txt
└── setup.py
```

---

## Setup

Run all commands from `kod/SIWY_projekt/`. **Requires Python >= 3.11** (used for `enum.StrEnum`).

### 1. Python environment

**Option A — with `uv` (recommended, automatically downloads Python 3.12):**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

**Option B — with standard `venv` (if you already have Python 3.11/3.12 installed):**

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Verify the Python version:

```bash
.venv/bin/python test_environment.py
```

> **Note (older NVIDIA GPUs, e.g. GTX 10xx / Pascal `sm_61`):** Default `torch` wheels target CUDA 13 (`sm_75+`). If PyTorch warns about unsupported compute capability, switch to the CUDA 12.6 build:
> ```bash
> uv pip install --python .venv/bin/python --reinstall-package torch --index-url https://download.pytorch.org/whl/cu126 torch
> ```

### 2. TabPFN weights / API token

The first `TabPFNRegressor` run downloads model weights (~876 MB). Accept the license at <https://ux.priorlabs.ai>, obtain your API key, and configure it in one of two ways (never commit the token to git):

- **Option A — `.env` file (recommended, gitignored):**
  ```bash
  cp .env.example .env
  # edit .env and replace YOUR_TABPFN_API_KEY with your token
  ```
- **Option B — shell environment variable:**
  ```bash
  export TABPFN_TOKEN="YOUR_TABPFN_API_KEY"
  ```

> **Tip (WSL / slow HuggingFace downloads):** If the first model weight download stalls, run with `HF_HUB_DISABLE_XET=1` prefixed to the command.

---

## Configuration

All pipeline parameters live in `configs/benchmark.yaml`:

- **`experiment`**: run name, output paths (`raw_data_dir`, `output_csv`, `figures_dir`, `tensorboard_log_dir`), and toggles (`use_raw_data`, `use_tensorboard`).
- **`data`**: permutation lengths (`cities`), training context sizes (`context_sizes`), random seeds (`seeds`), and fixed hold-out `test_size`.
- **`models`**: `include_tabpfn`, optional `selected` subset, and model hyperparameters (`tabpfn.n_estimators`, `ridge.alpha`, `random_forest`, `lightgbm`).

> **Tip (quick local test):** Edit `configs/benchmark.yaml` to use a small grid (e.g., `cities: [7]`, `context_sizes: [30, 75, 150]`, `seeds: [0, 1]`, `test_size: 50`, `tabpfn.n_estimators: 1`) before launching a full multi-city run.

---

## Running the Benchmark Pipeline

### Step 1 — Generate & verify immutable raw datasets (`data/raw/`)

Creates read-only (`0444`) `.npz` splits and records their SHA-256 digests in `data/raw/manifest.json`. Existing files are verified and reused without overwriting.

```bash
.venv/bin/python src/data/make_dataset.py
```

Optional flags:

```bash
# Verify SHA-256 checksums of all datasets listed in data/raw/manifest.json
.venv/bin/python src/data/make_dataset.py --verify-only

# Use an alternative config file or force regeneration
.venv/bin/python src/data/make_dataset.py --config configs/benchmark.yaml --force
```

### Step 2 — Run the benchmark

Loads the verified read-only splits from `data/raw/` (creating any missing ones automatically if `use_raw_data: true`), evaluates `TabPFN`, `LinearRegression`, `Ridge`, `DecisionTree`, `RandomForest`, and `LightGBM`, checkpoints CSV results incrementally, and logs metrics + config to TensorBoard.

```bash
.venv/bin/python src/experiments/permutation_benchmark.py --resume
```

- Pass `--resume` to continue an interrupted run without recomputing completed `(n_cities, seed, context_size, model)` rows.
- Pass `--config path/to/config.yaml` to run a custom YAML configuration.

### Step 3 — Generate static figures

Reads the CSV configured in `configs/benchmark.yaml` and saves PNG plots (`learning_curves_nmae.png`, `learning_curves_r2.png`, `scaling_by_cities.png`, `tabpfn_heatmap.png`, `runtime_comparison.png`) into `reports/figures/`.

```bash
.venv/bin/python src/visualization/visualize.py
```

Optional override for a custom CSV file:

```bash
.venv/bin/python src/visualization/visualize.py --input reports/benchmark_results.csv
```

### Step 4 — Inspect interactive logs in TensorBoard

```bash
.venv/bin/tensorboard --logdir reports/runs
```

Open the printed local URL (typically `http://localhost:6006`) to compare model curves across context sizes and inspect the saved YAML config under the **Text** tab.

---

## Additional Experiments

- **Initial 7-city prototype comparison** (`TabPFN` vs `DecisionTree` vs `LinearRegression`):
  ```bash
  .venv/bin/python src/models/train_model.py
  ```
- **Context-order sensitivity test** (checks whether shuffling training row order affects `TabPFNRegressor` predictions):
  ```bash
  .venv/bin/python src/experiments/context_order.py
  ```
- **Layer-wise linear probing**: open and run `notebooks/linear_probing.ipynb` in Jupyter.

---

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>.</small></p>
