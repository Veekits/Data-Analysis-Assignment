# Corporación Favorita Grocery Sales Forecasting

Kaggle Competition: [favorita-grocery-sales-forecasting](https://www.kaggle.com/c/favorita-grocery-sales-forecasting)

Forecast daily unit sales across Corporación Favorita store locations in Ecuador using a **Tweedie-weighted LightGBM** baseline alongside a **CSC 761 Neural Architecture Benchmark** (`1D-CNN`, `GRU`, `Seq-CNN-GRU`, and proposed `ST-CGNet`).

---

## Goal & Evaluation Metric

* **Goal**: Forecast daily unit sales across thousands of store-item combinations for a 16-day future test horizon (`August 16 – August 31, 2017`).
* **Metric**: **NWRMSLE** (Normalized Weighted Root Mean Squared Logarithmic Error). Perishable items carry a weight of **1.25×**, while non-perishable items carry a weight of **1.00×**.

---

## Project Directory Structure

To avoid `FileNotFoundError` when running the notebook or scripts independently, ensure your workspace matches the exact directory layout below:

```text
favorita-sales-forecast/
├── data/
│   ├── raw/                      # REQUIRED: Place extracted Kaggle CSVs here
│   │   ├── train.csv
│   │   ├── test.csv
│   │   ├── stores.csv
│   │   ├── items.csv
│   │   ├── transactions.csv
│   │   ├── oil.csv
│   │   └── holidays_events.csv
│   └── processed/                # Auto-generated Parquet cache (X_train, y_train, X_test)
├── notebooks/
│   └── favorita_forecast.ipynb   # End-to-end pipeline & CSC 761 Neural Benchmark
├── src/                          # Optional modular scripts
│   ├── config.py
│   ├── features.py
│   ├── metrics.py
│   ├── predict.py
│   ├── train.py
│   └── visualize.py
├── models/                       # Auto-generated trained model artifacts (lgb_model.pkl)
├── reports/                      # Auto-generated JSON metrics, CSV tables & PNG plots
│   ├── cv_results.json
│   ├── ieee_benchmark_table.csv
│   └── model_diagnostics.png
└── submissions/                  # Auto-generated submission files
```

---

## Preventing & Fixing `FileNotFoundError`

If you download this notebook and run it separately on your own machine, `FileNotFoundError` is the most common issue. Here is how path resolution works and how to prevent errors:

### 1. Automatic Root Resolution
Cell 2 resolves the project root dynamically using:
```python
CWD = Path.cwd()
ROOT = CWD.parent if CWD.name == "notebooks" else CWD
DATA_RAW = ROOT / "data" / "raw"
```
* **If running from `favorita-sales-forecast/notebooks/`**: `ROOT` automatically resolves one level up to `favorita-sales-forecast/`.
* **If running from `favorita-sales-forecast/`**: `ROOT` resolves to the current working directory.
* **Important**: Do **not** place the `.ipynb` file inside a subfolder with any name other than `notebooks/` (e.g., avoid `notebooks/v2/` or `experiments/`), or `Path.cwd()` will point to the wrong parent directory and fail to locate `data/raw/`.

### 2. Required Raw CSV Files (`data/raw/`)
The output directories (`data/processed/`, `models/`, `submissions/`, `reports/`) are created automatically, **but `data/raw/` is not**. You must manually create `data/raw/` and extract all **7 uncompressed CSV files** into it before running Cell 5:
* `train.csv` *(Note: Even if cached `.parquet` files exist in `data/processed/`, Cell 5 still reads `train.csv` and `items.csv` to reconstruct date and perishable weight alignments.)*
* `test.csv`
* `stores.csv`
* `items.csv`
* `transactions.csv`
* `oil.csv`
* `holidays_events.csv`

### 3. Double-Zipped Archives (`.csv.7z`)
When downloading from Kaggle, each CSV is compressed inside its own `.7z` archive (`train.csv.7z`, `test.csv.7z`, etc.). Make sure you extract the `.csv` files directly into `data/raw/` rather than leaving them inside nested subdirectories (such as `data/raw/train/train.csv`).

---

## Quickstart & Setup

### 1. Environment Installation

```bash
git clone https://github.com/your-username/favorita-sales-forecast.git
cd favorita-sales-forecast
pip install lightgbm pandas numpy scikit-learn joblib pyarrow matplotlib seaborn torch tqdm
```

*(Note: PyTorch automatically detects CUDA if a GPU is available, or falls back to multi-threaded CPU execution.)*

### 2. Data Preparation

```bash
# 1. Create the raw data folder
mkdir -p data/raw

# 2. Download dataset via Kaggle CLI
kaggle competitions download -c favorita-grocery-sales-forecasting -p data/raw/

# 3. Extract all .7z archives directly into data/raw/
7z e "data/raw/*.7z" -odata/raw/
```

### 3. Running the Pipeline

1. Open the Jupyter Notebook in `notebooks/` (or the project root) and run the cells sequentially:
   * **Section 1–2**: Configures paths, hyperparameters, and the custom `nwrmsle` metric.
   * **Section 3–4**: Reads `train.csv` in 10M-row chunks (filtered from `START_DATE = "2017-01-01"`), builds vectorized lag/rolling features, and caches them to `data/processed/*.parquet`.
   * **Section 5**: Trains the Tweedie-weighted LightGBM baseline on a 16-day walk-forward validation split and saves `models/lgb_model.pkl` and `reports/cv_results.json`.
   * **Section 6**: Builds `(28 -> 16)` multi-horizon temporal tensors across the top 2,500 active store-item series and benchmarks `1D-CNN`, `GRU`, `Seq-CNN-GRU`, and `ST-CGNet`, exporting results to `reports/ieee_benchmark_table.csv`.
   * **Section 7**: Generates high-DPI diagnostic and convergence plots at `reports/model_diagnostics.png`.

### Memory Tips (`RAM < 16 GB`)
* In **Section 1**, change `START_DATE = "2017-01-01"` to `"2017-05-01"` to reduce the training footprint.
* If you modify `START_DATE`, `LAG_DAYS`, or `ROLL_WINDOWS`, set `FORCE_REBUILD = True` in **Section 4** so stale `.parquet` caches are overwritten.

---

## Methodology & Modeling

| Component | Details |
|---|---|
| **Feature Engineering** | <ul><li>**Vectorized Lags**: `1, 7, 14, 28`-day lags computed via unstacked `(store_nbr, item_nbr)` pivots to avoid slow Python loops and test-set `NaN` leakage.</li><li>**Rolling Statistics**: `7, 14, 28`-day shifted moving means and standard deviations.</li><li>**Calendar & Exogenous Signals**: Day of week/month/year, ISO week, weekend flag, forward/backward-filled WTI crude oil prices (`dcoilwtico`), daily store transactions, and non-transferred national/regional/local holiday flags.</li></ul> |
| **Tabular Baseline** | `LGBMRegressor` using a **Tweedie objective** (`tweedie_variance_power=1.15`) trained on raw clipped unit sales with perishable sample weights (`1.25` vs `1.00`) and early stopping (`75` rounds). |
| **Neural Benchmark (CSC 761)** | Multi-horizon sequence forecasting (`seq_len=28`, `pred_len=16`, `hidden_dim=128`, `SmoothL1Loss`) comparing **1D-CNN**, **GRU**, **Seq-CNN-GRU**, and **ST-CGNet** (Spatio-Temporal Cross-Gated Hybrid Network). |

---

## Validation Results (16-Day Hold-Out)

### Tabular Gradient Boosting Baseline
| Model | Best Iteration | Validation NWRMSLE | Training Time (CPU) |
|---|---|---|---|
| **Tweedie Weighted LightGBM** | 121 | **0.52307** | 307.5s |

### CSC 761 Neural Architecture Benchmark (Top 2,500 Active Series)
| Model | Parameters | Val NWRMSLE | Log-RMSE | Log-MAE | Train Time (s) | Avg CNN Gate ($g$) |
|---|---|---|---|---|---|---|
| **1D-CNN** | 86,928 | 0.48907 | 0.48794 | 0.37904 | 20.68s | — |
| **GRU** | 153,744 | 0.48509 | 0.48396 | 0.37679 | 144.68s | — |
| **Seq-CNN-GRU** | 103,952 | **0.48384** | **0.48261** | **0.37582** | 155.35s | — |
| **ST-CGNet (Ours)** | 271,760 | 0.48398 | 0.48279 | 0.37728 | 339.44s | 0.5294 |