# Real-data validation

The AI4I study in `../pdm` uses synthetic data. This folder runs the same
evaluation protocol on three public real-world datasets, so each claim can be
checked against real machines.

| Script | Dataset | What it tests |
|---|---|---|
| `01_scania.py` | Scania APS, 76,000 trucks ([UCI #421](https://archive.ics.uci.edu/dataset/421)) | Cost-optimal threshold with the operator's own costs (miss 500, check 10), official test set |
| `02_metropt3.py` | MetroPT-3 metro compressor, 1.52 M readings, 4 failures ([UCI #791](https://archive.ics.uci.edu/dataset/791)) | Event-level failure detection, physics features, drift |
| `03a_phm2010_features.py` / `03b_phm2010_model.py` | PHM 2010 CNC milling, 3 cutters × 315 cuts at 50 kHz ([PHM Society](https://phmsociety.org/?p=4694), [Kaggle mirror](https://www.kaggle.com/datasets/rabahba/phm-data-challenge-2010)) | Tool-wear estimation on an unseen tool, split leakage, tool-change policy |
| `04_ai4i_same_harness.py` | AI4I 2020 | The original study re-run under the same harness (leakage and nested-threshold checks) |
| `05_compare.py` | all four | Cross-dataset table and figures |
| `06_workorder_eval.py` | AI4I | Blinded rating study of the AI work orders (Claude vs the built-in writer) plus automatic grounding checks |
| `common.py` | – | Shared models, metrics, thresholds, bootstrap CIs, figure style |

## Protocol (same for every dataset)

1. **Grouped splits** - by tool, by failure event, or the official split. Never random rows from the same tool or episode.
2. **Threshold picked on training data only** (inner out-of-fold scores), then applied once to the test part.
3. **Three model families** - logistic regression, random forest, XGBoost - with class weights (no SMOTE, so nothing synthetic crosses a fold).
4. **Explanations** with SHAP; **uncertainty** with bootstrap CIs where there are enough units.
5. Every figure saved as a 600-dpi PNG and a vector PDF in `outputs/figures/`.

## Main results

| Dataset | Result |
|---|---|
| Scania APS | XGBoost test PR-AUC 0.927. Threshold chosen on training data: cost 8,660 vs 25,860 at 0.50 (**67% lower**, 95% CI 53-76%). Across 5 seeds: cost 8,050-10,610 (60-67% lower than 0.50), level with the IDA 2016 winner (9,920). |
| MetroPT-3 | Isolation Forest caught **4 of 4** air leaks, median 40 min after onset, 20 false alarms in 30 weeks (about 0.7 a week). Supervised XGBoost (trained on 3 failures) caught 3 of 4. No model gave hours of warning. |
| PHM 2010 | Wear RMSE **22.5 µm on an unseen cutter**; a random split reports 2.6 µm (8.7x too optimistic). Force and vibration carry 99% of SHAP weight. A margin learned from the training cutters gives 0 cuts with a worn tool vs 45 for a fixed interval. |
| AI4I 2020 | Leakage columns lift PR-AUC 0.889 → 0.976. Nested threshold: cost 73.9% below run-to-failure. |

Full table: `outputs/results/cross_dataset_summary.md`. How these compare with published
work on the same data: `outputs/results/literature_benchmarks.md`.

Robustness: `scania_seed_stability.csv` (5 random seeds) and
`phm2010_policy_by_limit.csv` (tool-change policy at wear limits of 120-165 µm).

## Work-order rating study

```bash
export ANTHROPIC_API_KEY=...            # same key the app uses
python3 06_workorder_eval.py generate   # 24 real cycles x 2 writers -> eval/rating_sheet.csv
# each rater fills the 1-5 columns and saves a copy as eval/ratings_<name>.csv
python3 06_workorder_eval.py score      # -> eval/results.md (means, Cohen's kappa, grounding checks)
```

Give raters only `rating_sheet.csv`; `key.csv` says which writer produced each order.

## Rerun

```bash
pip install -r requirements.txt
python3 download.py scania metropt3      # ~270 MB from UCI
# PHM 2010: the official links are dead; download the Kaggle mirror zip into data/raw/phm2010/
bash run_all.sh
```

Raw data stays out of git (`data/raw/`). Cleaned tables are in `data/clean/`:
`scania_train.parquet`, `scania_test.parquet`, `metropt3_windows.parquet` (10-minute windows) and
`phm2010_features.csv.gz` (one row per cut). The scripts read these, so the
analysis reruns without the raw files once `data/clean/` is present.

Data licences: Scania APS - GPL v3 (Scania CV AB); MetroPT-3 - CC BY 4.0; PHM 2010 - PHM Society data challenge (Kaggle mirror lists CC0).
