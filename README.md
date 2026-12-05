# Exploratory Data Analysis — CMPE 255, Section 49

Prepared for **Salih Eren Yüzbaşıoğlu**. Assignment deadline: December 1, 2026, 11:59 p.m.

## Deliverables

Repository: https://github.com/SalihErenYzb/cmpe255-exploratory-data-analysis

| Requirement | Evidence |
|---|---|
| Tabular EDA, cleaning and preparation | [Executed Airbnb notebook](notebooks/01_airbnb_tabular.ipynb) |
| Time-series EDA, cleaning and preparation | [Executed Delhi notebook](notebooks/02_delhi_timeseries.ipynb) |
| Clustering, anomaly sensitivity, imputation and feature selection | Both Part 1 notebooks and artifact folders |
| Multiple AutoViML models | Linear, forest and CatBoost logs, predictions and metrics |
| Course-listed agentic EDA | [Executed reviewed Gemini notebook](notebooks/03_gemini_agent_eda.ipynb), [actual session evidence](artifacts/agent/colab-session-dom.txt) |
| Agent failure review | Notebook explains rejected synthetic data, quota interruption and reviewer corrections |
| Narrated walkthroughs | Links below; transcripts in [videos](videos/) |

## Required YouTube walkthroughs

- [Part 1A — NYC Airbnb](https://youtu.be/Gt9W7zj5WKI)
- [Part 1B — Delhi climate](https://youtu.be/_Bn5eO8vwzY)
- [Part 2 — Gemini agent workflow and review](https://youtu.be/zgcSK-S88zQ)

All walkthroughs use disclosed synthetic narration and explain code, user journeys, measured outputs and limitations. The student should review and understand them before submission. MP4 files are in the local package; the repository stores transcripts and links.

## Reproduce Part 1

Tested with Python 3.12.16. Use an isolated environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
jupyter notebook
```

Open each notebook in `notebooks/` and choose **Run All**. The setup supports starting in the repository root or the `notebooks` folder. For Google Colab, clone/upload the project, install the pinned requirements, restart the runtime, change to the repository root, and open/run the notebook. Raw files are already included in the local download package. The download script is available for a clean checkout.

The `.html` files next to the notebooks provide readable local exports with all saved outputs. Every code cell in both delivered Part 1 notebooks has an execution count and no error output.

## Data provenance

- [NYC Airbnb Open Data, Dgomonov on Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data): `AB_NYC_2019.csv`, 48,895 rows. Historical 2019 listing snapshot. The July 8, 2019 reference date is used for review-age features.
- [Daily Climate Time Series, Sumanth Rao on Kaggle](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data): 1,462 rows in the original training file, plus the official test file. The overlapping January 1, 2017 date uses the training copy and is excluded from the later holdout.

The original CSVs were downloaded from the public Kaggle dataset endpoints. `data/manifest.json` records SHA-256 checksums and sizes. Dataset rights remain with their respective sources; this project does not relicense the data. The analysis is original code prepared for this assignment, not a copied Kaggle notebook.

## Design and measured findings

### Airbnb

The target is advertised nightly price for an unseen host. We remove 11 invalid nonpositive-price rows, retain high-price observations, and split by host before learning any transformations. A fixed 3,500-row training sample bounds AutoViML runtime; all eligible holdout listings are retained. ID and name columns are excluded as predictors. Structural absence of reviews is distinguished from unknown numeric measurements.

Median imputation with indicators, standard scaling, and one-hot encoding are fitted on training data. K-means compares 2–6 clusters; k=2 has the highest silhouette (0.277). Isolation Forest filters 2% of training candidates, with an unfiltered forest as a sensitivity comparison. Mutual information selects at most 12 transformed predictors. AutoViML additionally performs feature reduction and tuning.

| Model | MAE, dollars | RMSE, dollars |
|---|---:|---:|
| Ordinary forest, unfiltered | 60.739 | 208.197 |
| Ordinary forest, filtered | 60.851 | 208.199 |
| AutoViML CatBoost | 60.891 | 207.282 |
| AutoViML forest | 62.169 | 210.926 |
| AutoViML linear | 64.440 | 214.584 |
| Median baseline | 86.165 | 228.635 |

Anomaly filtering did not improve forest MAE. AutoViML does not automatically beat the ordinary forest. Large RMSE reflects retained extreme prices. Training uses log(1 + price), but reported errors are in dollars. This is not a revenue forecast, a causal study, or a current pricing recommendation. AutoViML's internal tuning does not preserve host groups; the outer host-separated result is the relevant generalization check.

### Delhi climate

The task is rolling one-day-ahead temperature forecasting, using the previous day's actual observations with a fixed fitted model. Seven original training pressure observations fall outside the stated 900–1100 hPa plausibility rule. The raw training file has no missing cells; masking invalid observations creates missing values that are handled explicitly. Predictors are forward-filled using only the past, lagged, and summarized with shifted rolling windows. Labels are never imputed. Calendar features are known at forecast time.

The outer test is chronological. A separate expanding-window Ridge/persistence comparison uses a fresh preprocessing pipeline in each fold. AutoViML's internal random folds are not valid forecasting estimates, so only its chronological outer test metrics are used for comparison. K=2 yields the highest tested silhouette (0.363).

| Model | MAE, °C | RMSE, °C |
|---|---:|---:|
| AutoViML linear | 1.338 | 1.816 |
| Ordinary forest, filtered | 1.341 | 1.732 |
| Ordinary forest, unfiltered | 1.355 | 1.740 |
| Ridge temporal baseline | 1.358 | 1.725 |
| Yesterday's temperature | 1.370 | 1.854 |
| AutoViML CatBoost | 1.406 | 1.764 |
| AutoViML forest | 1.543 | 1.867 |
| Median baseline | 7.601 | 8.751 |

The lowest MAE improves on persistence by only about 0.032°C. Persistence beats Ridge in 3 of 4 expanding validation folds. These results do not establish statistical significance or a robust benefit from complexity. The short, single-city holdout and one-step observed-lag setup limit generalization.

## Execution evidence and compatibility

`artifacts/airbnb/` and `artifacts/climate/` contain quality audits, cleaning counts, cluster-selection scores, cluster profiles, anomaly flags, selected-feature mappings, predictions, metrics, and plots. Each successful `autoviml_*` folder contains `execution.log`, `model_info.json`, and AutoViML's own generated CSVs. The climate folder also contains `rolling_validation.csv` and prepared features.

AutoViML 0.2.2 required compatible pandas, IPython, imbalanced-learn and setuptools versions; these are pinned. The initial XGBoost model run failed with a QuantileDMatrix/tree-method incompatibility. Its failed log is retained under `artifacts/airbnb/autoviml_xgboost/`; it has no fabricated score. The third successful family is AutoViML's documented CatBoost option. See the [AutoViML source documentation](https://github.com/AutoViML/Auto_ViML) for model flags and return values.

## Part 2: actual Gemini agent analysis with review

The [course deck](https://docs.google.com/presentation/d/12V4wXjPd0ymc4tcFSsQdpeQFYdtKwzQglG81nXYEO0k/edit) links [Gemini Data Science Agent in Colab](https://developers.googleblog.com/en/data-science-agent-in-colab-with-gemini/). Gemini 3.5 Flash was actually used to plan, generate and execute inspection and six visualizations. The observed session is preserved, including errors; it is evidence, **not a trusted final report**.

Gemini initially substituted synthetic data after failed downloads. Those findings were rejected. Original Kaggle CSVs were uploaded and their hashes/row counts checked. Gemini then ran six plots on the real Airbnb and climate-training data, but its quota stopped further work. A leftover synthetic test file and incorrect claims about it were excluded. The final notebook reproduces the agent plotting code locally, enforces hashes, adds a cleaning audit and dynamically computed report, and removes a future-looking imputation fallback. These reviewer changes are explicitly identified. No synthetic data are used in the final analysis.

Files: `artifacts/agent/gemini_plot_original.py`, `gemini_plot_cell_original.txt`, `colab-session-dom.txt`, six PNG plots, cleaned CSVs, and `diagnostic_report.json`. The session DOM preserves actual observed code/output and prompts because the temporary Colab download did not complete. The executed deliverable is the curated local notebook; it is not represented as an unmodified Colab export.

The raw data have 48,895 listings, 11 nonpositive prices, 1,462 climate rows and 7 implausible pressures. Climate has no original missingness. The notebook measures duplicate/date gaps, room and borough summaries, seasonal means, and correlation sensitivity. It documents the limitations of unsupervised agent output and historical observational data.

## Assistance disclosure

A coding agent prepared, executed, debugged and documented Part 1, reviewed/completed the Gemini-generated Part 2 analysis, and created synthetic narration. Gemini's actual contribution and failures are separately recorded. The student remains responsible for understanding and verifying the submitted work. No claim is made that these synthetic narrations are the student's own voice.
