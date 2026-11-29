# Mandi & Wholesale Crop Price Spike Forecaster

**Course:** Introduction to Data Science (Fall 2026)  
**Dataset:** AMIS Punjab Daily Crop Rates & Open-Meteo Weather API (2022–2026)  
**Scope:** 5 Crops (*Onion, Tomato, Potato, Garlic, Green Chilli*) across 5 Punjab Mandis (*Lahore, Faisalabad, Rawalpindi, Multan, Gujranwala*).

---

## Project Status

- [x] **Phase 1: Data Engineering & EDA** (Completed by Member 1)
  - AMIS Punjab scraper & Open-Meteo weather integration.
  - Outlier removal, calendar gap-filling (1–2 days), quality tiering.
  - Comprehensive Exploratory Data Analysis (`notebooks/EDA.ipynb`).
- [x] **Phase 2: Feature Engineering & Machine Learning** (Completed by Member 2)
  - Target variable definitions: 7-day future price (`future_price_7d`) and spike label (`spike_7d`).
  - Feature pipeline: 7d/14d lags, rolling averages, volatility spreads, weather windows, seasonality & Eid dates.
  - 3 Classification models developed & compared (Random Forest selected).
  - 2 Regression models developed & compared (Linear Regression selected).
  - Full scikit-learn deployment pipelines serialized via Joblib.
- [x] **Phase 3: Web Application & Deployment** (Completed by Member 3)
  - Flask backend (`app.py`) connected to trained `.joblib` pipelines with live Open-Meteo weather retrieval, dynamic `add_features()` recomputation, and automatic cached dataset fallback.
  - Web interface (`templates/index.html`) with crop/city selectors, current vs. 7-day predicted rate comparison, spike risk probability, and Chart.js historical + forecast trajectory visualization.
  - Vercel deployment configuration (`vercel.json` and root `requirements.txt`).

---

## Folder Structure

```text
├── app.py                                      Flask web app, live weather/AMIS hooks, feature builder & inference
├── requirements.txt                            Runtime Python dependencies for local & Vercel deployment
├── vercel.json                                 Vercel routing & serverless function configuration
├── templates/
│   └── index.html                              Web UI with rate comparison cards & Chart.js trajectory plot
├── data/
│   ├── raw/                                    Raw AMIS prices & Open-Meteo weather CSVs
│   └── processed/
│       ├── mandi_dataset.csv                   Clean Phase 1 daily dataset (49,252 rows)
│       ├── ml_ready.csv                        Phase 2 dataset with regression & classification targets
│       ├── ml_featured.csv                     Feature-engineered modelling dataset (40 columns)
│       ├── classification_summary.csv          Tabular metrics for all 3 classifiers across splits
│       ├── regression_summary.csv              Tabular metrics for both regressors across splits
│       ├── feature_report.txt                  Scaling and categorical encoding audit log
│       └── model_comparison_report.txt         Comprehensive model audit and selection report
├── docs/
│   └── data_dictionary.md                      Full column definitions, units, and cleaning rules
├── eda_outputs/
│   ├── figures/                                Plots 01–10 (Phase 1 EDA) + 11–12 (Phase 2 Model Evaluation)
│   │   ├── 11_classification_comparison.png
│   │   └── 12_regression_comparison.png
│   └── tables/                                 Summary CSV tables from EDA
├── models/                                     Production pipelines & serialized models
│   ├── classification_model.joblib             PRIMARY: Selected Random Forest Classifier pipeline
│   ├── regression_model.joblib                 PRIMARY: Selected Linear Regression pipeline
│   ├── preprocessor.joblib                     Fitted ColumnTransformer (Scaler + OneHotEncoder)
│   ├── feature_config.joblib                   Feature column lists and metadata
│   ├── clf_logistic_regression.joblib          Baseline classification pipeline
│   ├── clf_decision_tree.joblib                Decision tree classification pipeline
│   ├── clf_random_forest.joblib                Random forest classification pipeline
│   ├── reg_linear_regression.joblib            Linear regression pipeline
│   └── reg_random_forest_regressor.joblib      Random forest regressor pipeline
├── notebooks/
│   └── EDA.ipynb                               Exploratory data analysis notebook
├── scripts/
│   ├── config.py                               Global settings, crop IDs, coordinates, and paths
│   ├── requirements.txt                        Full training/EDA Python dependencies
│   ├── 01_probe_amis.py                        AMIS website investigation script
│   ├── 02_scrape_amis.py                       AMIS historical web scraper
│   ├── 03_collect_weather.py                   Open-Meteo API weather collector
│   ├── 04_clean_merge.py                       Legacy v2 cleaning rules
│   ├── 07_build_v3.py                          Phase 1 master builder (raw -> mandi_dataset.csv)
│   ├── 08_prepare_targets.py                   Phase 2: Target variable generation & verification
│   ├── 09_feature_engineering.py               Phase 2: Feature creation, scaling & preprocessor fitting
│   ├── 10_train_classification.py              Phase 2: Train & evaluate 3 classification models
│   ├── 11_train_regression.py                  Phase 2: Train & evaluate 2 regression models
│   └── 12_model_evaluation_and_comparison.py   Phase 2: Master comparison, report & plot generation
└── README.md