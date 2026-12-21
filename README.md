# classical-ml-projects

Classical ML on tabular data: imbalanced classification (Credit Card Fraud Detection) and regression (NYC Taxi Trip Duration).

## Quick start

**Credit Card Fraud Detection**

```bash
git clone https://github.com/anas-okda/classical-ml-projects.git && cd classical-ml-projects/credit-card-fraud-detection && pip install pandas numpy matplotlib scikit-learn imbalanced-learn xgboost kagglehub && python run.py
```

**NYC Taxi Trip Duration**

```bash
git clone https://github.com/anas-okda/classical-ml-projects.git && cd classical-ml-projects/project-nyc-taxi-trip-duration && pip install pandas numpy scikit-learn xgboost kagglehub && python run.py
```

Data is downloaded automatically from Kaggle with `kagglehub` on the first run.

## Structure

```
classical-ml-projects/
├── credit-card-fraud-detection/
│   ├── model/                  # training and evaluation script
│   ├── notebook/EDA.ipynb      # EDA and data splitting (Python)
│   └── run.py
└── project-nyc-taxi-trip-duration/
    ├── model/                  # training and evaluation script
    ├── notebook/               # EDA and feature engineering (R)
    └── run.py
```

## Credit Card Fraud Detection

Detect fraudulent transactions in highly imbalanced data (305 frauds out of 170,884 rows).

**Preprocessing**
- `Time` is converted to the hour of day, encoded as `hour_sin` and `hour_cos`.
- `Amount` is log-transformed.
- Stratified split: 60% train, 20% validation, 20% test.

**Final model:** XGBoost, using `scale_pos_weight` for the class imbalance. The decision threshold is chosen on the validation set to maximize F1, then applied to the test set. The script prints accuracy, precision, recall, F1, ROC AUC and the confusion matrix.

It also shows two plots. Close each plot window to let the script continue.

**Earlier experiments** (Logistic Regression, kept commented out in the script). Validation F1 as recorded in the code comments:

| Method | Validation F1 |
|---|---|
| Random undersampling | 0.798 |
| Cost-sensitive learning | 0.800 |
| SMOTE oversampling | 0.819 |
| SMOTE + undersampling | 0.821 |

## NYC Taxi Trip Duration

Predict the duration of a taxi trip.

**Feature engineering** (R notebook)
- Direct distance and bearing (sine and cosine) from the coordinates.
- Hour, weekday, month, working-hours flag, airport trip flags (JFK, LaGuardia) and a blizzard flag.
- Outlier removal on train and validation.
- `log1p` on the target and a Box-Cox transform on distance.

**Models**
- XGBoost (default), with robust scaling and early stopping on the validation set.
- Ridge, with optional scaling, degree-2 polynomial features and Lasso feature selection.

The metric is R² on the log-transformed duration. Note that the value the script labels `Train R²` (XGBoost) or `Train` (Ridge) is computed on the **validation** set.

**Options**

| Argument | Default | Description |
|---|---|---|
| `--model` | `1` | `0` Ridge, `1` XGBoost |
| `--preprocessing` | `2` | Ridge only: `0` none, `1` MinMax, `2` Standard, `3` Robust |
| `--polynomialCross` | `1` | Ridge only: `0` disables polynomial features |
| `--lassoSelection` | `1` | Ridge only: `0` disables Lasso selection |
| `--datadir` | Kaggle download | Folder containing `train.csv`, `val.csv`, `test.csv` |
| `--traindata`, `--valdata`, `--testdata` | from `--datadir` | Individual file paths |

Example:

```bash
python run.py --model 0 --preprocessing 3
```

Run it from inside `project-nyc-taxi-trip-duration`, because `run.py` uses a relative path.

## Credits

Parts of the EDA in both projects are adapted from public Kaggle kernels.
Parts of the code are reused or modified, and the explanations are written
in my own words.

### NYC Taxi Trip Duration
Adapted from "NYC Taxi EDA - Update: The fast & the curious"
by Heads or Tails: <[kernel link](https://www.kaggle.com/code/headsortails/nyc-taxi-eda-update-the-fast-the-curious)>

My additions:
- Separate train / validation / test workflow
- Ridge and XGBoost modeling pipeline with command-line options

### Credit Card Fraud Detection
Parts of the EDA are adapted from:
- "Predicting Fraud with TensorFlow" by Currie32:
  https://www.kaggle.com/code/currie32/predicting-fraud-with-tensorflow
- "Credit Fraud || Dealing with Imbalanced Datasets" by Janio Martinez Bachmann: <kernel link>

My additions:
- Cyclical hour features and log-transformed amount
- Comparison of resampling and cost-sensitive approaches
- XGBoost model with a decision threshold tuned on validation data
