# Car Insurance Claim Cost Prediction Model

## Project Overview
This project builds and evaluates machine learning models to predict the expected annual insurance claim cost (`annual_claim_cost`, in ILS) for car insurance policyholders using only pre-contract features available at underwriting time.

## Selected Model (`model.pkl`)
The saved `model.pkl` contains a full end-to-end `scikit-learn` `Pipeline` wrapped in a `TransformedTargetRegressor` (enforcing non-negative predictions `y >= 0`), trained on the full training dataset (`45,000` rows, `random_state=42`) using **ElasticNet + FullPoly**:
- **Deterministic preprocessing (`prepare_data`)**: Row-level cleaning without data leakage (`vehicle_value` comma parsing and 400,000 ILS cap, `gender` standardization to `M`/`F`, `has_telematics` non-binary mapping to `0`, invalid `annual_km_estimated` conversion to `NaN`, physical bounds on `driver_age`, `license_years`, and `engine_hp`), engineering **13 features** (5 domain features, 3 missingness/anomaly flags, 2 `log1p` transforms, and 3 binary risk flags), and removing all 5 target/post-event leakage columns, 2 administrative IDs, and the target column (35 output features).
- **In-Pipeline preprocessing (Leakage-free)**:
  - Numeric branch: `SimpleImputer(strategy='median')` -> `StandardScaler()`.
  - Categorical branch: `SimpleImputer(strategy='most_frequent')` -> `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
  - Joint expansion: `PolynomialFeatures(degree=2)` across all 61 encoded features -> `VarianceThreshold(0.0)` (1,869 features) -> `StandardScaler()`.
- **Regressor**: `ElasticNet(alpha=40.0, l1_ratio=1.0, random_state=42)` (366 active features) with non-negativity constraint (`y >= 0`).
- **10-Fold CV Performance**:
  - `RMSE`: Mean `6,417.89 ₪` | Median `6,461.20 ₪` | Std `326.08 ₪`
  - `MAE`: Mean `3,411.98 ₪` | Median `3,410.98 ₪` | Std `75.88 ₪`
  - `R²`: Mean `0.2739` | Median `0.2661` | Std `0.0224`

## Repository Contents
- `notebook.ipynb` - Full end-to-end analysis (EDA, leakage prevention, `prepare_data`, 10-Fold CV, tuning, complexity curve, error analysis, fairness analysis, and stress tests).
- `model.pkl` - Serialized final `ElasticNet + FullPoly` Pipeline ready for inference.
- `report.pdf` - Final project report (cover page + 8 pages including AI Usage Log).
- `requirements.txt` - Python package dependencies.
- `README.md` - Setup and usage instructions.

## Requirements & Installation
- **Python 3.10+** (tested on Python 3.13)
- Install dependencies:
```bash
pip install -r requirements.txt
