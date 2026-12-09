# Car Insurance Claim Cost Prediction Model

## Project Overview
This project builds and evaluates machine learning models to predict the expected annual insurance claim cost (`annual_claim_cost`, in ILS) for car insurance policyholders using only pre-contract features known prior to signing the policy.

## Selected Model (`model.pkl`)
The saved `model.pkl` contains a full end-to-end `scikit-learn` `Pipeline` trained on the full dataset (`45,000` rows, `random_state=42`) using **ElasticNet** regression:
- **Deterministic preprocessing (`prepare_data`)**: Cleans anomalies (`has_telematics` non-binary values, comma-formatted `vehicle_value`, invalid `annual_km_estimated`, physical bounds on `driver_age`, `license_years`, and `engine_hp`), engineers 5 domain features (`claims_freq_penalty`, `value_per_hp`, `is_novice`, `safety_score`, `night_urban_risk`), and removes all target/post-event leakage columns and administrative IDs.
- **In-Pipeline preprocessing (Leakage-free)**:
  - Numeric branch: `SimpleImputer(strategy='median')` -> `PolynomialFeatures(degree=2, include_bias=False)` -> `StandardScaler()`.
  - Categorical branch: `SimpleImputer(strategy='most_frequent')` -> `OneHotEncoder(handle_unknown='ignore')`.
- **Regressor**: `ElasticNet(alpha=5.0, l1_ratio=1.0, max_iter=5000, random_state=42)`.
- **10-Fold CV Performance**:
  - `RMSE`: Mean `6,499.27 ₪` | Median `6,491.19 ₪` | Std `350.01 ₪`
  - `MAE`: Mean `3,506.53 ₪` | Median `3,489.51 ₪` | Std `78.16 ₪`
  - `R²`: Mean `0.2555` | Median `0.2527` | Std `0.0247`

## Repository Contents
- `notebook.ipynb` — Full end-to-end analysis (EDA, leakage prevention, `prepare_data`, 10-Fold CV, tuning, complexity curve, error analysis, fairness analysis, and stress tests).
- `model.pkl` — Serialized final `ElasticNet` Pipeline ready for inference.
- `report.pdf` — Final project report (up to 8 pages + AI Usage Log appendix).
- `requirements.txt` — Exact Python package dependencies.
- `README.md` — Setup and usage instructions.

## Requirements & Installation
- **Python 3.10+** (tested on Python 3.13)
- Install dependencies:
```bash
pip install -r requirements.txt
