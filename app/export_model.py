"""
Export the final model from the notebook "Emergency Response Time Prediction"
so the Streamlit demo can load it.

This script reproduces the notebook's steps exactly (Sections 4, 5, 7, 8, 11):
  - load data/processed/accidents_clean.csv
  - chronological 80/20 split (shuffle=False)
  - same 7 features, same ColumnTransformer, LinearRegression
  - fit on the full training set (6,570 rows)
It does NOT change the notebook, the dataset, or the selected model.

Usage:
    python app/export_model.py
Expected output: Baseline Test MAE 6.21, Linear Regression Test MAE 3.0
"""
import sys
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data/processed/accidents_clean.csv"
out_dir = Path(__file__).parent

# Section 4: load the prepared dataset (same read options as the notebook)
model_df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
model_df["Timestamp"] = pd.to_datetime(model_df["Timestamp"])
assert model_df["Timestamp"].is_monotonic_increasing, "Data must be sorted by Timestamp"

# Section 5: chronological train-test split
train_df, test_df = train_test_split(model_df, test_size=0.2, shuffle=False)

# Section 7: features and target
features = ["Hour", "Area_Type", "Road_Type", "Weather",
            "Visibility_m", "Congestion_Index", "Dispatch_Priority"]
target = "Actual_Response_Time_min"
X_train, y_train = train_df[features].copy(), train_df[target].copy()
X_test, y_test = test_df[features].copy(), test_df[target].copy()

# Section 8: preprocessing
num_cols = ["Hour", "Visibility_m", "Congestion_Index"]
cat_cols = ["Area_Type", "Road_Type", "Weather", "Dispatch_Priority"]
preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# Section 11: final model on the full training set
final_model = Pipeline([("preprocess", preprocess), ("model", LinearRegression())])
final_model.fit(X_train, y_train)

baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
baseline_mae = mean_absolute_error(y_test, baseline.predict(X_test))
model_mae = mean_absolute_error(y_test, final_model.predict(X_test))

print("Training rows:", len(X_train), "| Test rows:", len(X_test))
print("Baseline Test MAE:", round(baseline_mae, 2))
print("Linear Regression Test MAE:", round(model_mae, 2))

# Save the fitted pipeline and the input ranges seen in training (for the form)
joblib.dump(final_model, out_dir / "model.joblib")
meta = {
    "features": features,
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in num_cols},
    "medians": {c: float(X_train[c].median()) for c in num_cols},
    "train_rows": int(len(X_train)),
    "test_mae": round(float(model_mae), 2),
    "baseline_test_mae": round(float(baseline_mae), 2),
}
(out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
print("Saved: model.joblib, model_meta.json")
