"""
train_model.py
--------------
Preprocesses data, trains a scikit-learn Random Forest regressor,
evaluates it, then saves the pipeline.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH  = "data/workers.csv"
MODEL_PATH = "models/rf_pipeline.joblib"
os.makedirs("models", exist_ok=True)

# ── Features ───────────────────────────────────────────────────────────────────
CATEGORICAL_FEATURES = ["service_type"]
NUMERICAL_FEATURES   = ["experience_yrs", "rating", "price_per_hr",
                         "distance_km", "completed_jobs", "available"]
TARGET               = "suitability_score"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"📂  Loaded {len(df)} records from '{path}'")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Return a ColumnTransformer that scales numerics and OHE categoricals."""
    num_pipe = Pipeline([("scaler", StandardScaler())])
    cat_pipe = Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore"))])

    return ColumnTransformer([
        ("num", num_pipe, NUMERICAL_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])


def evaluate(name: str, model, X_test, y_test):
    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    rmse  = mean_squared_error(y_test, preds) ** 0.5
    r2    = r2_score(y_test, preds)
    print(f"\n{'─'*45}")
    print(f"  Model : {name}")
    print(f"  MAE   : {mae:.4f}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  R²    : {r2:.4f}")
    print(f"{'─'*45}")
    return r2


def train():
    # 1. Load
    df = load_data(DATA_PATH)

    X = df[CATEGORICAL_FEATURES + NUMERICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"🔀  Train: {len(X_train)}  |  Test: {len(X_test)}")

    preprocessor = build_preprocessor()

    # 2. Compare a few models quickly
    candidates = {
        "Ridge Regression":         Ridge(alpha=1.0),
        "Gradient Boosting":        GradientBoostingRegressor(n_estimators=200,
                                       learning_rate=0.05, max_depth=4,
                                       random_state=42),
        "Random Forest (main)":     RandomForestRegressor(n_estimators=300,
                                       max_depth=None, min_samples_leaf=2,
                                       random_state=42, n_jobs=-1),
    }

    best_r2, best_pipe = -999, None
    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        r2 = evaluate(name, pipe, X_test, y_test)
        if r2 > best_r2:
            best_r2, best_pipe, best_name = r2, pipe, name

    print(f"\n🏆  Best model: {best_name}  (R² = {best_r2:.4f})")

    # 3. Cross-validation on best model
    cv_scores = cross_val_score(best_pipe, X, y, cv=5, scoring="r2", n_jobs=-1)
    print(f"📊  5-fold CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 4. Feature importance (Random Forest only)
    if hasattr(best_pipe["model"], "feature_importances_"):
        ohe_features = (best_pipe["prep"]
                        .named_transformers_["cat"]["ohe"]
                        .get_feature_names_out(CATEGORICAL_FEATURES).tolist())
        all_features  = NUMERICAL_FEATURES + ohe_features
        importances   = best_pipe["model"].feature_importances_
        feat_df = (pd.DataFrame({"feature": all_features,
                                 "importance": importances})
                     .sort_values("importance", ascending=False))
        print("\n📌  Top 10 feature importances:")
        print(feat_df.head(10).to_string(index=False))

    # 5. Save
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"\n💾  Pipeline saved to '{MODEL_PATH}'")

    # Also save column lists for the Streamlit app
    meta = {
        "categorical_features": CATEGORICAL_FEATURES,
        "numerical_features":   NUMERICAL_FEATURES,
        "target":               TARGET,
    }
    joblib.dump(meta, "models/feature_meta.joblib")
    print("💾  Feature metadata saved to 'models/feature_meta.joblib'")


if __name__ == "__main__":
    train()
