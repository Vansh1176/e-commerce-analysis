"""
train_and_save_model.py
------------------------------------------------------------------------------
Training pipeline for the Car Price Prediction System (car_price_dataset.csv).

Verified schema (10,000 rows):
    Brand, Model, Year, Engine_Size, Fuel_Type, Transmission,
    Mileage, Doors, Owner_Count, Price (target)

Pipeline stages:
    1. Data Loading
    2. Data Cleaning        -> duplicates, nulls, outliers   (all explicitly marked below)
    3. Feature Engineering  -> Car_Age, Mileage_per_Year, High_Mileage, Is_Automatic
    4. Encoding & Scaling   -> LabelEncoder (categoricals) + StandardScaler (numerics)
    5. Model Training       -> Linear, Ridge, Random Forest, XGBoost, (LightGBM if installed)
    6. Evaluation           -> R², RMSE, MAE per model -> best model selected automatically
    7. Persistence          -> single .joblib bundle consumed by app.py

Run:
    python train_and_save_model.py
------------------------------------------------------------------------------
"""

import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# LightGBM is optional — the script still runs (and picks the best of the
# remaining models) if it isn't installed.
try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


# ==============================================================================
# CONFIG — matches the verified car_price_dataset.csv columns
# ==============================================================================
DATA_PATH = "car_price_dataset.csv"
MODEL_OUTPUT_PATH = "car_price_model.joblib"
TARGET_COLUMN = "Price"
RANDOM_STATE = 42
TEST_SIZE = 0.2

CATEGORICAL_COLS = ["Brand", "Model", "Fuel_Type", "Transmission"]
RAW_NUMERIC_COLS = ["Engine_Size", "Mileage", "Doors", "Owner_Count"]   # Year is consumed into Car_Age below
OUTLIER_METHOD = "iqr"     # "iqr" or "zscore" — see handle_outliers()


# ==============================================================================
# 1. DATA LOADING
# ==============================================================================
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from '{path}'")
    return df


# ==============================================================================
# 2. DATA CLEANING
# ==============================================================================
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """--- DUPLICATE HANDLING --- Detects and drops exact duplicate records."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    print(f"[Duplicates] Removed {removed} duplicate row(s) ({before} -> {len(df)})")
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """--- MISSING VALUE HANDLING --- Numeric columns -> median, categorical -> mode."""
    df = df.copy()
    for col in df.columns:
        n_missing = df[col].isnull().sum()
        if n_missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            fill_value = df[col].median()
            df[col] = df[col].fillna(fill_value)
            print(f"[Nulls] '{col}': filled {n_missing} missing value(s) with median={fill_value}")
        else:
            fill_value = df[col].mode(dropna=True)[0]
            df[col] = df[col].fillna(fill_value)
            print(f"[Nulls] '{col}': filled {n_missing} missing value(s) with mode='{fill_value}'")
    return df


def handle_outliers(df: pd.DataFrame, numeric_cols: list, method: str = "iqr") -> pd.DataFrame:
    """
    --- OUTLIER HANDLING ---
    Clips extreme values in numeric columns (including Price) rather than
    dropping rows, so we keep every record but tame extreme influence.

    method="iqr"    : clip anything outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    method="zscore" : clip anything beyond 3 standard deviations from the mean
    """
    df = df.copy()
    cols_to_treat = numeric_cols + [TARGET_COLUMN]  # also clean outliers in the target itself

    for col in cols_to_treat:
        if col not in df.columns:
            continue

        if method == "zscore":
            mean, std = df[col].mean(), df[col].std()
            lower, upper = mean - 3 * std, mean + 3 * std
        else:  # default: IQR
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

        n_clipped = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        if n_clipped > 0:
            print(f"[Outliers/{method}] '{col}': clipped {n_clipped} extreme value(s) to [{lower:.2f}, {upper:.2f}]")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Runs the full cleaning sequence: duplicates -> nulls -> outliers."""
    df = remove_duplicates(df)
    df = impute_missing(df)
    df = handle_outliers(df, RAW_NUMERIC_COLS, method=OUTLIER_METHOD)
    return df


# ==============================================================================
# 3. FEATURE ENGINEERING
# ==============================================================================
def engineer_features(df: pd.DataFrame, reference_year: int) -> pd.DataFrame:
    """
    Derives car-domain features from the raw columns:
      - Car_Age            : reference_year - Year (more predictive & interpretable than raw Year)
      - Mileage_per_Year    : average usage intensity
      - High_Mileage        : binary flag, mileage at/above the training median
      - Is_Automatic        : binary flag from Transmission
    `reference_year` is fixed at training time and stored in the model bundle
    so the app computes Car_Age the same way at inference, regardless of
    which calendar year the app is actually run in.
    """
    df = df.copy()
    df["Car_Age"] = reference_year - df["Year"]
    df["Car_Age"] = df["Car_Age"].clip(lower=0)  # guard against future-dated Year values
    df["Mileage_per_Year"] = df["Mileage"] / df["Car_Age"].replace(0, 1)
    df["Is_Automatic"] = (df["Transmission"] == "Automatic").astype(int)
    return df


# ==============================================================================
# 4. ENCODING & SCALING
# ==============================================================================
def encode_and_scale(df: pd.DataFrame, categorical_cols: list, numeric_cols: list):
    """
    Fits a LabelEncoder per categorical column and one StandardScaler across
    the continuous numeric columns. Binary flag columns (High_Mileage,
    Is_Automatic) are intentionally left un-scaled — they're already 0/1.
    Also records each categorical column's training-set mode, used as a
    fallback for unseen values at inference time.
    """
    df = df.copy()
    encoders, categorical_modes = {}, {}

    for col in categorical_cols:
        categorical_modes[col] = df[col].astype(str).mode(dropna=True)[0]
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df, encoders, scaler, categorical_modes


# ==============================================================================
# 5 & 6. MODEL TRAINING + EVALUATION
# ==============================================================================
def build_model_candidates() -> dict:
    """Every regressor we compare, per the project requirements."""
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, objective="reg:squarederror", n_jobs=-1,
        ),
    }
    if LIGHTGBM_AVAILABLE:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            random_state=RANDOM_STATE, verbosity=-1,
        )
    else:
        print("[Info] LightGBM not installed — skipping (pip install lightgbm to include it).")
    return models


def train_and_evaluate_all(models: dict, X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """Trains every candidate model and returns a comparison table (R², RMSE, MAE)."""
    rows = []
    fitted = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        rows.append({"Model": name, "R2": r2, "RMSE": rmse, "MAE": mae})
        fitted[name] = model
        print(f"{name:20s}  R2={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}")

    comparison = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
    return comparison, fitted


def compute_feature_importance(model, feature_cols: list) -> dict:
    """
    Extracts per-feature importance from the winning model so the UI can show
    an 'impact factors' card. Tree models expose feature_importances_; linear
    models expose coef_ (we use absolute, normalized values instead).
    """
    if hasattr(model, "feature_importances_"):
        raw = np.array(model.feature_importances_)
    elif hasattr(model, "coef_"):
        raw = np.abs(np.array(model.coef_))
    else:
        return {}

    if raw.sum() == 0:
        return {}
    normalized = raw / raw.sum()
    return dict(sorted(zip(feature_cols, normalized), key=lambda x: x[1], reverse=True))


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    df_raw = load_data(DATA_PATH)

    print("\n--- Cleaning ---")
    df_clean = clean_data(df_raw)

    print("\n--- Feature Engineering ---")
    reference_year = datetime.now().year
    df_feat = engineer_features(df_clean, reference_year)
    print(f"Reference year for Car_Age: {reference_year}")

    # Threshold for the High_Mileage flag, computed on cleaned training data
    # and stored in the bundle so the app applies the exact same cutoff.
    mileage_median = df_feat["Mileage"].median()
    df_feat["High_Mileage"] = (df_feat["Mileage"] >= mileage_median).astype(int)

    binary_cols = ["Is_Automatic", "High_Mileage"]
    scaled_numeric_cols = RAW_NUMERIC_COLS + ["Car_Age", "Mileage_per_Year"]

    print("\n--- Encoding & Scaling ---")
    df_encoded, encoders, scaler, categorical_modes = encode_and_scale(
        df_feat, CATEGORICAL_COLS, scaled_numeric_cols
    )

    feature_cols = CATEGORICAL_COLS + scaled_numeric_cols + binary_cols

    X = df_encoded[feature_cols]
    y = df_encoded[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print("\n--- Model Training & Evaluation ---")
    models = build_model_candidates()
    comparison, fitted_models = train_and_evaluate_all(models, X_train, y_train, X_test, y_test)
    print("\nModel comparison (sorted by R2):")
    print(comparison.to_string(index=False))

    best_model_name = comparison.iloc[0]["Model"]
    best_model = fitted_models[best_model_name]
    best_metrics = {
        "r2": float(comparison.iloc[0]["R2"]),
        "rmse": float(comparison.iloc[0]["RMSE"]),
        "mae": float(comparison.iloc[0]["MAE"]),
    }
    print(f"\nBest model: {best_model_name}  ({best_metrics})")

    feature_importance = compute_feature_importance(best_model, feature_cols)

    # For the UI's cascading Brand -> Model dropdown
    brand_model_map = (
        df_raw.groupby("Brand")["Model"].unique().apply(sorted).apply(list).to_dict()
    )

    # -------- Persist everything the Streamlit app needs for inference --------
    bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "encoders": encoders,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "categorical_cols": CATEGORICAL_COLS,
        "numeric_cols": scaled_numeric_cols,
        "binary_cols": binary_cols,
        "categorical_modes": categorical_modes,
        "reference_year": reference_year,
        "mileage_median": float(mileage_median),
        "brand_model_map": brand_model_map,
        "target_column": TARGET_COLUMN,
        "metrics": best_metrics,
        "model_comparison": comparison.to_dict(orient="records"),
        "feature_importance": feature_importance,
        "trained_at": datetime.now().isoformat(),
    }
    joblib.dump(bundle, MODEL_OUTPUT_PATH)
    print(f"\nModel bundle saved to '{MODEL_OUTPUT_PATH}'")


if __name__ == "__main__":
    main()