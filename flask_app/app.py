"""
PriceIQ — Car Valuation API (Flask)

Standalone full-stack replacement for the Streamlit app. Serves the HTML/CSS/
JS frontend (templates/ + static/) and exposes two JSON endpoints:

    GET  /get_options   -> brands, brand->model map, fuel types, transmissions,
                           doors/owner-count choices, year bounds
    POST /predict        -> { predicted_price, price_range, warnings }

All feature engineering / encoding / scaling logic is a direct port of
train_and_save_model.py's single-row inference path — nothing about the
model or preprocessing changed, only the delivery mechanism.

Run:
    python app.py
    -> http://127.0.0.1:5000 (Opens automatically in browser)
------------------------------------------------------------------------------
"""

from datetime import datetime
from threading import Timer
import webbrowser

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

# ==============================================================================
# CONFIG
# ==============================================================================
MODEL_PATH = "car_price_model.joblib"
DOORS_OPTIONS = [2, 3, 4, 5]
OWNER_COUNT_OPTIONS = [1, 2, 3, 4, 5]
YEAR_MIN = 1990
PORT = 5000

app = Flask(__name__)

# Loaded once at startup — reused across every request.
try:
    BUNDLE = joblib.load(MODEL_PATH)
except FileNotFoundError:
    BUNDLE = None


# ==============================================================================
# AUTOMATIC BROWSER OPENER
# ==============================================================================
def open_browser():
    """Opens the local server web page automatically once Flask starts."""
    webbrowser.open_new(f"http://127.0.0.1:{PORT}/")


# ==============================================================================
# FEATURE ENGINEERING & PREPROCESSING
# ==============================================================================
def engineer_single_row(raw: dict, bundle: dict) -> pd.DataFrame:
    """
    Derives Car_Age, Mileage_per_Year, Is_Automatic, and High_Mileage using
    the SAME reference year and mileage threshold captured at training time.
    """
    row = raw.copy()
    reference_year = bundle["reference_year"]
    mileage_median = bundle["mileage_median"]

    car_age = max(reference_year - int(row["Year"]), 0)
    row["Car_Age"] = car_age
    row["Mileage_per_Year"] = row["Mileage"] / (car_age if car_age > 0 else 1)
    row["Is_Automatic"] = int(row["Transmission"] == "Automatic")
    row["High_Mileage"] = int(row["Mileage"] >= mileage_median)

    row.pop("Year", None)  # raw Year is superseded by Car_Age in the model's feature set
    return pd.DataFrame([row])


def safe_label_encode(value, col: str, encoders: dict, categorical_modes: dict, warnings: list) -> int:
    """
    Encodes a categorical value with the fitted LabelEncoder for that column.
    Falls back to the training-set mode for unseen labels.
    """
    le = encoders[col]
    value = str(value)
    if value not in le.classes_:
        fallback = categorical_modes.get(col, le.classes_[0])
        warnings.append(
            f"'{value}' was not seen during training for {col} — "
            f"used the most common training value ('{fallback}') instead."
        )
        value = fallback if fallback in le.classes_ else le.classes_[0]
    return int(le.transform([value])[0])


def prepare_inference_row(raw_inputs: dict, bundle: dict, warnings: list) -> pd.DataFrame:
    """
    Full inference-time preprocessing: engineer features -> label-encode
    categoricals -> scale numerics -> reorder columns to match X_train.
    """
    df_row = engineer_single_row(raw_inputs, bundle)

    encoders = bundle["encoders"]
    categorical_modes = bundle["categorical_modes"]
    scaler = bundle["scaler"]
    numeric_cols = bundle["numeric_cols"]
    feature_cols = bundle["feature_cols"]

    for col in bundle["categorical_cols"]:
        if col in df_row.columns:
            df_row[col] = safe_label_encode(df_row[col].iloc[0], col, encoders, categorical_modes, warnings)

    numeric_present = [c for c in numeric_cols if c in df_row.columns]
    df_row[numeric_present] = scaler.transform(df_row[numeric_present])

    for col in feature_cols:
        if col not in df_row.columns:
            df_row[col] = 0

    return df_row[feature_cols]


# ==============================================================================
# VALIDATION
# ==============================================================================
REQUIRED_FIELDS = [
    "Brand", "Model", "Year", "Engine_Size", "Fuel_Type",
    "Transmission", "Mileage", "Doors", "Owner_Count",
]


def validate_payload(payload: dict):
    """Returns an error message string, or None if the payload is valid."""
    if not payload:
        return "Request body must be JSON."
    missing = [f for f in REQUIRED_FIELDS if f not in payload or payload[f] in (None, "")]
    if missing:
        return f"Missing required field(s): {', '.join(missing)}"
    try:
        float(payload["Year"])
        float(payload["Engine_Size"])
        float(payload["Mileage"])
        float(payload["Doors"])
        float(payload["Owner_Count"])
    except (TypeError, ValueError):
        return "Year, Engine_Size, Mileage, Doors, and Owner_Count must be numeric."
    return None


# ==============================================================================
# ROUTES — PAGES
# ==============================================================================
@app.route("/")
def index():
    return render_template("index.html")


# ==============================================================================
# ROUTES — API
# ==============================================================================
@app.route("/get_options", methods=["GET"])
def get_options():
    """Returns options and parameters for frontend form dropdowns."""
    if BUNDLE is None:
        return jsonify({"error": f"Model bundle '{MODEL_PATH}' not found on the server."}), 503

    encoders = BUNDLE["encoders"]
    return jsonify({
        "brands": sorted(encoders["Brand"].classes_.tolist()),
        "brand_model_map": BUNDLE.get("brand_model_map", {}),
        "fuel_types": sorted(encoders["Fuel_Type"].classes_.tolist()),
        "transmissions": sorted(encoders["Transmission"].classes_.tolist()),
        "doors_options": DOORS_OPTIONS,
        "owner_count_options": OWNER_COUNT_OPTIONS,
        "year_min": YEAR_MIN,
        "year_max": datetime.now().year,
    })


@app.route("/predict", methods=["POST"])
def predict():
    """Accepts a single car's details as JSON and returns a predicted price."""
    if BUNDLE is None:
        return jsonify({"error": f"Model bundle '{MODEL_PATH}' not found on the server."}), 503

    payload = request.get_json(silent=True)
    error = validate_payload(payload)
    if error:
        return jsonify({"error": error}), 400

    raw_inputs = {
        "Brand": payload["Brand"],
        "Model": payload["Model"],
        "Year": payload["Year"],
        "Engine_Size": float(payload["Engine_Size"]),
        "Fuel_Type": payload["Fuel_Type"],
        "Transmission": payload["Transmission"],
        "Mileage": float(payload["Mileage"]),
        "Doors": float(payload["Doors"]),
        "Owner_Count": float(payload["Owner_Count"]),
    }

    warnings = []
    try:
        X_row = prepare_inference_row(raw_inputs, BUNDLE, warnings)
        prediction = float(BUNDLE["model"].predict(X_row)[0])
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    mae = BUNDLE.get("metrics", {}).get("mae", 100)
    return jsonify({
        "predicted_price": round(prediction, 2),
        "price_range": {
            "low": round(max(prediction - mae, 0), 2),
            "high": round(prediction + mae, 2),
        },
        "warnings": warnings,
    })


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
if __name__ == "__main__":
    # Schedule browser launch 1.2 seconds after server boots up
    Timer(1.2, open_browser).start()
    
    # Run Flask Application
    app.run(port=PORT, debug=True, use_reloader=False)