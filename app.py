"""
Weather Data Analysis and Prediction - Flask Backend
------------------------------------------------------
Endpoints:
  GET  /                -> Home page (renders index.html)
  POST /upload           -> Accepts a CSV file, validates it, stores it in memory,
                             returns a preview + temperature statistics as JSON
  POST /predict           -> Trains a Linear Regression model on the uploaded data
                             and returns next-30-day temperature predictions

Expected CSV columns: Date, Temperature, Humidity, WindSpeed, Rainfall
"""

import io
import traceback
from datetime import timedelta

import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from sklearn.linear_model import LinearRegression

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

# --------------------------------------------------------------------------
# In-memory store for the most recently uploaded dataset.
# For a production app you'd persist this per-session or in a database,
# but for this demo a single global dataframe keeps things simple.
# --------------------------------------------------------------------------
DATA_STORE = {"df": None}

REQUIRED_COLUMNS = ["Date", "Temperature", "Humidity", "WindSpeed", "Rainfall"]

COLUMN_ALIASES = {
    "date": ["date", "dt", "day", "timestamp", "time"],
    "temperature": ["temperature", "temp", "t", "temp_c", "temperature_c", "temperature (c)"],
    "humidity": ["humidity", "hum", "h", "humidity (%)"],
    "windspeed": ["windspeed", "wind_speed", "wind speed", "wind", "ws", "wind_speed (km/h)"],
    "rainfall": ["rainfall", "rain", "precip", "precipitation", "rf", "rainfall (mm)"]
}


def read_csv_smartly(raw_bytes: bytes) -> pd.DataFrame:
    """Read CSV bytes handling BOM, auto-detecting delimiters if needed."""
    try:
        # First try standard UTF-8-sig CSV read
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python", encoding="utf-8-sig")

    # If it resulted in a single column containing delimiters like ';' or '\t', re-parse
    if len(df.columns) == 1:
        col0 = str(df.columns[0])
        for sep in [";", "\t", "|", ","]:
            if sep in col0:
                df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, encoding="utf-8-sig")
                break

    return df


def validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns exist (with alias support) and clean the dataframe."""
    # Normalize column names (strip BOM, quotes, and whitespace)
    cleaned_cols = [c.strip().strip('\ufeff"\'').lower() for c in df.columns]
    
    # Map normalized names to original column names
    col_dict = {cleaned: orig for cleaned, orig in zip(cleaned_cols, df.columns)}

    found_map = {}
    missing = []

    for req_col, aliases in COLUMN_ALIASES.items():
        matched_orig = None
        for alias in aliases:
            if alias.lower() in col_dict:
                matched_orig = col_dict[alias.lower()]
                break
        
        canonical_name = req_col.capitalize()
        if canonical_name == "Windspeed":
            canonical_name = "WindSpeed"

        if matched_orig is not None:
            found_map[matched_orig] = canonical_name
        else:
            missing.append(canonical_name)

    if missing:
        found_cols_str = ", ".join([str(c) for c in df.columns])
        raise ValueError(
            f"Could not find required column(s): {', '.join(missing)}. "
            f"Found columns in file: [{found_cols_str}]. "
            f"Expected columns: Date, Temperature, Humidity, WindSpeed, Rainfall"
        )

    # Rename matched columns to canonical names
    df = df.rename(columns=found_map)
    df = df[REQUIRED_COLUMNS].copy()

    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().all():
        raise ValueError("Could not parse any valid date values in the 'Date' column.")

    # Coerce numeric columns
    for col in ["Temperature", "Humidity", "WindSpeed", "Rainfall"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where Date or Temperature is missing (core requirements)
    before = len(df)
    df = df.dropna(subset=["Date", "Temperature"])
    dropped = before - len(df)

    if df.empty:
        raise ValueError("No valid data rows remain after cleaning the uploaded CSV.")

    df = df.sort_values("Date").reset_index(drop=True)
    df.attrs["dropped_rows"] = dropped
    return df


@app.route("/")
def home():
    """Render the home page."""
    return render_template("index.html")


@app.route("/sample-csv")
def sample_csv():
    """Download a ready-to-use sample weather CSV file."""
    dates = pd.date_range(start="2026-06-01", periods=30, freq="D")
    sample_df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Temperature": np.round(24 + 5 * np.sin(np.linspace(0, 3, 30)) + np.random.normal(0, 1, 30), 1),
        "Humidity": np.random.randint(45, 85, 30),
        "WindSpeed": np.round(np.random.uniform(5, 25, 30), 1),
        "Rainfall": np.round(np.random.exponential(2, 30), 1)
    })
    output = io.StringIO()
    sample_df.to_csv(output, index=False)
    output.seek(0)
    return app.response_class(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=sample_weather_data.csv"}
    )


@app.route("/upload", methods=["POST"])
def upload():
    """
    Accepts a CSV file upload, validates and cleans it, stores it for later
    prediction, and returns a data preview plus temperature statistics.
    """
    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file part in the request."}), 400

        file = request.files["file"]

        if file.filename == "":
            return jsonify({"success": False, "error": "No file selected."}), 400

        if not file.filename.lower().endswith(".csv"):
            return jsonify({"success": False, "error": "Only .csv files are supported."}), 400

        try:
            raw = file.read()
            df = read_csv_smartly(raw)
        except Exception as pe:
            return jsonify({
                "success": False,
                "error": f"Could not parse the file as CSV: {str(pe)}"
            }), 400

        if df.empty:
            return jsonify({"success": False, "error": "The uploaded CSV is empty."}), 400

        try:
            df = validate_and_clean(df)
        except ValueError as ve:
            return jsonify({"success": False, "error": str(ve)}), 400

        # Store cleaned dataframe for the /predict endpoint
        DATA_STORE["df"] = df

        # Build preview (first 10 rows)
        preview = df.head(10).copy()
        preview["Date"] = preview["Date"].dt.strftime("%Y-%m-%d")
        preview_records = preview.to_dict(orient="records")

        # Temperature statistics
        stats = {
            "min": round(float(df["Temperature"].min()), 2),
            "max": round(float(df["Temperature"].max()), 2),
            "average": round(float(df["Temperature"].mean()), 2),
            "count": int(len(df)),
        }

        return jsonify({
            "success": True,
            "message": "File uploaded and validated successfully.",
            "rows_dropped": int(df.attrs.get("dropped_rows", 0)),
            "preview": preview_records,
            "stats": stats,
        })

    except Exception:
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": "An unexpected server error occurred while processing the upload."
        }), 500


@app.route("/predict", methods=["POST"])
def predict():
    """
    Trains a Linear Regression model on the uploaded weather data
    (day-index -> temperature) and predicts the next 30 days of temperature.
    """
    try:
        df = DATA_STORE.get("df")

        if df is None or df.empty:
            return jsonify({
                "success": False,
                "error": "No data available. Please upload a CSV file first."
            }), 400

        if len(df) < 2:
            return jsonify({
                "success": False,
                "error": "At least 2 valid data rows are required to train a model."
            }), 400

        # Feature: day index (0, 1, 2, ...) based on chronological order
        df = df.sort_values("Date").reset_index(drop=True)
        X = np.arange(len(df)).reshape(-1, 1)
        y = df["Temperature"].values

        model = LinearRegression()
        model.fit(X, y)

        # Predict next 30 days
        last_index = len(df) - 1
        future_X = np.arange(last_index + 1, last_index + 31).reshape(-1, 1)
        future_preds = model.predict(future_X)

        last_date = df["Date"].iloc[-1]
        future_dates = [(last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d") for i in range(30)]

        # Round predictions for cleaner display
        future_preds_rounded = [round(float(p), 2) for p in future_preds]

        # Also return historical data so the frontend can plot actual vs predicted
        historical = [
            {"date": d.strftime("%Y-%m-%d"), "temperature": round(float(t), 2)}
            for d, t in zip(df["Date"], df["Temperature"])
        ]

        return jsonify({
            "success": True,
            "message": "Prediction generated successfully.",
            "model_info": {
                "coefficient": round(float(model.coef_[0]), 4),
                "intercept": round(float(model.intercept_), 4),
                "r_squared": round(float(model.score(X, y)), 4),
            },
            "historical": historical,
            "predictions": [
                {"date": d, "predicted_temperature": p}
                for d, p in zip(future_dates, future_preds_rounded)
            ],
        })

    except Exception:
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": "An unexpected server error occurred while generating predictions."
        }), 500


@app.errorhandler(413)
def file_too_large(e):
    return jsonify({"success": False, "error": "File is too large. Maximum size is 10 MB."}), 413


@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Resource not found."}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"success": False, "error": "Internal server error."}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
