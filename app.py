"""
India Crop Yield Prediction - Flask Backend
Features: XGBoost + Random Forest, MAE/MSE/RMSE/R2, Groq AI chat
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor
import os
import json
from groq import Groq

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

# ── Config ──────────────────────────────────────────────────────────────────
GROQ_API_KEY = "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"
DATASET_PATH = os.path.join(os.path.dirname(__file__), "india_crop_yield_dataset.csv")
GROQ_MODEL   = "llama3-8b-8192"

groq_client = Groq(api_key=GROQ_API_KEY)

# ── Global state ─────────────────────────────────────────────────────────────
models        = {}
label_encoders= {}
feature_cols  = []
df_global     = None
metrics_cache = {}

# ── Categorical & numeric columns ────────────────────────────────────────────
CAT_COLS = [
    "State", "Agro_Climatic_Zone", "Crop_Type", "Crop_Variety",
    "Season", "Soil_Type", "Land_Holding_Category", "Irrigation_Source",
    "Fertilizer_Type", "Kisan_Credit_Card", "Crop_Insurance_Scheme",
    "MSP_Beneficiary"
]
DROP_COLS = ["Sample_ID"]
TARGET    = "Crop_Yield_t_ha"


def load_and_preprocess():
    global df_global, label_encoders, feature_cols

    df = pd.read_csv(DATASET_PATH)
    df_global = df.copy()

    # Drop ID column
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    # Encode categoricals
    for col in CAT_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le

    feature_cols = [c for c in df.columns if c != TARGET]
    return df


def train_models():
    global models, metrics_cache

    df = load_and_preprocess()
    X  = df[feature_cols]
    y  = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}

    # ── XGBoost ──────────────────────────────────────────────────────────────
    xgb = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    xgb.fit(X_train, y_train)
    models["xgboost"] = xgb

    xgb_pred = xgb.predict(X_test)
    results["xgboost"] = compute_metrics(y_test, xgb_pred)

    # ── Random Forest ─────────────────────────────────────────────────────────
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    models["random_forest"] = rf

    rf_pred = rf.predict(X_test)
    results["random_forest"] = compute_metrics(y_test, rf_pred)

    # Store predictions for scatter plot
    results["xgboost"]["predictions"]   = xgb_pred.tolist()
    results["random_forest"]["predictions"] = rf_pred.tolist()
    results["actual"] = y_test.tolist()

    # Feature importance
    results["xgboost"]["feature_importance"]       = dict(
        zip(feature_cols, xgb.feature_importances_.tolist())
    )
    results["random_forest"]["feature_importance"] = dict(
        zip(feature_cols, rf.feature_importances_.tolist())
    )

    metrics_cache = results
    return results


def compute_metrics(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    return {
        "MAE" : round(mae,  4),
        "MSE" : round(mse,  4),
        "RMSE": round(rmse, 4),
        "R2"  : round(r2,   4),
    }


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/train", methods=["POST"])
def api_train():
    try:
        results = train_models()
        return jsonify({"status": "success", "results": results})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    if not metrics_cache:
        return jsonify({"status": "not_trained"}), 200
    return jsonify({"status": "success", "results": metrics_cache})


@app.route("/api/dataset_info", methods=["GET"])
def api_dataset_info():
    try:
        df = pd.read_csv(DATASET_PATH)
        info = {
            "rows"   : len(df),
            "cols"   : len(df.columns),
            "columns": df.columns.tolist(),
            "target" : TARGET,
            "cat_cols": CAT_COLS,
            "numeric_cols": [c for c in df.columns if c not in CAT_COLS + DROP_COLS + [TARGET]],
            "sample_stats": {
                "yield_min" : round(df[TARGET].min(), 2),
                "yield_max" : round(df[TARGET].max(), 2),
                "yield_mean": round(df[TARGET].mean(), 2),
                "yield_std" : round(df[TARGET].std(), 2),
            },
            "crop_types"  : df["Crop_Type"].value_counts().to_dict(),
            "states"      : df["State"].value_counts().to_dict(),
            "seasons"     : df["Season"].value_counts().to_dict(),
            "yield_dist"  : df[TARGET].tolist(),
        }
        return jsonify({"status": "success", "info": info})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not models:
        return jsonify({"status": "error", "message": "Models not trained yet"}), 400

    try:
        data = request.json
        model_name = data.get("model", "xgboost")

        row = {}
        for col in feature_cols:
            val = data.get(col)
            if col in label_encoders:
                val = label_encoders[col].transform([str(val)])[0]
            row[col] = float(val) if val is not None else 0.0

        X_input = pd.DataFrame([row])
        pred = models[model_name].predict(X_input)[0]
        return jsonify({"status": "success", "prediction": round(float(pred), 4)})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    try:
        data    = request.json
        message = data.get("message", "")
        history = data.get("history", [])

        # Build a rich system context
        context = ""
        if metrics_cache:
            xgb_m = metrics_cache.get("xgboost", {})
            rf_m  = metrics_cache.get("random_forest", {})
            context = f"""
Current Model Results:
- XGBoost  → MAE: {xgb_m.get('MAE')}, MSE: {xgb_m.get('MSE')}, RMSE: {xgb_m.get('RMSE')}, R²: {xgb_m.get('R2')}
- Random Forest → MAE: {rf_m.get('MAE')}, MSE: {rf_m.get('MSE')}, RMSE: {rf_m.get('RMSE')}, R²: {rf_m.get('R2')}
"""

        system_prompt = f"""You are an expert agricultural data scientist and AI assistant specializing in India's crop yield prediction.

Dataset: India Crop Yield Dataset (201 samples, 35 features)
Target: Crop_Yield_t_ha (tonnes per hectare)
Models used: XGBoost and Random Forest (both handle mixed numeric/categorical data natively)
Categorical features: State, Agro_Climatic_Zone, Crop_Type, Crop_Variety, Season, Soil_Type, Land_Holding_Category, Irrigation_Source, Fertilizer_Type, Kisan_Credit_Card, Crop_Insurance_Scheme, MSP_Beneficiary
Numeric features: Temperature_C, Rainfall_mm, Humidity_%, Sunlight_Hours_day, Wind_Speed_kmh, Elevation_m, Soil_pH, Soil_Nitrogen_kg_ha, Soil_Phosphorus_kg_ha, Soil_Potassium_kg_ha, Soil_Organic_Carbon_%, Water_Table_Depth_m, Area_Hectares, Urea_Applied_kg_ha, DAP_Applied_kg_ha, Pesticide_Applied_lt_ha, Irrigation_Count_Season, Sowing_Delay_Days, Farm_Mechanization_%, Previous_Crop_Yield_t_ha, Year

{context}

Answer questions about crop yield prediction, model performance, agricultural insights, and how to improve yields. Be concise and practical."""

        messages = [{"role": "system", "content": system_prompt}]
        for h in history[-6:]:  # last 6 turns for context
            messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": message})

        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=800,
            temperature=0.7
        )
        reply = response.choices[0].message.content
        return jsonify({"status": "success", "reply": reply})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/feature_importance", methods=["GET"])
def api_feature_importance():
    if not metrics_cache:
        return jsonify({"status": "not_trained"}), 200
    model_name = request.args.get("model", "xgboost")
    fi = metrics_cache.get(model_name, {}).get("feature_importance", {})
    # Sort descending
    sorted_fi = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15])
    return jsonify({"status": "success", "feature_importance": sorted_fi})


if __name__ == "__main__":
    print("India Crop Yield Prediction Server starting...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000, use_reloader=False)
