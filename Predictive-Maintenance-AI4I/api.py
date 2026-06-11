"""
api.py
======
Faz 6: Flask REST API

SCADA/ERP sistemlerinin programatik entegrasyonu için REST API.

Endpoint'ler:
    POST /predict       → Sensör verisi gönder, tahmin al
    GET  /health        → API sağlık kontrolü
    GET  /model-info    → Model versiyonu ve parametreler

Çalıştırma:
    python api.py

Örnek istek:
    curl -X POST http://localhost:5000/predict \
      -H "Content-Type: application/json" \
      -d '{"type":1,"air_temp":300.5,"proc_temp":310.2,
           "rot_speed":1350,"torque":55.2,"tool_wear":210}'
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from datetime import datetime

app = Flask(__name__)

# ─── Model yükleme ────────────────────────────────────────────────────────────
MODEL_PATH = "models/predictive_maintenance_model.pkl"
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"✅ Model yüklendi: {MODEL_PATH}")
    else:
        print(f"❌ Model bulunamadı: {MODEL_PATH}")
        print("   Önce 'python src/train.py' komutunu çalıştırın.")


def engineer_features(data: dict) -> pd.DataFrame:
    """Girdi verisine öznitelik mühendisliği uygular."""
    torque    = data.get("torque", 40.0)
    rot_speed = data.get("rot_speed", 1500)
    proc_temp = data.get("proc_temp", 310.0)
    air_temp  = data.get("air_temp", 300.0)
    tool_wear = data.get("tool_wear", 100)
    type_enc  = data.get("type", 1)  # 0=L, 1=M, 2=H

    features = {
        "Type":                       type_enc,
        "Air temperature [K]":        air_temp,
        "Process temperature [K]":    proc_temp,
        "Rotational speed [rpm]":     rot_speed,
        "Torque [Nm]":                torque,
        "Tool wear [min]":            tool_wear,
        "Power":                      torque * rot_speed,
        "Temp_Diff":                  proc_temp - air_temp,
        "Wear_Torque":                tool_wear * torque,
        "High_Wear_Flag":             int(tool_wear >= 200),
        "Low_Speed_Flag":             int(rot_speed <= 1380),
    }
    return pd.DataFrame([features])


# ─── Endpoint'ler ─────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
    """
    Sensör verisi alır, tahmin döndürür.

    Request body (JSON):
        type       : int   — 0=L, 1=M, 2=H
        air_temp   : float — Hava sıcaklığı [K]
        proc_temp  : float — Süreç sıcaklığı [K]
        rot_speed  : int   — Dönüş hızı [rpm]
        torque     : float — Tork [Nm]
        tool_wear  : int   — Takım aşınması [dk]

    Response (JSON):
        prediction : int   — 0=Normal, 1=Arıza
        probability: float — Arıza olasılığı [0-1]
        status     : str   — "NORMAL" veya "ARIZA"
        timestamp  : str   — ISO 8601 zaman damgası
    """
    if model is None:
        return jsonify({"error": "Model yüklenmedi. Önce train.py çalıştırın."}), 503

    if not request.is_json:
        return jsonify({"error": "Content-Type application/json olmalıdır."}), 400

    data = request.get_json()

    # Zorunlu alanlar
    required = ["air_temp", "proc_temp", "rot_speed", "torque", "tool_wear"]
    missing  = [f for f in required if f not in data]
    if missing:
        return jsonify({"error": f"Eksik alanlar: {missing}"}), 400

    try:
        input_df    = engineer_features(data)
        prediction  = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        return jsonify({
            "prediction":  prediction,
            "probability": round(probability, 4),
            "status":      "ARIZA" if prediction == 1 else "NORMAL",
            "timestamp":   datetime.utcnow().isoformat() + "Z",
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    """API sağlık kontrolü."""
    return jsonify({
        "status":    "ok",
        "model":     "loaded" if model is not None else "not_loaded",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    })


@app.route("/model-info", methods=["GET"])
def model_info():
    """Model versiyonu ve parametreler."""
    if model is None:
        return jsonify({"error": "Model yüklenmedi."}), 503

    params = model.get_params()
    return jsonify({
        "model_type":   model.__class__.__name__,
        "n_estimators": params.get("n_estimators"),
        "max_depth":    str(params.get("max_depth")),
        "class_weight": str(params.get("class_weight")),
        "dataset":      "AI4I 2020 Predictive Maintenance Dataset",
        "recall_test":  0.9216,
        "f1_test":      0.8849,
        "roc_auc_test": 0.9812,
    })


# ─── Çalıştır ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    print("\n🚀 API başlatılıyor: http://localhost:5000")
    print("   POST /predict    → Arıza tahmini")
    print("   GET  /health     → Sağlık kontrolü")
    print("   GET  /model-info → Model bilgisi\n")
    app.run(debug=True, port=5000)
