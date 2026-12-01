import json
from pathlib import Path
import sys

from flask import Flask, jsonify, request
import joblib
import pandas as pd
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import prepare_features

app = Flask(__name__)

MODEL_PATH = Path(__file__).with_name("best_model.pkl")
METRICS_PATH = Path(__file__).with_name("model_metrics.json")
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
if metrics["scikit_learn_version"] != sklearn.__version__:
    raise RuntimeError(
        "Model was trained with scikit-learn "
        f"{metrics['scikit_learn_version']}, but runtime has {sklearn.__version__}. "
        "Install the project's pinned deployment requirements and retrain the model."
    )
model = joblib.load(MODEL_PATH)
threshold = metrics["decision_threshold"]


def validate_request_customer(customer):
    if not isinstance(customer, dict):
        raise ValueError("Each customer must be a JSON object")
    return prepare_features(pd.DataFrame([customer]))


def make_prediction(customer_id, probabilities):
    probability = float(probabilities[1])
    prediction = probability >= threshold
    result = {
        "prediction": "SUBSCRIBE" if prediction else "NOT SUBSCRIBE",
        "probability": round(probability, 4),
        "probability_percent": f"{probability * 100:.1f}%",
        "recommendation": "CALL" if prediction else "DO NOT CALL",
    }
    if customer_id is not None:
        result["customer_id"] = customer_id
    return result


@app.route("/", methods=["GET"])
def home():
    return jsonify(
        {
            "service": "Bank Term Deposit Prediction API",
            "version": "2.0",
            "status": "running",
            "endpoints": {
                "/predict": "POST - Send customer data to get a prediction",
                "/predict_batch": "POST - Send multiple customers",
                "/health": "GET - Check service health",
            },
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": True})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400

    try:
        features = validate_request_customer(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    probabilities = model.predict_proba(features)[0]
    return jsonify(make_prediction(None, probabilities))


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("customers"), list):
        return jsonify({"error": "Request must contain a 'customers' list"}), 400
    customers = data["customers"]
    if not customers:
        return jsonify({"error": "'customers' must not be empty"}), 400

    try:
        customer_features = [
            validate_request_customer(customer) for customer in customers
        ]
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    features = pd.concat(customer_features, ignore_index=True)
    probabilities = model.predict_proba(features)
    results = [
        make_prediction(customer.get("customer_id"), probability)
        for customer, probability in zip(customers, probabilities)
    ]
    return jsonify({"results": results, "total": len(results)})


if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
