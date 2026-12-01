# Fraud Detection API

A FastAPI service for real-time transaction fraud detection. It scores each transaction with an ensemble of a Transformer classifier and XGBoost (weighted 0.6 / 0.4), and returns a fraud probability with a risk level.

## Features

- `POST /predict` — score one transaction
- `POST /predict/batch` — score a list of transactions
- `GET /health` — health check
- Risk levels: SAFE, LOW, MEDIUM, HIGH, CRITICAL
- Docker-ready (port 8080)

Two sets of models are included, chosen with the `dataset` field:

| `dataset` | Data | Input features |
|---|---|---|
| `ieee` (default) | IEEE-CIS Fraud Detection | 358 |
| `ulb` | ULB Credit Card Fraud | 30 |

A request with the wrong number of features or an unknown dataset gets a 422 error. LightGBM models (`lgb_*.txt`) are included as trained baselines but are not used by the API.

## Run locally

```bash
pip install -r requirements.txt
python main.py
```

Or with Docker:

```bash
docker build -t fraud-detection-api .
docker run -p 8080:8080 fraud-detection-api
```

Interactive docs: http://localhost:8080/docs

## Example request

```json
POST /predict
{
  "features": [0.0, 1.2, ...],
  "dataset": "ulb",
  "threshold": 0.5
}
```

Response:

```json
{
  "is_fraud": false,
  "fraud_probability": 0.0731,
  "risk_level": "SAFE",
  "inference_time_ms": 4.12,
  "model_used": "Transformer+XGBoost Ensemble (ulb)"
}
```

## Tech stack

Python · FastAPI · PyTorch · XGBoost · Docker
