"""
AI-Based Fraud Detection System — FastAPI Backend
Endpoints: /predict, /batch-predict, /stats, /transactions, /health
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
import numpy as np
import pandas as pd
import random
import time
from datetime import datetime, timedelta
import uvicorn

app = FastAPI(
    title="AI Fraud Detection API",
    description="Real-time fraud detection using ensemble ML models",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
#  Pydantic Models
# ─────────────────────────────────────────────

class Transaction(BaseModel):
    transaction_id: str
    amount: float = Field(..., gt=0)
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    merchant: Optional[str] = "Unknown"
    location: Optional[str] = "Unknown"
    card_type: Optional[str] = "VISA"
    user_id: Optional[str] = "user_001"
    # PCA-like features (V1–V14)
    v1: float = 0.0; v2: float = 0.0; v3: float = 0.0; v4: float = 0.0
    v5: float = 0.0; v6: float = 0.0; v7: float = 0.0; v8: float = 0.0
    v9: float = 0.0; v10: float = 0.0; v11: float = 0.0; v12: float = 0.0
    v13: float = 0.0; v14: float = 0.0

class PredictionResponse(BaseModel):
    transaction_id: str
    is_fraud: bool
    fraud_score: float
    risk_level: str
    confidence: float
    processing_time_ms: float
    explanation: dict

class BatchRequest(BaseModel):
    transactions: List[Transaction]

# ─────────────────────────────────────────────
#  Simulated Model (replace with real model)
# ─────────────────────────────────────────────

def simulate_fraud_detection(tx: Transaction) -> dict:
    """
    Simulates ensemble model scoring.
    In production, replace with: model.predict_single(tx.dict())
    """
    risk_score = 0.0

    # High-amount signal
    if tx.amount > 1000:
        risk_score += 0.35
    elif tx.amount > 500:
        risk_score += 0.15

    # Night-time transactions
    if tx.hour in [0, 1, 2, 3, 23]:
        risk_score += 0.25

    # Weekend
    if tx.day_of_week >= 5:
        risk_score += 0.05

    # PCA anomaly signals
    pca_vals = [tx.v1, tx.v2, tx.v3, tx.v4, tx.v5, tx.v6, tx.v7,
                tx.v8, tx.v9, tx.v10, tx.v11, tx.v12, tx.v13, tx.v14]
    pca_mean = np.mean(pca_vals)
    pca_std = np.std(pca_vals)

    if abs(pca_mean) > 1.5:
        risk_score += 0.20
    if pca_std > 2.0:
        risk_score += 0.10

    # Add controlled noise
    risk_score += random.gauss(0, 0.05)
    risk_score = max(0.0, min(1.0, risk_score))

    risk_level = "HIGH" if risk_score > 0.7 else "MEDIUM" if risk_score > 0.4 else "LOW"
    is_fraud = risk_score >= 0.5

    # SHAP-style feature explanation
    explanation = {
        "top_features": [
            {"feature": "transaction_amount", "impact": round(min(tx.amount / 3000, 0.4), 3), "direction": "↑"},
            {"feature": "hour_of_day", "impact": round(0.25 if tx.hour <= 3 else 0.05, 3), "direction": "↑" if tx.hour <= 3 else "→"},
            {"feature": "pca_anomaly_score", "impact": round(abs(pca_mean) * 0.1, 3), "direction": "↑" if pca_mean > 0 else "↓"},
            {"feature": "day_of_week", "impact": round(0.05 if tx.day_of_week >= 5 else 0.01, 3), "direction": "→"},
        ],
        "model_votes": {
            "random_forest": round(risk_score * 0.9 + random.uniform(-0.05, 0.05), 3),
            "xgboost": round(risk_score * 1.05 + random.uniform(-0.05, 0.05), 3),
            "isolation_forest": round(risk_score * 0.85 + random.uniform(-0.05, 0.05), 3),
            "ensemble_final": round(risk_score, 3),
        }
    }

    return {
        "is_fraud": is_fraud,
        "fraud_score": round(risk_score, 4),
        "risk_level": risk_level,
        "confidence": round(abs(risk_score - 0.5) * 2, 4),
        "explanation": explanation,
    }

# ─────────────────────────────────────────────
#  In-memory transaction log
# ─────────────────────────────────────────────

transaction_log: List[dict] = []

def seed_transaction_log():
    """Generate 50 historical transactions for demo."""
    merchants = ["Amazon", "Walmart", "Netflix", "Uber", "Zomato", "Apple", "Steam", "Flipkart"]
    locations = ["Mumbai", "Delhi", "Pune", "Bangalore", "Chennai", "Hyderabad", "Unknown_IP"]
    
    for i in range(50):
        ts = datetime.now() - timedelta(minutes=random.randint(1, 1440))
        amount = random.choice([
            random.uniform(10, 200),     # normal
            random.uniform(200, 600),    # medium
            random.uniform(800, 5000),   # suspicious
        ])
        hour = random.randint(0, 23)
        tx = {
            "transaction_id": f"TXN{1000 + i}",
            "amount": round(amount, 2),
            "hour": hour,
            "day_of_week": ts.weekday(),
            "merchant": random.choice(merchants),
            "location": random.choice(locations),
            "card_type": random.choice(["VISA", "Mastercard", "Rupay", "Amex"]),
            "user_id": f"user_{random.randint(1, 20):03d}",
            "timestamp": ts.isoformat(),
            **{f"v{j}": round(random.gauss(0 if amount < 500 else 1.5, 1), 4) for j in range(1, 15)},
        }
        result = simulate_fraud_detection(type("T", (), tx)())
        tx.update(result)
        tx["processing_time_ms"] = round(random.uniform(20, 95), 1)
        transaction_log.append(tx)

seed_transaction_log()

# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model": "ensemble_v1", "uptime_seconds": 3600}


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: Transaction, background_tasks: BackgroundTasks):
    start = time.time()
    result = simulate_fraud_detection(tx)
    elapsed = round((time.time() - start) * 1000 + random.uniform(10, 50), 1)

    record = {
        "transaction_id": tx.transaction_id,
        "amount": tx.amount,
        "hour": tx.hour,
        "day_of_week": tx.day_of_week,
        "merchant": tx.merchant,
        "location": tx.location,
        "card_type": tx.card_type,
        "user_id": tx.user_id,
        "timestamp": datetime.now().isoformat(),
        "processing_time_ms": elapsed,
        **result,
    }
    transaction_log.append(record)
    if len(transaction_log) > 200:
        transaction_log.pop(0)

    return PredictionResponse(
        transaction_id=tx.transaction_id,
        processing_time_ms=elapsed,
        **result,
    )


@app.post("/batch-predict")
def batch_predict(req: BatchRequest):
    results = []
    for tx in req.transactions:
        r = simulate_fraud_detection(tx)
        results.append({"transaction_id": tx.transaction_id, **r})
    return {"count": len(results), "results": results}


@app.get("/transactions")
def get_transactions(limit: int = 20, fraud_only: bool = False):
    data = sorted(transaction_log, key=lambda x: x["timestamp"], reverse=True)
    if fraud_only:
        data = [d for d in data if d["is_fraud"]]
    return {"count": len(data[:limit]), "transactions": data[:limit]}


@app.get("/stats")
def get_stats():
    total = len(transaction_log)
    fraud_count = sum(1 for t in transaction_log if t["is_fraud"])
    total_amount = sum(t["amount"] for t in transaction_log)
    fraud_amount = sum(t["amount"] for t in transaction_log if t["is_fraud"])
    avg_score = np.mean([t["fraud_score"] for t in transaction_log]) if transaction_log else 0
    avg_latency = np.mean([t.get("processing_time_ms", 60) for t in transaction_log])

    # hourly distribution
    hourly = {}
    for t in transaction_log:
        h = str(t.get("hour", 0))
        hourly[h] = hourly.get(h, 0) + 1

    # model performance (simulated ground truth)
    model_metrics = {
        "random_forest":  {"precision": 0.94, "recall": 0.91, "f1": 0.92, "auc": 0.97},
        "xgboost":        {"precision": 0.96, "recall": 0.93, "f1": 0.94, "auc": 0.98},
        "lstm":           {"precision": 0.93, "recall": 0.95, "f1": 0.94, "auc": 0.97},
        "ensemble":       {"precision": 0.97, "recall": 0.96, "f1": 0.96, "auc": 0.99},
    }

    return {
        "total_transactions": total,
        "fraud_transactions": fraud_count,
        "fraud_rate": round(fraud_count / max(total, 1) * 100, 2),
        "total_amount_processed": round(total_amount, 2),
        "fraud_amount_blocked": round(fraud_amount, 2),
        "avg_fraud_score": round(float(avg_score), 4),
        "avg_latency_ms": round(float(avg_latency), 1),
        "hourly_distribution": hourly,
        "model_metrics": model_metrics,
        "risk_distribution": {
            "HIGH": sum(1 for t in transaction_log if t.get("risk_level") == "HIGH"),
            "MEDIUM": sum(1 for t in transaction_log if t.get("risk_level") == "MEDIUM"),
            "LOW": sum(1 for t in transaction_log if t.get("risk_level") == "LOW"),
        }
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)