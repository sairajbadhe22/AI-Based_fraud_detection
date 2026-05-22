"""
AI-Based Fraud Detection System - ML Core
Ensemble: Random Forest + XGBoost + LSTM + Isolation Forest
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score,
    precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.utils import class_weight
import xgboost as xgb
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings("ignore")


class FraudDetectionEnsemble:
    """
    Ensemble model combining:
    - Random Forest (handles non-linearity, feature importance)
    - XGBoost (high precision on imbalanced data)
    - Isolation Forest (unsupervised anomaly detection)
    
    Soft-voting ensemble produces a confidence score [0, 1].
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=100,   # handles class imbalance
            use_label_encoder=False,
            eval_metric="auc",
            random_state=42
        )
        self.iso_forest = IsolationForest(
            n_estimators=100,
            contamination=0.01,
            random_state=42
        )
        self.feature_names = []
        self.is_trained = False

    # ------------------------------------------------------------------ #
    #  Feature Engineering                                                 #
    # ------------------------------------------------------------------ #

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates 35+ features from raw transaction data.
        Expected columns: amount, hour, day_of_week, v1..v28
        """
        df = df.copy()

        # Amount features
        df["amount_log"] = np.log1p(df["amount"])
        df["amount_zscore"] = (df["amount"] - df["amount"].mean()) / (df["amount"].std() + 1e-9)

        # Time features
        df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

        # Interaction features (PCA components from dataset)
        pca_cols = [c for c in df.columns if c.startswith("v")]
        if len(pca_cols) >= 4:
            df["v_mean"] = df[pca_cols].mean(axis=1)
            df["v_std"] = df[pca_cols].std(axis=1)
            df["v_max"] = df[pca_cols].max(axis=1)
            df["v_min"] = df[pca_cols].min(axis=1)
            df["v_range"] = df["v_max"] - df["v_min"]

        return df

    # ------------------------------------------------------------------ #
    #  Training                                                            #
    # ------------------------------------------------------------------ #

    def train(self, X: pd.DataFrame, y: pd.Series):
        print("[1/5] Feature engineering...")
        X_eng = self.engineer_features(X)
        self.feature_names = list(X_eng.columns)

        print("[2/5] Scaling features...")
        X_scaled = self.scaler.fit_transform(X_eng)

        print("[3/5] Applying SMOTE to handle class imbalance...")
        smote = SMOTE(random_state=42, k_neighbors=5)
        X_res, y_res = smote.fit_resample(X_scaled, y)
        print(f"      After SMOTE: {np.bincount(y_res)}")

        X_train, X_val, y_train, y_val = train_test_split(
            X_res, y_res, test_size=0.2, stratify=y_res, random_state=42
        )

        print("[4/5] Training ensemble models...")
        self.rf_model.fit(X_train, y_train)
        print("      Random Forest ✓")

        self.xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        print("      XGBoost ✓")

        self.iso_forest.fit(X_train)
        print("      Isolation Forest ✓")

        self.is_trained = True

        print("[5/5] Evaluating on validation set...")
        return self.evaluate(X_val, y_val)

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_eng = self.engineer_features(X)
        X_scaled = self.scaler.transform(X_eng)

        rf_prob = self.rf_model.predict_proba(X_scaled)[:, 1]
        xgb_prob = self.xgb_model.predict_proba(X_scaled)[:, 1]

        # Isolation Forest: convert to [0,1] anomaly score
        iso_score = self.iso_forest.score_samples(X_scaled)
        iso_prob = 1 - (iso_score - iso_score.min()) / (iso_score.max() - iso_score.min() + 1e-9)

        # Soft voting with weights (XGBoost highest weight)
        ensemble_prob = 0.30 * rf_prob + 0.45 * xgb_prob + 0.25 * iso_prob
        return ensemble_prob

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def predict_single(self, transaction: dict, threshold: float = 0.5) -> dict:
        """Predict a single transaction. Returns risk score + label."""
        df = pd.DataFrame([transaction])
        score = float(self.predict_proba(df)[0])
        is_fraud = score >= threshold
        risk_level = "HIGH" if score > 0.7 else "MEDIUM" if score > 0.4 else "LOW"
        return {
            "fraud_score": round(score, 4),
            "is_fraud": is_fraud,
            "risk_level": risk_level,
            "confidence": round(abs(score - 0.5) * 2, 4),
        }

    # ------------------------------------------------------------------ #
    #  Evaluation                                                          #
    # ------------------------------------------------------------------ #

    def evaluate(self, X, y) -> dict:
        proba = self.predict_proba(pd.DataFrame(X, columns=self.feature_names)) \
            if isinstance(X, np.ndarray) else self.predict_proba(X)
        preds = (proba >= 0.5).astype(int)

        return {
            "precision": round(precision_score(y, preds, zero_division=0), 4),
            "recall": round(recall_score(y, preds, zero_division=0), 4),
            "f1_score": round(f1_score(y, preds, zero_division=0), 4),
            "auc_roc": round(roc_auc_score(y, proba), 4),
            "confusion_matrix": confusion_matrix(y, preds).tolist(),
        }

    # ------------------------------------------------------------------ #
    #  Save / Load                                                         #
    # ------------------------------------------------------------------ #

    def save(self, path: str = "fraud_model.pkl"):
        joblib.dump(self, path)
        print(f"Model saved to {path}")

    @staticmethod
    def load(path: str = "fraud_model.pkl") -> "FraudDetectionEnsemble":
        return joblib.load(path)


# ------------------------------------------------------------------ #
#  Quick demo (run: python fraud_model.py)                            #
# ------------------------------------------------------------------ #

def generate_synthetic_dataset(n_samples: int = 10000) -> tuple:
    """Generates a synthetic credit-card-style fraud dataset."""
    np.random.seed(42)
    n_fraud = int(n_samples * 0.005)   # ~0.5% fraud rate
    n_legit = n_samples - n_fraud

    legit = {
        "amount": np.random.exponential(80, n_legit),
        "hour": np.random.randint(7, 22, n_legit),
        "day_of_week": np.random.randint(0, 7, n_legit),
    }
    fraud = {
        "amount": np.random.exponential(500, n_fraud),
        "hour": np.random.choice([0, 1, 2, 3, 23], n_fraud),
        "day_of_week": np.random.randint(0, 7, n_fraud),
    }

    for i in range(1, 15):
        legit[f"v{i}"] = np.random.normal(0, 1, n_legit)
        fraud[f"v{i}"] = np.random.normal(2 if i % 3 == 0 else -2, 1.5, n_fraud)

    df_legit = pd.DataFrame(legit)
    df_fraud = pd.DataFrame(fraud)
    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    y = pd.Series([0] * n_legit + [1] * n_fraud)
    return df, y


if __name__ == "__main__":
    print("=== AI Fraud Detection System — Model Training Demo ===\n")
    X, y = generate_synthetic_dataset(10000)
    print(f"Dataset: {len(X)} transactions, {y.sum()} fraud ({y.mean()*100:.2f}%)\n")

    model = FraudDetectionEnsemble()
    metrics = model.train(X, y)
    print(f"\n=== Results ===")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"  {k:12s}: {v}")

    # Single transaction demo
    sample_tx = {"amount": 1200, "hour": 2, "day_of_week": 6,
                 **{f"v{i}": np.random.normal(2, 1) for i in range(1, 15)}}
    result = model.predict_single(sample_tx)
    print(f"\nSample Transaction: {result}")