# =========================================================
# TRAIN DELAY MODEL – PRODUCTION VERSION (CLEAN + FAST)
# =========================================================

import os
import json
import joblib
import logging
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier


# =========================================================
# CONFIG
# =========================================================

SEED = 42

BASE_DIR = os.path.dirname(__file__)

DATA_PATH = os.path.join(BASE_DIR, "data", "vietnam_flight_dataset_realistic_full.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

MODEL_PATH = os.path.join(MODEL_DIR, "delay_model.pkl")
COLUMN_PATH = os.path.join(MODEL_DIR, "delay_columns.json")
METRIC_PATH = os.path.join(MODEL_DIR, "delay_metrics.json")
IMPORTANCE_PATH = os.path.join(REPORT_DIR, "delay_feature_importance.png")


# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


# =========================================================
# UTIL
# =========================================================

def create_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)


def load_dataset():
    logging.info("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    logging.info(f"Dataset shape: {df.shape}")
    return df


# =========================================================
# FEATURE ENGINEERING
# =========================================================

def prepare_features(df: pd.DataFrame):

    logging.info("Creating DelayClass...")

    df["DelayClass"] = (df["DelayMinutes"] >= 15).astype(int)

    df["IsWeekend"] = (df["DayOfWeek"] >= 6).astype(int)

    y = df["DelayClass"]

    X = df.drop(columns=[
        "DelayMinutes",
        "DelayClass",
        "Price"
    ])

    logging.info("Encoding categorical...")
    X = pd.get_dummies(X)

    return X, y


# =========================================================
# TRAIN
# =========================================================

def train_model(X_train, y_train):

    logging.info("Training RandomForestClassifier...")

    model = RandomForestClassifier(
        n_estimators=180,      # 🔥 giảm 500 → nhanh hơn rất nhiều
        max_depth=22,
        min_samples_split=3,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    return model


# =========================================================
# EVALUATE
# =========================================================

def evaluate(model, X_test, y_test):

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred)
    recall = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)

    cm = confusion_matrix(y_test, pred)

    logging.info(f"Accuracy : {acc:.3f}")
    logging.info(f"Precision: {precision:.3f}")
    logging.info(f"Recall   : {recall:.3f}")
    logging.info(f"F1-score : {f1:.3f}")
    logging.info(f"AUC      : {auc:.3f}")
    logging.info(f"Confusion Matrix:\n{cm}")

    return acc, precision, recall, f1, auc


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

def save_feature_importance(model, columns):

    imp = pd.Series(model.feature_importances_, index=columns)
    imp = imp.sort_values(ascending=False).head(15)

    plt.figure(figsize=(8, 5))
    imp[::-1].plot(kind="barh")
    plt.title("Delay Feature Importance")
    plt.tight_layout()
    plt.savefig(IMPORTANCE_PATH)

    logging.info("Saved feature importance plot")


# =========================================================
# SAVE
# =========================================================

def save_artifacts(model, columns, metrics):

    joblib.dump(model, MODEL_PATH)

    with open(COLUMN_PATH, "w") as f:
        json.dump(columns.tolist(), f)

    with open(METRIC_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    logging.info("Saved model + columns + metrics")


# =========================================================
# MAIN
# =========================================================

def main():

    create_dirs()

    df = load_dataset()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=SEED
    )

    model = train_model(X_train, y_train)

    acc, precision, recall, f1, auc = evaluate(model, X_test, y_test)

    save_feature_importance(model, X.columns)

    metrics = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": float(auc)
    }

    save_artifacts(model, X.columns, metrics)

    logging.info("Training completed successfully ✅")


# =========================================================

if __name__ == "__main__":
    main()
