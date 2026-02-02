# =========================================================
# TRAIN PRICE MODEL – PRODUCTION (FIXED PATH + CLEAN)
# =========================================================

import os
import json
import joblib
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor


# =========================================================
# CONFIG
# =========================================================

SEED = 42

# 🔥 FIX: vì file nằm ROOT nên chỉ dirname 1 lần
BASE_DIR = os.path.dirname(__file__)

DATA_PATH = os.path.join(BASE_DIR, "data", "vietnam_flight_dataset_realistic_full.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

MODEL_PATH = os.path.join(MODEL_DIR, "price_model_full.pkl")
COLUMN_PATH = os.path.join(MODEL_DIR, "price_columns.json")

IMPORTANCE_PATH = os.path.join(REPORT_DIR, "price_feature_importance.png")
METRIC_PATH = os.path.join(REPORT_DIR, "price_metrics.json")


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
# FEATURE ENGINEERING (MUST MATCH APP)
# =========================================================

def feature_engineering(df):

    # 🔥 phải giống app.py
    df["IsWeekend"] = (df["DayOfWeek"] >= 6).astype(int)

    df["LogPrice"] = np.log1p(df["Price"])

    y = df["LogPrice"]

    X = df.drop(columns=["Price", "LogPrice", "DelayMinutes"])

    X = pd.get_dummies(X)

    return X, y


# =========================================================
# TRAIN
# =========================================================

def train_model(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=28,
        n_jobs=-1,
        random_state=SEED
    )

    model.fit(X_train, y_train)
    return model


# =========================================================
# EVALUATE
# =========================================================

def evaluate(model, X_test, y_test):

    pred_log = model.predict(X_test)

    pred = np.expm1(pred_log)
    true = np.expm1(y_test)

    mae = mean_absolute_error(true, pred)
    r2 = r2_score(true, pred)

    logging.info(f"MAE: {int(mae)} VND")
    logging.info(f"R2 : {round(r2,3)}")

    return mae, r2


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

    X, y = feature_engineering(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    model = train_model(X_train, y_train)

    mae, r2 = evaluate(model, X_test, y_test)

    metrics = {
        "mae": int(mae),
        "r2": round(r2, 3)
    }

    save_artifacts(model, X.columns, metrics)

    logging.info("Training completed successfully ✅")


# =========================================================

if __name__ == "__main__":
    main()
