# =========================================================
# TRAIN PRICE MODEL – PRODUCTION VERSION (CLEAN + FAST)
# =========================================================

import os
import json
import joblib
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor


# =========================================================
# CONFIG
# =========================================================

SEED = 42

BASE_DIR = os.path.dirname(__file__)

DATA_PATH = os.path.join(BASE_DIR, "data", "vietnam_flight_dataset_realistic_full.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

MODEL_PATH = os.path.join(MODEL_DIR, "price_model.pkl")
COLUMN_PATH = os.path.join(MODEL_DIR, "price_columns.json")
METRIC_PATH = os.path.join(MODEL_DIR, "price_metrics.json")
IMPORTANCE_PATH = os.path.join(REPORT_DIR, "price_feature_importance.png")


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

    logging.info("Removing outliers...")

    q_low = df["Price"].quantile(0.01)
    q_hi = df["Price"].quantile(0.99)
    df = df[(df["Price"] > q_low) & (df["Price"] < q_hi)]

    # 🔥 weekend feature (quan trọng)
    df["IsWeekend"] = (df["DayOfWeek"] >= 6).astype(int)

    # log transform
    df["LogPrice"] = np.log1p(df["Price"])

    y = df["LogPrice"]

    X = df.drop(columns=[
        "Price",
        "LogPrice",
        "DelayMinutes"
    ])

    logging.info("Encoding categorical...")
    X = pd.get_dummies(X)

    return X, y


# =========================================================
# TRAIN
# =========================================================

def train_model(X_train, y_train):

    logging.info("Training RandomForest...")

    model = RandomForestRegressor(
        n_estimators=180,   # 🔥 giảm từ 500 → nhanh hơn rất nhiều
        max_depth=28,
        min_samples_split=3,
        random_state=SEED,
        n_jobs=-1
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
    rmse = mean_squared_error(true, pred) ** 0.5
    r2 = r2_score(true, pred)
    mape = np.mean(np.abs((true - pred) / true)) * 100

    logging.info(f"MAE  : {int(mae):,} VND")
    logging.info(f"RMSE : {int(rmse):,} VND")
    logging.info(f"MAPE : {round(mape,2)}%")
    logging.info(f"R2   : {round(r2,4)}")

    return mae, rmse, r2, mape


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

def save_feature_importance(model, columns):

    imp = pd.Series(model.feature_importances_, index=columns)
    imp = imp.sort_values(ascending=False).head(15)

    plt.figure(figsize=(8, 5))
    imp[::-1].plot(kind="barh")
    plt.title("Price Feature Importance")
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
        random_state=SEED
    )

    model = train_model(X_train, y_train)

    mae, rmse, r2, mape = evaluate(model, X_test, y_test)

    save_feature_importance(model, X.columns)

    metrics = {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape)
    }

    save_artifacts(model, X.columns, metrics)

    logging.info("Training completed successfully ✅")


# =========================================================

if __name__ == "__main__":
    main()
