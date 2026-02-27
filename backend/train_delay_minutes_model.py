# =========================================================
# TRAIN DELAY MINUTES MODEL – PRODUCTION (FIXED & CLEAN)
# =========================================================

import os
import json
import joblib
import logging
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor


# =========================================================
# CONFIG
# =========================================================

SEED = 42

# 🔥 FIX: file nằm ROOT → chỉ dirname 1 lần
BASE_DIR = os.path.dirname(__file__)

DATA_PATH = os.path.join(BASE_DIR, "data", "vietnam_flight_dataset_realistic_full.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

MODEL_PATH = os.path.join(MODEL_DIR, "delay_minutes_model.pkl")
COLUMN_PATH = os.path.join(MODEL_DIR, "delay_columns.json")
IMPORTANCE_PATH = os.path.join(REPORT_DIR, "delay_feature_importance.png")
METRIC_PATH = os.path.join(REPORT_DIR, "delay_metrics.json")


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
# FEATURE ENGINEERING (MUST MATCH APP.PY)
# =========================================================

def prepare_features(df: pd.DataFrame):

    # 🔥 thêm giống app.py để tránh mismatch
    df["IsWeekend"] = (df["DayOfWeek"] >= 6).astype(int)

    y = df["DelayMinutes"]

    X = df.drop(columns=["DelayMinutes", "Price"])

    X = pd.get_dummies(X)

    return X, y


# =========================================================
# TRAIN
# =========================================================

def train_model(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=22,
        n_jobs=-1,
        random_state=SEED
    )

    model.fit(X_train, y_train)

    return model


# =========================================================
# EVALUATE
# =========================================================

def evaluate(model, X_test, y_test):

    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    logging.info(f"MAE: {round(mae,2)} minutes")
    logging.info(f"R2 : {round(r2,3)}")

    return mae, r2


# =========================================================
# CROSS VALIDATION (LIGHT)
# =========================================================

def cross_validate(model, X, y):

    scores = cross_val_score(
        model,
        X,
        y,
        cv=3,   # 🔥 giảm còn 3 cho nhanh
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    return -scores.mean()


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

def save_feature_importance(model, columns):

    imp = pd.Series(model.feature_importances_, index=columns)
    imp = imp.sort_values(ascending=False).head(15)

    plt.figure(figsize=(8, 5))
    imp[::-1].plot(kind="barh")
    plt.tight_layout()
    plt.savefig(IMPORTANCE_PATH)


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

    mae, r2 = evaluate(model, X_test, y_test)

    cv_mae = cross_validate(model, X, y)

    save_feature_importance(model, X.columns)

    metrics = {
        "mae": round(mae, 2),
        "r2": round(r2, 3),
        "cv_mae": round(cv_mae, 2)
    }

    save_artifacts(model, X.columns, metrics)

    logging.info("Training completed successfully ✅")


# =========================================================

if __name__ == "__main__":
    main()
