# =========================================================
# ✈ VIETNAM FLIGHT AI — PRODUCTION READY (FAST + STABLE)
# =========================================================

import os
import math
import json
import joblib
import requests
import streamlit as st
import pandas as pd
from datetime import datetime


# =========================================================
# CONFIG
# =========================================================

BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "models")

WEATHER_API_KEY = ""   # optional

st.set_page_config(page_title="Vietnam Flight AI", layout="centered")


# =========================================================
# 🚀 LOAD MODELS (SAFE + CACHE)
# =========================================================

@st.cache_resource
def load_models():

    def safe_load(path):
        try:
            return joblib.load(path)
        except:
            return None

    def safe_json(path):
        try:
            with open(path) as f:
                return json.load(f)
        except:
            return []

    return (
        safe_load(os.path.join(MODEL_DIR, "price_model_full.pkl")),
        safe_load(os.path.join(MODEL_DIR, "delay_model.pkl")),
        safe_load(os.path.join(MODEL_DIR, "delay_minutes_model.pkl")),
        safe_json(os.path.join(MODEL_DIR, "price_columns.json")),
        safe_json(os.path.join(MODEL_DIR, "delay_columns.json")),
    )


price_model, delay_model, delay_reg_model, price_cols, delay_cols = load_models()


# =========================================================
# WEATHER (CACHE)
# =========================================================

@st.cache_data(ttl=600)
def get_weather(city):

    if not WEATHER_API_KEY:
        return 30, "clear"

    try:
        url = (
            "https://api.openweathermap.org/data/2.5/weather"
            f"?q={city}&appid={WEATHER_API_KEY}&units=metric"
        )

        r = requests.get(url, timeout=4).json()
        return r["main"]["temp"], r["weather"][0]["main"]

    except:
        return 30, "clear"


# =========================================================
# DATA
# =========================================================

COORDS = {
    "Hanoi": (21.2187, 105.804),
    "Da Nang": (16.0439, 108.199),
    "Ho Chi Minh": (10.8188, 106.6519),
    "Quang Ninh": (21.1210, 107.4150),
    "Phu Quoc": (10.1698, 103.993),
    "Can Tho": (10.0851, 105.711),
}

AIRPORTS = {
    "HAN - Nội Bài": "Hanoi",
    "DAD - Đà Nẵng": "Da Nang",
    "SGN - Tân Sơn Nhất": "Ho Chi Minh",
    "VDO - Vân Đồn": "Quang Ninh",
    "PQC - Phú Quốc": "Phu Quoc",
    "VCA - Cần Thơ": "Can Tho",
}

AIRLINES = [
    "Vietnam Airlines",
    "Vietjet Air",
    "Bamboo Airways",
    "Pacific Airlines"
]

SEATS = ["Economy", "Premium Economy", "Business", "First"]


# =========================================================
# HELPERS
# =========================================================

def distance_km(a, b):

    lat1, lon1 = COORDS[a]
    lat2, lon2 = COORDS[b]

    R = 6371

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    x = (
        math.sin(dlat/2)**2 +
        math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon/2)**2
    )

    return int(R * 2 * math.asin(math.sqrt(x)))


def build_base_dict(airline, src, dst, date, hour, seat):

    return {
        "Airline": airline,
        "Source": src,
        "Destination": dst,
        "Distance_km": distance_km(src, dst),
        "Dep_hour": hour,
        "Month": date.month,
        "DayOfWeek": date.weekday(),
        "SeatClass": seat,
        "IsWeekend": int(date.weekday() >= 6)  # 🔥 FIX đồng bộ training
    }


def align_features(base, columns):

    df = pd.DataFrame([base])
    df = pd.get_dummies(df)

    df = df.reindex(columns=columns, fill_value=0)

    return df


# =========================================================
# UI
# =========================================================

st.title("✈ Vietnam Flight AI")

airline = st.selectbox("Hãng bay", AIRLINES)
src_label = st.selectbox("Sân bay đi", list(AIRPORTS.keys()))
dst_label = st.selectbox("Sân bay đến", list(AIRPORTS.keys()))

date = st.date_input("Ngày bay", datetime.today())
hour = st.slider("Giờ khởi hành", 0, 23, 9)
seat = st.selectbox("Hạng ghế", SEATS)


# =========================================================
# PREDICT
# =========================================================

if st.button("🚀 Dự đoán"):

    if src_label == dst_label:
        st.error("Sân bay trùng nhau")
        st.stop()

    src = AIRPORTS[src_label]
    dst = AIRPORTS[dst_label]

    base = build_base_dict(airline, src, dst, date, hour, seat)

    st.divider()

    # ---------------- PRICE ----------------
    if price_model:
        price_df = align_features(base, price_cols)
        price = int(math.expm1(price_model.predict(price_df)[0]))
    else:
        price = 0

    # ---------------- DELAY ----------------
    if delay_model:
        delay_df = align_features(base, delay_cols)
        delay_prob = delay_model.predict_proba(delay_df)[0][1]
    else:
        delay_prob = 0

    if delay_reg_model:
        delay_minutes = int(delay_reg_model.predict(delay_df)[0])
    else:
        delay_minutes = 0

    # ---------------- WEATHER ----------------
    temp, _ = get_weather(dst)

    # ---------------- RESULT ----------------
    c1, c2, c3 = st.columns(3)

    c1.metric("💰 Giá vé", f"{price:,} VND")
    c2.metric("⏰ Trễ", f"{delay_minutes} phút")
    c3.metric("🌤 Nhiệt độ", f"{temp}°C")

    st.progress(float(delay_prob))
