# =========================================
# VIETNAM FLIGHT DATASET GENERATOR – REALISTIC V2
# Production level – noisy + hidden factors
# =========================================

import random
import pandas as pd
import os
import math
from itertools import permutations

os.makedirs("data", exist_ok=True)

# ======================================================
# AIRLINES
# ======================================================
airlines = [
    "Vietnam Airlines",
    "Vietjet Air",
    "Bamboo Airways",
    "Vietravel Airlines",
    "Pacific Airlines",
    "VASCO"
]

# reliability (delay thấp → tốt)
reliability = {
    "Vietnam Airlines": 0.85,
    "Bamboo Airways": 0.75,
    "Vietravel Airlines": 0.70,
    "VASCO": 0.70,
    "Vietjet Air": 0.55,
    "Pacific Airlines": 0.50
}

# ======================================================
# FULL AIRPORTS (VN)
# ======================================================
coords = {
    "HAN": (21.2187,105.804),
    "HPH": (20.8194,106.724),
    "VDO": (21.1210,107.4150),
    "DIN": (21.3975,103.0080),
    "THD": (19.9017,105.4670),
    "VII": (18.7376,105.6700),

    "VDH": (17.5150,106.5900),
    "HUI": (16.4015,107.7020),
    "DAD": (16.0439,108.1990),
    "VCL": (15.4033,108.7060),
    "PXU": (14.0045,108.0170),
    "UIH": (13.9550,109.0420),
    "TBB": (13.0490,109.3340),
    "CXR": (12.2275,109.1920),
    "DLI": (11.7500,108.3660),
    "BMV": (12.6683,108.1200),

    "SGN": (10.8188,106.6519),
    "VCA": (10.0851,105.7110),
    "PQC": (10.1698,103.9930),
    "VCS": (8.7318,106.6330),
    "VKG": (10.0858,105.7090),
    "CAH": (9.1777,105.1770),
}

# ======================================================
# DISTANCE
# ======================================================
def dist(a, b):
    lat1, lon1 = coords[a]
    lat2, lon2 = coords[b]
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return int(R * 2 * math.asin(math.sqrt(x)))

routes = [(a, b, dist(a,b)) for a, b in permutations(coords, 2)]

seat_classes = ["Economy","Premium Economy","Business","First"]

# ======================================================
# GENERATE
# ======================================================
rows = []
N = 120000

for _ in range(N):

    airline = random.choice(airlines)
    source, dest, distance = random.choice(routes)

    hour = random.randint(5, 23)
    month = random.randint(1, 12)
    dow = random.randint(1, 7)

    weekend = dow >= 6

    # =========================
    # SEASON
    # =========================
    if month in [1,2]:
        season = "tet"
    elif month in [6,7,8]:
        season = "summer"
    elif month in [9,10]:
        season = "rainy"
    else:
        season = "normal"

    # =========================
    # WEATHER
    # =========================
    weather = "sunny"
    if season == "rainy" and random.random() < 0.6:
        weather = random.choice(["rain","storm"])

    seat = random.choices(seat_classes, [0.7,0.15,0.1,0.05])[0]
    baggage = random.choice([0,1])

    # ==================================================
    # PRICE (REALISTIC)
    # ==================================================

    price = 600000 + distance * 1100

    airline_base = {
        "Vietnam Airlines": 900000,
        "Bamboo Airways": 400000,
        "Vietjet Air": -300000,
        "Pacific Airlines": -350000,
        "VASCO": 250000,
        "Vietravel Airlines": 100000
    }
    price += airline_base[airline]

    seat_add = {
        "Economy": 0,
        "Premium Economy": 700000,
        "Business": 2600000,
        "First": 5000000
    }
    price += seat_add[seat]

    if season == "tet":
        price *= 1.9
    elif season == "summer":
        price *= 1.4

    if weekend:
        price *= 1.15

    if hour in [7,8,17,18,19]:
        price += 350000

    if baggage:
        price += 300000

    # 🔥 hidden demand (model KHÔNG biết)
    price *= random.uniform(0.75, 1.35)

    # 🔥 gaussian noise lớn
    price += random.gauss(0, 300000)

    price = max(int(price), 600000)

    # ==================================================
    # DELAY (REALISTIC)
    # ==================================================

    prob = 0.03

    if source in ["HAN","SGN","DAD"]:
        prob += 0.25

    if hour >= 17:
        prob += 0.35

    if weather == "rain":
        prob += 0.2

    if weather == "storm":
        prob += 0.45

    if season == "tet":
        prob += 0.3

    prob += (1 - reliability[airline]) * 0.5

    prob = min(prob, 0.9)

    delay = 0

    if random.random() < prob:
        r = random.random()
        if r < 0.6:
            delay = random.randint(10, 20)
        elif r < 0.85:
            delay = random.randint(20, 60)
        elif r < 0.97:
            delay = random.randint(60, 120)
        else:
            delay = random.randint(120, 240)

    # 🔥 technical issue (ẩn)
    if random.random() < 0.04:
        delay += random.randint(15, 90)

    # 🔥 domino network delay
    if random.random() < 0.08:
        delay += random.randint(10, 60)

    rows.append([
        airline, source, dest, distance,
        hour, month, dow, season, weather,
        baggage, seat, price, delay
    ])

# ======================================================
# SAVE
# ======================================================
df = pd.DataFrame(rows, columns=[
    "Airline","Source","Destination","Distance_km",
    "Dep_hour","Month","DayOfWeek","Season","Weather",
    "Baggage","SeatClass","Price","DelayMinutes"
])

df.to_csv("data/vietnam_flight_dataset_realistic_full.csv", index=False)

print("✅ REALISTIC DATASET V2 CREATED")
print(df.head())
