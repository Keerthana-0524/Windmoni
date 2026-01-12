import pandas as pd
import joblib
from collections import Counter
from math import radians, cos, sin, asin, sqrt
from geopy.geocoders import Nominatim

# Load model and assets
model = joblib.load("rf_model.pkl")
le = joblib.load("label_encoder.pkl")
features = joblib.load("features_used.pkl")

# Load dataset
df = pd.read_csv("environment_data.csv")
df['slope_type_encoded'] = df['slope_type'].astype('category').cat.codes
df['soil_suitability_encoded'] = df['soil_suitability'].astype('category').cat.codes

# Haversine distance function
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2 * R * asin(sqrt(a))

# Geocoding function
def get_coordinates(location_name):
    geolocator = Nominatim(user_agent="wind_suitability_app")
    try:
        location = geolocator.geocode(location_name)
        if location:
            return location.latitude, location.longitude
    except:
        pass
    return None, None

# Input location name
name_input = input("🔍 Enter location name: ").strip().lower()
match = df[df['location_name'].str.lower() == name_input]

# If not found, try geocoding to find nearest known location
if match.empty:
    print("🔎 Location not found in dataset. Trying to fetch coordinates...")
    lat, lon = get_coordinates(name_input)

    if lat is not None and lon is not None:
        df['distance'] = df.apply(lambda row: haversine(lat, lon, row['latitude'], row['longitude']), axis=1)
        nearest_row = df.loc[df['distance'].idxmin()]
        match = df[df['location_name'] == nearest_row['location_name']]
        print(f"📌 Using nearest known location: {nearest_row['location_name']} ({nearest_row['region']})")
    else:
        print("❌ Unable to fetch coordinates for the given location.")
        exit()

# Predict
X_input = match[features]
preds = model.predict(X_input)
most_common_pred = Counter(preds).most_common(1)[0][0]
pred_label = le.inverse_transform([most_common_pred])[0]

# Output
row = match.iloc[0]
print(f"\n📍 Location: {row['location_name']}, Region: {row['region']}")
print(f"➡️ Predicted Suitability: {pred_label}")
print("\n📊 Environmental Parameters:")

for col in features:
    print(f"  - {col}: {row[col]}")
