import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

# Load dataset
df = pd.read_csv("environment_data.csv")

# Encode target column
le = LabelEncoder()
df['suitability_encoded'] = le.fit_transform(df['region_suitability'])

# Encode categorical features
df['slope_type_encoded'] = df['slope_type'].astype('category').cat.codes
df['soil_suitability_encoded'] = df['soil_suitability'].astype('category').cat.codes

# Features used for training
features = [
    'temperature_celsius', 'wind_kph', 'wind_degree', 'pressure_mb',
    'precip_mm', 'humidity', 'cloud', 'gust_kph', 'elevation',
    'soil_bulk_density_gcm3', 'simulated_slope', 'slope_index',
    'slope_type_encoded', 'soil_suitability_encoded'
]

X = df[features]
y = df['suitability_encoded']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# Save model artifacts
joblib.dump(model, 'rf_model.pkl')
joblib.dump(le, 'label_encoder.pkl')
joblib.dump(features, 'features_used.pkl')
print("✅ Model training complete and saved.")
