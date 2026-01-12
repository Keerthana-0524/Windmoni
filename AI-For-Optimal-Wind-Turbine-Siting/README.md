#  AI For Optimal Wind Turbine Siting

![Image](https://github.com/user-attachments/assets/3fde691f-6453-415e-8817-0307f60f1bd2)

A machine learning-powered web application that predicts the suitability of Indian locations for wind turbine siting, using environmental, terrain, and soil data. The app allows users to input any location and receive a categorized prediction (Suitable, Moderately Suitable, Not Suitable) along with detailed environmental parameters and an interactive map.

---
<br>
<br>

## 📚 Dataset & Enrichment Process

The core dataset was sourced from [Kaggle – Indian Weather Repository (Daily Snapshot)](https://www.kaggle.com/datasets/nelgiriyewithana/indian-weather-repository-daily-snapshot), which includes historical weather data for various Indian locations.

To enhance the dataset for wind turbine siting analysis, the following enrichment steps were applied:

### 🗻 Elevation Data
- Fetched using the [Open-Elevation API](https://open-elevation.com/) via batched requests.
- Added an `elevation` column based on latitude and longitude.

### 🌱 Soil Bulk Density & Suitability
- Extracted from USDA Soil Raster: `sol_bulkdens.fineearth_usda.4a1h_m_250m_b0..0cm_1950..2017_v0.2` using `rasterio`.
- Added `soil_bulk_density_gcm3` and derived `soil_suitability` (Low, Medium, High) categories.

### 🧭 Slope Simulation
- Created `simulated_slope` by calculating elevation differences between adjacent sorted locations.
- Normalized slope as `slope_index` and categorized into `slope_type` (Flat, Moderate, Steep).

---

## 🚀 Key Features

- 🔍 **Suitability Prediction**: Enter any Indian location to check turbine site feasibility.
- 📍 **Map Visualization**: See the location on an interactive map using Leaflet.js.
- 📊 **Top 10 Locations**: Categorized view of the most suitable regions.
- 📥 **Downloadable Report**: Export prediction result as a `.txt` file.
- 📘 **Parameter Guide Page**: Learn how each environmental factor impacts turbine siting.
- 🧠 **Random Forest ML Model**: Predicts based on multiple geospatial and environmental features.

---

## 🧠 Model Details

- Model: `RandomForestClassifier` (sklearn)
- Label classes: `Suitable`, `Moderately Suitable`, `Not Suitable`
- Features used:
  - `wind_kph`, `wind_degree`, `temperature_celsius`, `humidity`, `pressure_mb`
  - `elevation`, `soil_bulk_density_gcm3`, `soil_suitability`
  - `simulated_slope`, `slope_index`, `slope_type`

---

## 🧩 Project Structure
wind-turbine-app/
- app.py # Flask backend
- model.py # Model training script
- rf_model.pkl # Trained Random Forest model
- label_encoder.pkl # Encoded labels
- features_used.pkl # List of input features
- environment_data.csv # Final enriched dataset
- requirements.txt

static/
- style.css # Custom styling
- videos/
-  wind.mp4 # Background video for UI

templates/
- home.html # Homepage
- predict.html # Suitability prediction
- top.html # Top 10 location display
- details.html # Environmental parameter guide

---

## 🛠️ Getting Started

### 🔧 Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### 📦 Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the App

- python app.py

Then follow the link

## 🙌 Author

Koushik Bharadwaj R<br>
GitHub: https://github.com/KoushikBharadwaj<br>
LinkedIn: http://www.linkedin.com/in/koushik-bharadwaj-r

## ⭐ Acknowledgements

- Kaggle – Indian Weather Repository
- Open-Elevation API
- SoilGrids by USDA
- Leaflet.js
- Bootstrap 5

## Snapshots

### Home Page

![Image](https://github.com/user-attachments/assets/3fde691f-6453-415e-8817-0307f60f1bd2)

### Predict For Location 

![Image](https://github.com/user-attachments/assets/2a124dd1-d47c-4fca-a6ec-43e8d9a97781)

![Image](https://github.com/user-attachments/assets/bfda9359-1074-4a6b-8f0c-ef8601db5e89)

### Top 10 Locations By Category

![Image](https://github.com/user-attachments/assets/19ad1b76-928e-4678-aaf5-327715fa4fff)

![Image](https://github.com/user-attachments/assets/0ebd4848-cab1-4087-99cd-2b7728ace5d7)

![Image](https://github.com/user-attachments/assets/186aeee6-9118-4496-92e5-f150b891df17)

### Parameter Guide

![Image](https://github.com/user-attachments/assets/d47470e1-9ddd-4a05-86b8-51f2237784fd)

![Image](https://github.com/user-attachments/assets/d671af62-9c9e-4124-9428-2e71acfd7928)
