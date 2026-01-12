from flask import Flask, render_template, request
import pandas as pd
import joblib
from collections import Counter
from math import radians, cos, sin, asin, sqrt
from geopy.geocoders import Nominatim
from flask import send_file
import io
from typing import Tuple, Optional
import requests
import colorsys

app = Flask(__name__)

# Load model and assets
model = joblib.load("rf_model.pkl")
le = joblib.load("label_encoder.pkl")
features = joblib.load("features_used.pkl")

# Load dataset (use jittered coordinates if present)
try:
    df = pd.read_csv("environment_data_with_jitter.csv")
except FileNotFoundError:
    df = pd.read_csv("environment_data.csv")
df['slope_type_encoded'] = df['slope_type'].astype('category').cat.codes
df['soil_suitability_encoded'] = df['soil_suitability'].astype('category').cat.codes

# Distance function
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2)**2 + cos(lat1)*cos(lat2)*sin(dlon / 2)**2
    return 2 * R * asin(sqrt(a))

# Geocode location name to coordinates
def get_coordinates(location_name):
    geolocator = Nominatim(user_agent="wind_suitability_app")
    try:
        location = geolocator.geocode(location_name)
        if location:
            return location.latitude, location.longitude
    except:
        pass
    return None, None

# Reverse geocode to detect water/urban areas (best-effort)
def classify_location_by_reverse_geocode(lat: float, lon: float) -> Tuple[bool, bool, Optional[str]]:
    geolocator = Nominatim(user_agent="wind_suitability_app")
    try:
        loc = geolocator.reverse((lat, lon), language='en', zoom=14, addressdetails=True)
        if not loc:
            return False, False, None
        raw = getattr(loc, 'raw', {}) or {}
        address = raw.get('address', {}) or {}
        place_class = raw.get('class') or raw.get('type') or ''
        # Detect water bodies
        water_keys = {'water', 'sea', 'ocean', 'bay', 'lake', 'river', 'reservoir', 'canal', 'lagoon', 'harbour', 'strait'}
        is_water = any(k in address for k in water_keys) or place_class in {'waterway', 'natural'} and any(
            v in {'water', 'coastline'} for v in [raw.get('type'), address.get('natural')]
        )
        # Detect urban/residential/industrial
        urban_tokens = {'residential', 'industrial', 'commercial', 'retail', 'apartments', 'neighbourhood', 'suburb', 'city', 'town', 'village'}
        is_urban = any(token in address.values() for token in urban_tokens) or place_class in {'residential', 'landuse'}
        display = getattr(loc, 'address', None) or raw.get('display_name')
        return bool(is_water), bool(is_urban), str(display) if display else None
    except Exception:
        return False, False, None

# Overpass API check for buildings and residential landuse within 100m
def overpass_density_check(lat: float, lon: float) -> Tuple[int, int]:
    url = "https://overpass-api.de/api/interpreter"
    # Query 1: buildings within 100m
    q_buildings = f"""
    [out:json][timeout:20];
    (
      node["building"](around:100,{lat},{lon});
      way["building"](around:100,{lat},{lon});
      relation["building"](around:100,{lat},{lon});
    );
    out ids;
    """
    # Query 2: residential landuse within 150m
    q_res = f"""
    [out:json][timeout:20];
    (
      way["landuse"="residential"](around:150,{lat},{lon});
      relation["landuse"="residential"](around:150,{lat},{lon});
    );
    out ids;
    """
    try:
        b_resp = requests.post(url, data={"data": q_buildings}, timeout=25)
        b_resp.raise_for_status()
        b_data = b_resp.json()
        b_count = len(b_data.get("elements", []))
    except Exception:
        b_count = 0
    try:
        r_resp = requests.post(url, data={"data": q_res}, timeout=25)
        r_resp.raise_for_status()
        r_data = r_resp.json()
        r_count = len(r_data.get("elements", []))
    except Exception:
        r_count = 0
    return int(b_count), int(r_count)

# Home route
@app.route("/")
def home():
    return render_template("home.html")
    
# Details route
@app.route("/details")
def details():
    return render_template("details.html")

# Predict route
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        lat_str = request.form.get("latitude", "").strip()
        lon_str = request.form.get("longitude", "").strip()

        try:
            lat = float(lat_str)
            lon = float(lon_str)
        except ValueError:
            return render_template("predict.html", error="âŒ Please enter valid numeric latitude and longitude.")

        # Find nearest dataset row to the provided coordinates
        df['distance'] = df.apply(lambda row: haversine(lat, lon, row['latitude'], row['longitude']), axis=1)
        nearest_row = df.loc[df['distance'].idxmin()]
        match = df[df['location_name'] == nearest_row['location_name']]

        # Guardrail: if nearest point is too far, consider outside coverage
        nearest_km = float(nearest_row['distance'])
        coverage_km = 50.0
        if nearest_km > coverage_km:
            return render_template("predict.html", error=f"âŒ Outside coverage area. Nearest dataset point is {nearest_km:.1f} km away.")

        X_input = match[features]
        preds = model.predict(X_input)
        most_common_pred = Counter(preds).most_common(1)[0][0]
        pred_label = le.inverse_transform([most_common_pred])[0]

        row = match.iloc[0]
        params = {col: row[col] for col in features}

        # Post-filter using reverse geocode classification (best-effort)
        is_water, is_urban, display_name = classify_location_by_reverse_geocode(lat, lon)
        buildings_100m, residential_150m = overpass_density_check(lat, lon)

        adjusted_label = pred_label
        note = None
        if is_water:
            adjusted_label = 'Not Suitable'
            note = 'Location appears to be over water. Marked as Not Suitable.'
        # Legal guard: any buildings within 100m radius -> Not Suitable
        elif buildings_100m > 0:
            adjusted_label = 'Not Suitable'
            note = f"{buildings_100m} building(s) found within 100m radius; fails 100m clearance requirement."
        # Heuristic: in residential context but no buildings within 100m, still be conservative
        elif is_urban or residential_150m > 0:
            if pred_label == 'Suitable':
                adjusted_label = 'Moderately Suitable'
            note = note or 'Residential context detected nearby; applying conservative downgrade.'

        # Final safeguard: if any buildings detected within 100m, force Not Suitable
        if buildings_100m > 0:
            adjusted_label = 'Not Suitable'
            if not note:
                note = f"{buildings_100m} building(s) found within 100m radius; fails 100m clearance requirement."

        result = {
            "location": row['location_name'],
            "region": row['region'],
            "suitability": adjusted_label,
            "parameters": params,
            "latitude": lat,
            "longitude": lon,
            "match_distance_km": round(nearest_km, 2),
            "note": note,
            "reverse_name": display_name,
            "buildings_within_100m": buildings_100m,
            "residential_nearby": bool(residential_150m > 0 or is_urban)
        }

        return render_template("predict.html", result=result)

    return render_template("predict.html")
    
@app.route("/download", methods=["POST"])
def download():
    location = request.form.get("location")
    region = request.form.get("region")
    suitability = request.form.get("suitability")
    latitude = request.form.get("latitude")
    longitude = request.form.get("longitude")

    params = {key: val for key, val in request.form.items() if key.startswith("param_")}

    # Generate text content
    content = f"Wind Suitability Prediction\n\n"
    content += f"Location: {location}\nRegion: {region}\nSuitability: {suitability}\n"
    content += f"Latitude: {latitude}, Longitude: {longitude}\n\nEnvironmental Parameters:\n"
    for key, val in params.items():
        content += f" - {key[6:]}: {val}\n"

    # Create an in-memory file
    file = io.BytesIO()
    file.write(content.encode('utf-8'))
    file.seek(0)

    return send_file(file, as_attachment=True, download_name=f"{location}_prediction.txt", mimetype='text/plain')

# Dashboard route
@app.route("/dashboard")
def dashboard():
    # Create a copy to avoid modifying global df
    df_dash = df.copy()
    
    # Calculate predictions for all sites
    X_all = df_dash[features]
    preds = model.predict(X_all)
    df_dash['predicted_suitability'] = le.inverse_transform(preds)
    
    # Map suitability to numeric values for percentage calculation
    suitability_map = {'Suitable': 100, 'Moderately Suitable': 50, 'Not Suitable': 0}
    df_dash['suitability_score'] = df_dash['predicted_suitability'].map(suitability_map)
    
    # Map soil suitability to numeric for average
    soil_map = {'High': 100, 'Medium': 50, 'Low': 0}
    df_dash['soil_score'] = df_dash['soil_suitability'].map(soil_map)
    
    # Calculate KPIs
    avg_wind_speed = round(df_dash['wind_kph'].mean(), 2)
    avg_elevation = round(df_dash['elevation'].mean(), 2)
    avg_soil_suitability = round(df_dash['soil_score'].mean(), 1)
    avg_region_suitability = round(df_dash['suitability_score'].mean(), 1)
    
    # Prepare site data for map and table (sample or all, depending on size)
    # For performance, we'll use unique locations (one per location_name)
    unique_sites = df_dash.drop_duplicates(subset='location_name', keep='first').copy()
    
    # Prepare data for map visualization
    sites_data = []
    for _, row in unique_sites.iterrows():
        # Map suitability to color
        suit_color_map = {
            'Suitable': 'green',
            'Moderately Suitable': 'orange',
            'Not Suitable': 'red'
        }
        color = suit_color_map.get(row['predicted_suitability'], 'gray')
        
        sites_data.append({
            'location_name': row['location_name'],
            'region': row['region'],
            'latitude': row['latitude'],
            'longitude': row['longitude'],
            'wind_kph': round(row['wind_kph'], 2),
            'elevation': round(row['elevation'], 2),
            'soil_suitability': row['soil_suitability'],
            'predicted_suitability': row['predicted_suitability'],
            'color': color,
            'temperature_celsius': round(row['temperature_celsius'], 2),
            'humidity': round(row['humidity'], 2),
            'pressure_mb': round(row['pressure_mb'], 2)
        })
    
    # Prepare table data (all rows or sample for performance)
    # For large datasets, we'll limit to 1000 rows for table display
    table_df = df_dash.head(1000) if len(df_dash) > 1000 else df_dash
    table_data = table_df[[
        'location_name', 'region', 'latitude', 'longitude', 
        'wind_kph', 'elevation', 'soil_suitability', 'predicted_suitability'
    ]].to_dict(orient='records')
    
    # Format table data
    for item in table_data:
        item['wind_kph'] = round(item['wind_kph'], 2)
        item['elevation'] = round(item['elevation'], 2)
        item['latitude'] = round(item['latitude'], 6)
        item['longitude'] = round(item['longitude'], 6)
    
    return render_template("dashboard.html",
                         kpis={
                             'avg_wind_speed': avg_wind_speed,
                             'avg_elevation': avg_elevation,
                             'avg_soil_suitability': avg_soil_suitability,
                             'avg_region_suitability': avg_region_suitability
                         },
                         sites_data=sites_data,
                         table_data=table_data,
                         total_sites=len(unique_sites),
                         total_records=len(df_dash))

# Wind & Weather Analysis route
@app.route("/wind-analysis")
def wind_analysis():
    # Create a copy to avoid modifying global df
    df_wind = df.copy()
    
    # Calculate max gust speed
    max_gust_speed = round(df_wind['gust_kph'].max(), 2)
    
    # Prepare line chart data: location_name vs wind_kph (average per location)
    line_chart_data = df_wind.groupby('location_name')['wind_kph'].mean().sort_values(ascending=False).head(50)
    line_chart_labels = line_chart_data.index.tolist()
    line_chart_values = [round(v, 2) for v in line_chart_data.values.tolist()]
    
    # Prepare scatter chart data: X = temperature_celsius, Y = wind_kph, size = humidity, color = region
    # Sample data for performance (limit to 2000 points)
    scatter_df = df_wind.head(2000) if len(df_wind) > 2000 else df_wind
    scatter_data = []
    regions = scatter_df['region'].unique().tolist()
    region_colors = {}
    # Generate colors for regions
    for i, region in enumerate(regions):
        hue = i / len(regions)
        rgb = colorsys.hsv_to_rgb(hue, 0.7, 0.9)
        region_colors[region] = f"rgb({int(rgb[0]*255)},{int(rgb[1]*255)},{int(rgb[2]*255)})"
    
    for _, row in scatter_df.iterrows():
        scatter_data.append({
            'x': round(row['temperature_celsius'], 2),
            'y': round(row['wind_kph'], 2),
            'size': round(row['humidity'], 2),
            'region': row['region'],
            'color': region_colors.get(row['region'], 'gray'),
            'location': row['location_name']
        })
    
    # Prepare wind rose data: direction = wind_direction, magnitude = wind_kph
    # Group by wind direction and calculate average wind speed
    wind_rose_data = []
    direction_mapping = {
        'N': 0, 'NNE': 22.5, 'NE': 45, 'ENE': 67.5,
        'E': 90, 'ESE': 112.5, 'SE': 135, 'SSE': 157.5,
        'S': 180, 'SSW': 202.5, 'SW': 225, 'WSW': 247.5,
        'W': 270, 'WNW': 292.5, 'NW': 315, 'NNW': 337.5
    }
    
    # Group by wind_direction and calculate average wind speed
    # Filter out NaN/null wind directions
    wind_dir_df = df_wind[df_wind['wind_direction'].notna()].copy()
    if len(wind_dir_df) > 0:
        wind_dir_groups = wind_dir_df.groupby('wind_direction')['wind_kph'].agg(['mean', 'count']).reset_index()
        
        for _, row in wind_dir_groups.iterrows():
            direction = str(row['wind_direction']).strip()
            if direction in direction_mapping:
                angle = direction_mapping[direction]
                magnitude = round(row['mean'], 2)
                count = int(row['count'])
                wind_rose_data.append({
                    'direction': direction,
                    'angle': angle,
                    'magnitude': magnitude,
                    'count': count
                })
    
    return render_template("wind-analysis.html",
                         max_gust_speed=max_gust_speed,
                         line_chart_labels=line_chart_labels,
                         line_chart_values=line_chart_values,
                         scatter_data=scatter_data,
                         wind_rose_data=wind_rose_data)

# Terrain & Soil Analysis route
@app.route("/terrain-analysis")
def terrain_analysis():
    df_t = df.copy()

    # Column chart: location_name vs soil_suitability (encode category to score)
    soil_score_map = {'High': 100, 'Medium': 50, 'Low': 0}
    soil_by_loc = (
        df_t.groupby('location_name')['soil_suitability']
        .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0])
        .reset_index()
    )
    soil_by_loc['soil_score'] = soil_by_loc['soil_suitability'].map(soil_score_map)
    # Top 50 by soil score desc
    soil_by_loc = soil_by_loc.sort_values('soil_score', ascending=False).head(50)
    col_labels = soil_by_loc['location_name'].tolist()
    col_values = soil_by_loc['soil_score'].astype(float).round(2).tolist()
    col_categories = soil_by_loc['soil_suitability'].tolist()

    # Gauge: average soil bulk density
    avg_soil_bulk_density = float(df_t['soil_bulk_density_gcm3'].mean()) if 'soil_bulk_density_gcm3' in df_t.columns else None

    # Scatter: elevation vs simulated_slope, color by slope_type (sample for perf)
    scatter_df = df_t.head(3000) if len(df_t) > 3000 else df_t
    scatter_terrain = []
    # Assign colors per slope_type
    slope_colors = {
        'Flat': 'rgba(46, 204, 113, 0.7)',
        'Moderate': 'rgba(241, 196, 15, 0.7)',
        'Steep': 'rgba(231, 76, 60, 0.7)'
    }
    for _, r in scatter_df.iterrows():
        scatter_terrain.append({
            'x': float(r['elevation']),
            'y': float(r['simulated_slope']),
            'type': str(r['slope_type']),
            'color': slope_colors.get(str(r['slope_type']), 'rgba(127,127,127,0.6)'),
            'location': r['location_name']
        })

    # Matrix: slope_index vs soil_suitability (counts)
    # Bin slope_index into categories for readability
    if 'slope_index' in df_t.columns:
        bins = [-1, 0.2, 0.5, 1.0, 10]
        labels = ['Very Low', 'Low', 'Medium', 'High']
        df_t['slope_bucket'] = pd.cut(df_t['slope_index'], bins=bins, labels=labels)
    else:
        df_t['slope_bucket'] = 'Unknown'
    matrix_df = pd.crosstab(df_t['slope_bucket'], df_t['soil_suitability']).fillna(0).astype(int)
    matrix_rows = matrix_df.index.tolist()
    matrix_cols = matrix_df.columns.tolist()
    matrix_values = matrix_df.values.tolist()

    return render_template(
        "terrain-analysis.html",
        col_labels=col_labels,
        col_values=col_values,
        col_categories=col_categories,
        avg_soil_bulk_density=avg_soil_bulk_density,
        scatter_terrain=scatter_terrain,
        matrix_rows=matrix_rows,
        matrix_cols=matrix_cols,
        matrix_values=matrix_values
    )

# Suitability & AI Insights route
@app.route("/suitability-insights")
def suitability_insights():
    df_suit = df.copy()
    
    # Calculate predictions for all sites
    X_all = df_suit[features]
    preds = model.predict(X_all)
    df_suit['predicted_suitability'] = le.inverse_transform(preds)
    
    # Map suitability to numeric scores
    suitability_map = {'Suitable': 100, 'Moderately Suitable': 50, 'Not Suitable': 0}
    df_suit['suitability_score'] = df_suit['predicted_suitability'].map(suitability_map)
    
    # KPI 1: Highest Suitability Location
    max_score_idx = df_suit['suitability_score'].idxmax()
    highest_location = df_suit.loc[max_score_idx, 'location_name']
    highest_region = df_suit.loc[max_score_idx, 'region']
    highest_score = df_suit.loc[max_score_idx, 'suitability_score']
    
    # KPI 2: Average Suitability Score
    avg_suitability_score = round(df_suit['suitability_score'].mean(), 2)
    
    # KPI 3: High Suitability Site Count (>80%)
    high_suitability_count = len(df_suit[df_suit['suitability_score'] > 80])
    total_sites = len(df_suit)
    high_suitability_pct = round((high_suitability_count / total_sites) * 100, 1) if total_sites > 0 else 0
    
    # Column chart: region vs average region_suitability
    region_avg = df_suit.groupby('region')['suitability_score'].mean().sort_values(ascending=False)
    region_labels = region_avg.index.tolist()
    region_values = [round(v, 2) for v in region_avg.values.tolist()]
    
    # Decomposition Tree: Break down by factors
    # Create bins for each factor
    df_suit['wind_bin'] = pd.cut(df_suit['wind_kph'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    df_suit['elevation_bin'] = pd.cut(df_suit['elevation'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    df_suit['slope_bin'] = pd.cut(df_suit['slope_index'], bins=[-1, 0.2, 0.5, 1.0, 10], labels=['Very Low', 'Low', 'Medium', 'High'])
    
    # Calculate average suitability by each factor
    decomposition_data = {
        'overall': round(df_suit['suitability_score'].mean(), 2),
        'by_wind': df_suit.groupby('wind_bin')['suitability_score'].mean().round(2).to_dict(),
        'by_elevation': df_suit.groupby('elevation_bin')['suitability_score'].mean().round(2).to_dict(),
        'by_soil': df_suit.groupby('soil_suitability')['suitability_score'].mean().round(2).to_dict(),
        'by_slope': df_suit.groupby('slope_bin')['suitability_score'].mean().round(2).to_dict()
    }
    
    # Heatmap data: Prepare for map visualization with suitability scores
    # Use unique locations for map performance
    unique_locs = df_suit.drop_duplicates(subset='location_name', keep='first').copy()
    heatmap_data = []
    for _, row in unique_locs.iterrows():
        heatmap_data.append({
            'location': row['location_name'],
            'region': row['region'],
            'latitude': float(row['latitude']),
            'longitude': float(row['longitude']),
            'suitability_score': float(row['suitability_score']),
            'suitability_label': row['predicted_suitability']
        })
    
    return render_template("suitability-insights.html",
                         highest_location=highest_location,
                         highest_region=highest_region,
                         highest_score=highest_score,
                         avg_suitability_score=avg_suitability_score,
                         high_suitability_count=high_suitability_count,
                         high_suitability_pct=high_suitability_pct,
                         total_sites=total_sites,
                         region_labels=region_labels,
                         region_values=region_values,
                         decomposition_data=decomposition_data,
                         heatmap_data=heatmap_data)

if __name__ == "__main__":
    app.run(debug=True)


