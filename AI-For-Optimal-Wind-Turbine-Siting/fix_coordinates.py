import math
import hashlib
import pandas as pd
from typing import Tuple


def km_to_deg_offsets(radius_km: float, angle_rad: float, base_lat_deg: float) -> Tuple[float, float]:
    lat_deg_per_km = 1.0 / 111.0
    lon_deg_per_km = 1.0 / (111.0 * max(0.0001, math.cos(math.radians(base_lat_deg))))
    dlat = radius_km * lat_deg_per_km * math.sin(angle_rad)
    dlon = radius_km * lon_deg_per_km * math.cos(angle_rad)
    return dlat, dlon


def deterministic_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % (2**32)


def jitter_group(df_group: pd.DataFrame, max_radius_km: float = 0.5) -> pd.DataFrame:
    # Only jitter if multiple rows share identical lat/lon
    base_lat = df_group.iloc[0]["latitude"]
    base_lon = df_group.iloc[0]["longitude"]

    # Check if all lat/lon identical in the group
    same_coords = (
        (df_group["latitude"].round(6) == round(base_lat, 6))
        & (df_group["longitude"].round(6) == round(base_lon, 6))
    ).all()

    if not same_coords or len(df_group) == 1:
        return df_group

    n = len(df_group)
    # Use deterministic seed per location
    seed = deterministic_seed(str(df_group.iloc[0]["location_name"]))
    rng = pd.Series(range(n))  # deterministic order as-is

    # Spread points around the original within a small radius
    # Radii increase slightly to avoid exact overlaps; capped by max_radius_km
    radii = [(max_radius_km * (0.3 + 0.7 * (i + 1) / n)) for i in rng]
    angles = [((2 * math.pi) * i / n) + ((seed % 360) * math.pi / 180.0) for i in rng]

    new_lats = []
    new_lons = []
    for r_km, theta in zip(radii, angles):
        dlat, dlon = km_to_deg_offsets(r_km, theta, base_lat)
        new_lats.append(base_lat + dlat)
        new_lons.append(base_lon + dlon)

    df_group = df_group.copy()
    df_group["latitude"] = new_lats
    df_group["longitude"] = new_lons
    return df_group


def main():
    input_path = "environment_data.csv"
    output_path = "environment_data_with_jitter.csv"

    df = pd.read_csv(input_path)

    required_cols = {"location_name", "latitude", "longitude"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Ensure numeric columns
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    # Group by place and jitter duplicates with identical coords
    updated_groups = []
    for _, g in df.groupby("location_name", sort=False):
        updated_groups.append(jitter_group(g))

    updated_df = pd.concat(updated_groups, ignore_index=True)

    updated_df.to_csv(output_path, index=False)
    print(f"Wrote updated dataset with jittered coordinates to: {output_path}")
    print("Note: App still points to environment_data.csv. Replace it or update the app to use the new file.")


if __name__ == "__main__":
    main()


