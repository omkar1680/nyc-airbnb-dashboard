import pandas as pd
import numpy as np
import re

print("Loading data...")
df = pd.read_csv("listings.csv.gz", compression="gzip", low_memory=False)
print(f"Raw: {df.shape[0]} rows, {df.shape[1]} cols")

# ── CORE COLUMNS ─────────────────────────────────────────
cols = [
    "id", "name", "description",
    "neighbourhood_cleansed", "neighbourhood_group_cleansed",
    "latitude", "longitude",
    "room_type", "property_type",
    "accommodates", "bedrooms", "beds", "bathrooms",
    "minimum_nights", "availability_365",
    "estimated_occupancy_l365d",
    "number_of_reviews", "number_of_reviews_ltm",
    "review_scores_rating", "review_scores_cleanliness",
    "review_scores_location", "review_scores_value",
    "reviews_per_month",
    "host_is_superhost", "host_identity_verified",
    "instant_bookable", "calculated_host_listings_count",
    "first_review", "last_review"
]
df = df[cols].copy()

# ── BOOLEAN CLEANUP ───────────────────────────────────────
for col in ["host_is_superhost", "host_identity_verified", "instant_bookable"]:
    df[col] = df[col].map({"t": True, "f": False})

# ── NUMERIC CLEANUP ───────────────────────────────────────
df["estimated_occupancy_l365d"] = pd.to_numeric(df["estimated_occupancy_l365d"], errors="coerce").fillna(0)
df["occupancy_rate_pct"] = (df["estimated_occupancy_l365d"] / 365 * 100).round(1)
df["review_scores_rating"] = pd.to_numeric(df["review_scores_rating"], errors="coerce")
df["review_scores_value"] = pd.to_numeric(df["review_scores_value"], errors="coerce")
df["reviews_per_month"] = pd.to_numeric(df["reviews_per_month"], errors="coerce").fillna(0)
df["number_of_reviews"] = pd.to_numeric(df["number_of_reviews"], errors="coerce").fillna(0)
df["accommodates"] = pd.to_numeric(df["accommodates"], errors="coerce").fillna(1)
df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce").fillna(1).clip(lower=1)
df["beds"] = pd.to_numeric(df["beds"], errors="coerce").fillna(1).clip(lower=1)
df["availability_365"] = pd.to_numeric(df["availability_365"], errors="coerce").fillna(0)

# ── DERIVED: DEMAND SCORE (price proxy) ──────────────────
df["demand_score"] = (
    df["occupancy_rate_pct"] * 0.6 +
    df["reviews_per_month"].clip(upper=10) * 10 * 0.4
).round(2)

# ── DERIVED: VFM SCORE ────────────────────────────────────
df["vfm_score"] = (
    df["review_scores_rating"].fillna(0) *
    (df["demand_score"] + 1) /
    df["accommodates"]
).round(2)

# ── DERIVED: DEMAND RANGE PER AREA ───────────────────────
area_demand = df.groupby("neighbourhood_cleansed")["demand_score"].agg(
    demand_min="min", demand_max="max", demand_avg="mean"
).round(2).reset_index()
df = df.merge(area_demand, on="neighbourhood_cleansed", how="left")
df["demand_range"] = df["demand_max"] - df["demand_min"]

# ── DERIVED: SQ FT FROM DESCRIPTION ─────────────────────
def extract_sqft(text):
    if pd.isna(text):
        return np.nan
    match = re.search(r'(\d{2,5})\s*(?:sq\.?\s*ft|square\s*feet|sqft)', str(text), re.IGNORECASE)
    if match:
        val = int(match.group(1))
        return val if 50 < val < 10000 else np.nan
    return np.nan

print("Extracting sq ft from descriptions...")
df["sqft"] = df["description"].apply(extract_sqft)
df["demand_per_sqft"] = (df["demand_score"] / df["sqft"]).round(4)
print(f"  Listings with sq ft: {df['sqft'].notna().sum()}")

# ── DERIVED: SEASONALITY FROM LAST REVIEW MONTH ──────────
df["last_review"] = pd.to_datetime(df["last_review"], errors="coerce")
df["first_review"] = pd.to_datetime(df["first_review"], errors="coerce")
df["last_review_month"] = df["last_review"].dt.month
df["last_review_month_name"] = df["last_review"].dt.strftime("%b")
df["last_review_year"] = df["last_review"].dt.year

# ── DERIVED: OCCUPIED LISTINGS PER AREA ──────────────────
df["is_occupied"] = df["estimated_occupancy_l365d"] > 0

# ── BOROUGH POPULATION DENSITY ───────────────────────────
density_map = {
    "Manhattan": 27826,
    "Brooklyn": 14648,
    "Queens": 8717,
    "Bronx": 13482,
    "Staten Island": 3157
}
# Use a clean Series map - guaranteed to work
borough_series = df["neighbourhood_group_cleansed"].astype(str)
df["borough_density"] = borough_series.map(density_map).fillna(0).astype(int)

# ── DROP ROWS WITH NO NEIGHBOURHOOD ──────────────────────
df = df.dropna(subset=["neighbourhood_cleansed", "neighbourhood_group_cleansed"])

print(f"Clean: {df.shape[0]} rows, {df.shape[1]} cols")

# ── SAVE MAIN CSV ─────────────────────────────────────────
df.to_csv("listings_clean.csv", index=False)
print("Saved listings_clean.csv ✅")

# ── SAVE MONTHLY ACTIVITY SUMMARY ────────────────────────
monthly = (
    df.dropna(subset=["last_review_month"])
    .groupby(["last_review_month", "last_review_month_name"])
    .agg(
        review_activity=("number_of_reviews", "sum"),
        avg_occupancy=("occupancy_rate_pct", "mean"),
        listing_count=("id", "count")
    ).reset_index()
    .sort_values("last_review_month")
)
monthly.to_csv("monthly_activity.csv", index=False)
print("Saved monthly_activity.csv ✅")

# ── PREVIEW ───────────────────────────────────────────────
print("\n--- Borough Summary ---")
print(df.groupby("neighbourhood_group_cleansed").agg(
    listings=("id", "count"),
    occupied=("is_occupied", "sum"),
    avg_occupancy=("occupancy_rate_pct", "mean"),
    avg_demand=("demand_score", "mean"),
    avg_vfm=("vfm_score", "mean")
).round(2).to_string())

print("\n--- Sq Ft Stats ---")
print(df["sqft"].describe())