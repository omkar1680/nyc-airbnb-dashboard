import pandas as pd

# ── EXTRACT ──────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("listings.csv.gz", compression="gzip", low_memory=False)
print(f"Raw data: {df.shape[0]} rows, {df.shape[1]} columns")

# ── TRANSFORM ────────────────────────────────────────────
print("Cleaning data...")

cols = [
    "id", "name", "neighbourhood_cleansed", "room_type",
    "accommodates", "bedrooms", "beds",
    "minimum_nights", "availability_365",
    "estimated_occupancy_l365d",
    "number_of_reviews", "number_of_reviews_ltm",
    "review_scores_rating", "review_scores_cleanliness",
    "review_scores_location", "review_scores_value",
    "host_is_superhost", "host_response_time",
    "host_identity_verified", "instant_bookable",
    "latitude", "longitude"
]
df = df[cols]

# Clean superhost and boolean columns
df["host_is_superhost"] = df["host_is_superhost"].map({"t": True, "f": False})
df["instant_bookable"] = df["instant_bookable"].map({"t": True, "f": False})
df["host_identity_verified"] = df["host_identity_verified"].map({"t": True, "f": False})

# Drop rows with no occupancy or neighbourhood data
df = df.dropna(subset=["neighbourhood_cleansed", "room_type"])

# Fill numeric NaNs with 0 or median
df["estimated_occupancy_l365d"] = df["estimated_occupancy_l365d"].fillna(0)
df["review_scores_rating"] = df["review_scores_rating"].fillna(df["review_scores_rating"].median())
df["review_scores_cleanliness"] = df["review_scores_cleanliness"].fillna(df["review_scores_cleanliness"].median())
df["review_scores_location"] = df["review_scores_location"].fillna(df["review_scores_location"].median())
df["review_scores_value"] = df["review_scores_value"].fillna(df["review_scores_value"].median())
df["bedrooms"] = df["bedrooms"].fillna(1)
df["beds"] = df["beds"].fillna(1)

# Create occupancy rate as a percentage
df["occupancy_rate_pct"] = (df["estimated_occupancy_l365d"] / 365 * 100).round(1)

print(f"Clean data: {df.shape[0]} rows, {df.shape[1]} columns")

# ── LOAD ─────────────────────────────────────────────────
df.to_csv("listings_clean.csv", index=False)
print("Saved to listings_clean.csv ✅")

# ── QUICK PREVIEW ────────────────────────────────────────
print("\n--- Sample Data ---")
print(df.head(3).to_string())

print("\n--- Occupancy Stats ---")
print(df["estimated_occupancy_l365d"].describe().round(1))

print("\n--- Room Types ---")
print(df["room_type"].value_counts())

print("\n--- Top 10 Neighbourhoods by Avg Occupancy ---")
print(df.groupby("neighbourhood_cleansed")["occupancy_rate_pct"]
      .mean().sort_values(ascending=False).head(10).round(1))