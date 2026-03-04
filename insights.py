import pandas as pd
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq()

df = pd.read_csv("listings_clean.csv", low_memory=False)

# ── BUILD SUMMARY STATS TO FEED TO THE AI ────────────────

# Top neighbourhoods by occupancy
top_neighbourhoods = (
    df.groupby("neighbourhood_cleansed")["occupancy_rate_pct"]
    .mean().sort_values(ascending=False).head(10).round(1)
)

# Occupancy by room type
room_type_occupancy = (
    df.groupby("room_type")["occupancy_rate_pct"]
    .mean().round(1).sort_values(ascending=False)
)

# Superhost vs non-superhost
superhost_comparison = (
    df.groupby("host_is_superhost")[["occupancy_rate_pct", "review_scores_rating"]]
    .mean().round(2)
)

# Instant bookable impact
instant_book_comparison = (
    df.groupby("instant_bookable")["occupancy_rate_pct"]
    .mean().round(1)
)

# Overall stats
total_listings = len(df)
avg_occupancy = df["occupancy_rate_pct"].mean().round(1)
avg_rating = df["review_scores_rating"].mean().round(2)

# ── BUILD THE PROMPT ─────────────────────────────────────

summary = f"""
You are a senior business intelligence analyst. Analyze this Airbnb NYC dataset summary and provide actionable insights.

DATASET OVERVIEW:
- Total listings: {total_listings:,}
- Average occupancy rate: {avg_occupancy}%
- Average review score: {avg_rating}/5

TOP 10 NEIGHBOURHOODS BY OCCUPANCY RATE (%):
{top_neighbourhoods.to_string()}

OCCUPANCY RATE BY ROOM TYPE (%):
{room_type_occupancy.to_string()}

SUPERHOST vs NON-SUPERHOST (occupancy %, avg rating):
{superhost_comparison.to_string()}

INSTANT BOOKABLE vs NOT (occupancy %):
{instant_book_comparison.to_string()}

Please provide:
1. THREE key business insights from this data
2. TWO surprising or counterintuitive findings
3. ONE actionable recommendation for a host wanting to maximise occupancy
Keep your response concise, specific, and data-driven. Reference actual numbers.
"""

# ── CALL THE AI ───────────────────────────────────────────

print("Generating AI insights...\n")

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": summary}]
)

insights = response.choices[0].message.content
print(insights)

# ── SAVE THE INSIGHTS ─────────────────────────────────────
with open("insights.txt", "w") as f:
    f.write(insights)

print("\n\nInsights saved to insights.txt ✅")