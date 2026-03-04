import streamlit as st
import pandas as pd
import plotly.express as px
from groq import Groq
from dotenv import load_dotenv

import os
load_dotenv()

groq_key = os.environ.get("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")
client = Groq(api_key=groq_key)

# ── PAGE CONFIG ───────────────────────────────────────────
st.set_page_config(
    page_title="NYC Airbnb BI Dashboard",
    page_icon="🏙️",
    layout="wide"
)

# ── LOAD DATA ─────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("listings_clean.csv", low_memory=False)

df = load_data()

# ── HEADER ────────────────────────────────────────────────
st.title("🏙️ NYC Airbnb Intelligence Dashboard")
st.markdown("*Powered by real Inside Airbnb data + AI analysis*")
st.divider()

# ── SIDEBAR FILTERS ───────────────────────────────────────
st.sidebar.header("🔍 Filters")

room_types = st.sidebar.multiselect(
    "Room Type",
    options=df["room_type"].unique().tolist(),
    default=df["room_type"].unique().tolist()
)

min_reviews = st.sidebar.slider(
    "Minimum Number of Reviews",
    min_value=0, max_value=100, value=5
)

filtered_df = df[
    (df["room_type"].isin(room_types)) &
    (df["number_of_reviews"] >= min_reviews)
]

# ── KPI METRICS ───────────────────────────────────────────
st.subheader("📊 Key Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Listings", f"{len(filtered_df):,}")
col2.metric("Avg Occupancy Rate", f"{filtered_df['occupancy_rate_pct'].mean():.1f}%")
col3.metric("Avg Review Score", f"{filtered_df['review_scores_rating'].mean():.2f} / 5")
col4.metric("Superhost Listings", f"{filtered_df['host_is_superhost'].sum():,}")

st.divider()

# ── CHARTS ROW 1 ──────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🏘️ Top 15 Neighbourhoods by Avg Occupancy")
    top_n = (
        filtered_df.groupby("neighbourhood_cleansed")["occupancy_rate_pct"]
        .mean().sort_values(ascending=False).head(15).reset_index()
    )
    top_n.columns = ["Neighbourhood", "Avg Occupancy (%)"]
    fig1 = px.bar(
        top_n, x="Avg Occupancy (%)", y="Neighbourhood",
        orientation="h", color="Avg Occupancy (%)",
        color_continuous_scale="Blues"
    )
    fig1.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
    st.plotly_chart(fig1, use_container_width=True)

with col_right:
    st.subheader("🛏️ Occupancy Rate by Room Type")
    room_occ = (
        filtered_df.groupby("room_type")["occupancy_rate_pct"]
        .mean().reset_index()
    )
    room_occ.columns = ["Room Type", "Avg Occupancy (%)"]
    fig2 = px.bar(
        room_occ, x="Room Type", y="Avg Occupancy (%)",
        color="Room Type", color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig2.update_layout(showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

# ── CHARTS ROW 2 ──────────────────────────────────────────
col_left2, col_right2 = st.columns(2)

with col_left2:
    st.subheader("⭐ Superhost vs Non-Superhost")
    superhost_df = (
        filtered_df.groupby("host_is_superhost")[["occupancy_rate_pct", "review_scores_rating"]]
        .mean().reset_index()
    )
    superhost_df["host_is_superhost"] = superhost_df["host_is_superhost"].map(
        {True: "Superhost", False: "Non-Superhost"}
    )
    superhost_df.columns = ["Host Type", "Avg Occupancy (%)", "Avg Rating"]
    fig3 = px.bar(
        superhost_df, x="Host Type", y="Avg Occupancy (%)",
        color="Host Type", color_discrete_sequence=["#636EFA", "#EF553B"],
        text="Avg Occupancy (%)"
    )
    fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig3.update_layout(showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

with col_right2:
    st.subheader("📍 Occupancy by Borough")
    borough_map = {
        "Manhattan": ["Midtown", "Harlem", "Chelsea", "SoHo", "Greenwich Village",
                      "Upper East Side", "Upper West Side", "Lower East Side",
                      "Hell's Kitchen", "Tribeca", "Financial District", "East Village",
                      "West Village", "Inwood", "Washington Heights"],
        "Brooklyn": ["Williamsburg", "Bedford-Stuyvesant", "Bushwick", "Crown Heights",
                     "Park Slope", "Flatbush", "Greenpoint", "Fort Greene", "Sunset Park"],
        "Queens": ["Astoria", "Long Island City", "Flushing", "Jamaica", "Ridgewood",
                   "Jackson Heights", "Forest Hills", "Little Neck", "Douglaston"],
        "Bronx": ["Fordham", "Melrose", "Van Nest", "Castle Hill", "Mott Haven"],
        "Staten Island": ["St. George", "Eltingville", "New Dorp Beach", "Fort Hamilton",
                          "Bay Terrace", "Sea Gate"]
    }

    def get_borough(neighbourhood):
        for borough, neighbourhoods in borough_map.items():
            if any(n.lower() in neighbourhood.lower() for n in neighbourhoods):
                return borough
        return "Other"

    filtered_df = filtered_df.copy()
    filtered_df["borough"] = filtered_df["neighbourhood_cleansed"].apply(get_borough)
    borough_occ = (
        filtered_df.groupby("borough")["occupancy_rate_pct"]
        .mean().reset_index()
    )
    borough_occ.columns = ["Borough", "Avg Occupancy (%)"]
    fig4 = px.pie(
        borough_occ, names="Borough", values="Avg Occupancy (%)",
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ── AI INSIGHTS SECTION ───────────────────────────────────
st.subheader("🤖 AI Business Insights")
st.markdown("*Ask the AI analyst a question about the filtered data*")

question = st.text_input(
    "Ask a question about the data:",
    placeholder="e.g. Which neighbourhoods should a new host target?"
)

if st.button("Generate Insight") and question:
    with st.spinner("Analysing data..."):

        # Build context from filtered data
        top_n_str = (
            filtered_df.groupby("neighbourhood_cleansed")["occupancy_rate_pct"]
            .mean().sort_values(ascending=False).head(10).round(1).to_string()
        )
        room_str = (
            filtered_df.groupby("room_type")["occupancy_rate_pct"]
            .mean().round(1).to_string()
        )
        superhost_str = (
            filtered_df.groupby("host_is_superhost")[["occupancy_rate_pct", "review_scores_rating"]]
            .mean().round(2).to_string()
        )

        prompt = f"""
You are a senior Airbnb business analyst. Answer the following question using the data provided.
Be concise, specific, and always reference actual numbers from the data.

CURRENT FILTER: Room types: {room_types}, Min reviews: {min_reviews}
Total filtered listings: {len(filtered_df):,}
Avg occupancy: {filtered_df['occupancy_rate_pct'].mean():.1f}%

TOP NEIGHBOURHOODS BY OCCUPANCY:
{top_n_str}

OCCUPANCY BY ROOM TYPE:
{room_str}

SUPERHOST COMPARISON:
{superhost_str}

QUESTION: {question}
"""

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response.choices[0].message.content
        st.markdown("### 💡 AI Response")
        st.markdown(answer)

st.divider()
st.caption("Data source: Inside Airbnb NYC | AI: Groq (Llama 3.3 70B) | Built with Streamlit & Plotly")