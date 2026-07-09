import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
    df = pd.read_csv("listings_clean.csv", low_memory=False)
    return df

@st.cache_data
def load_monthly():
    return pd.read_csv("monthly_activity.csv")

df = load_data()
monthly = load_monthly()

BOROUGH_DENSITY = {
    "Manhattan": 27826,
    "Brooklyn": 14648,
    "Queens": 8717,
    "Bronx": 13482,
    "Staten Island": 3157
}
MONTH_ORDER = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
BOROUGH_COLORS = {
    "Manhattan": "#E63946",
    "Brooklyn": "#457B9D",
    "Queens": "#2A9D8F",
    "Bronx": "#E9C46A",
    "Staten Island": "#F4A261"
}

# ── SIDEBAR ───────────────────────────────────────────────
st.sidebar.header("🔍 Filters")
boroughs = st.sidebar.multiselect(
    "Borough", options=sorted(df["neighbourhood_group_cleansed"].dropna().unique()),
    default=sorted(df["neighbourhood_group_cleansed"].dropna().unique())
)
room_types = st.sidebar.multiselect(
    "Room Type", options=df["room_type"].unique().tolist(),
    default=df["room_type"].unique().tolist()
)
min_reviews = st.sidebar.slider("Minimum Reviews", 0, 50, 5)

fdf = df[
    df["neighbourhood_group_cleansed"].isin(boroughs) &
    df["room_type"].isin(room_types) &
    (df["number_of_reviews"] >= min_reviews)
].copy()

# ── HEADER ────────────────────────────────────────────────
st.title("🏙️ NYC Airbnb Intelligence Dashboard")
st.markdown("*Powered by real Inside Airbnb data + AI analysis*")
st.divider()

# ── KPI ROW ───────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Listings", f"{len(fdf):,}")
k2.metric("Occupied Listings", f"{fdf['is_occupied'].sum():,}")
k3.metric("Avg Occupancy", f"{fdf['occupancy_rate_pct'].mean():.1f}%")
k4.metric("Avg Rating", f"{fdf['review_scores_rating'].mean():.2f}/5")
k5.metric("Avg VFM Score", f"{fdf['vfm_score'].mean():.1f}")
st.divider()

# ══════════════════════════════════════════════════════════
# TAB LAYOUT
# ══════════════════════════════════════════════════════════
tabs = st.tabs([
    "📍 Demand by Area",
    "💎 VFM Score",
    "🏘️ Room Mix",
    "📊 Demand Range",
    "📅 Seasonality",
    "🏗️ Listings vs Occupied",
    "📐 Demand / Sq Ft",
    "🤖 AI Insights"
])

# ══════════════════════════════════════════════════════════
# TAB 1: DEMAND BY AREA (avg demand score per neighbourhood)
# ══════════════════════════════════════════════════════════
with tabs[0]:
    st.subheader("📍 Average Demand Score by Neighbourhood")
    st.caption("Demand score = weighted blend of occupancy rate + review velocity. Proxy for implied pricing power.")

    top_n = st.slider("Show top N neighbourhoods", 10, 50, 20, key="t1")

    area_demand = (
        fdf.groupby(["neighbourhood_cleansed", "neighbourhood_group_cleansed"])
        ["demand_score"].mean().round(2).reset_index()
        .sort_values("demand_score", ascending=False).head(top_n)
    )
    area_demand.columns = ["Neighbourhood", "Borough", "Avg Demand Score"]

    fig = px.bar(
        area_demand, x="Avg Demand Score", y="Neighbourhood",
        orientation="h", color="Borough",
        color_discrete_map=BOROUGH_COLORS,
        text="Avg Demand Score"
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig.update_layout(yaxis=dict(autorange="reversed"), height=600)
    st.plotly_chart(fig, use_container_width=True)

    # Secondary axis: demand score vs avg rating
    st.subheader("📈 Demand Score vs Avg Rating by Borough (Dual Axis)")
    borough_summary = fdf.groupby("neighbourhood_group_cleansed").agg(
        avg_demand=("demand_score", "mean"),
        avg_rating=("review_scores_rating", "mean")
    ).round(2).reset_index()

    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Bar(
        x=borough_summary["neighbourhood_group_cleansed"],
        y=borough_summary["avg_demand"],
        name="Avg Demand Score",
        marker_color=[BOROUGH_COLORS.get(b, "#888") for b in borough_summary["neighbourhood_group_cleansed"]]
    ), secondary_y=False)
    fig2.add_trace(go.Scatter(
        x=borough_summary["neighbourhood_group_cleansed"],
        y=borough_summary["avg_rating"],
        name="Avg Rating",
        mode="lines+markers",
        marker=dict(size=10, color="white", line=dict(color="#E63946", width=2)),
        line=dict(color="#E63946", width=2)
    ), secondary_y=True)
    fig2.update_yaxes(title_text="Avg Demand Score", secondary_y=False)
    fig2.update_yaxes(title_text="Avg Rating (/5)", secondary_y=True, range=[4.0, 5.0])
    fig2.update_layout(height=400, legend=dict(orientation="h"))
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 2: VFM SCORE
# ══════════════════════════════════════════════════════════
with tabs[1]:
    st.subheader("💎 Value For Money (VFM) Score by Area")
    st.caption("VFM = (Rating × Demand Score) / Accommodates. Higher = better value per guest.")

    col1, col2 = st.columns(2)

    with col1:
        # Top VFM neighbourhoods
        vfm_area = (
            fdf.groupby(["neighbourhood_cleansed", "neighbourhood_group_cleansed"])
            ["vfm_score"].mean().round(2).reset_index()
            .sort_values("vfm_score", ascending=False).head(15)
        )
        fig = px.bar(
            vfm_area, x="vfm_score", y="neighbourhood_cleansed",
            orientation="h", color="neighbourhood_group_cleansed",
            color_discrete_map=BOROUGH_COLORS,
            labels={"vfm_score": "VFM Score", "neighbourhood_cleansed": "Neighbourhood",
                    "neighbourhood_group_cleansed": "Borough"},
            title="Top 15 Neighbourhoods by VFM Score"
        )
        fig.update_layout(yaxis=dict(autorange="reversed"), showlegend=False, height=500)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # VFM by room type
        vfm_room = fdf.groupby("room_type")["vfm_score"].mean().round(2).reset_index()
        fig2 = px.bar(
            vfm_room, x="room_type", y="vfm_score",
            color="room_type", color_discrete_sequence=px.colors.qualitative.Set2,
            labels={"vfm_score": "VFM Score", "room_type": "Room Type"},
            title="VFM Score by Room Type", text="vfm_score"
        )
        fig2.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig2.update_layout(showlegend=False, height=500)
        st.plotly_chart(fig2, use_container_width=True)

    # VFM scatter: rating vs demand, sized by accommodates
    st.subheader("🔵 Rating vs Demand Score (sized by capacity)")
    scatter_df = fdf[fdf["vfm_score"] > 0].sample(min(2000, len(fdf)), random_state=42)
    fig3 = px.scatter(
        scatter_df,
        x="review_scores_rating", y="demand_score",
        color="neighbourhood_group_cleansed",
        size="accommodates",
        color_discrete_map=BOROUGH_COLORS,
        labels={
            "review_scores_rating": "Review Rating",
            "demand_score": "Demand Score",
            "neighbourhood_group_cleansed": "Borough",
            "accommodates": "Capacity"
        },
        opacity=0.6, height=450
    )
    st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 3: STACKED ROOM MIX
# ══════════════════════════════════════════════════════════
with tabs[2]:
    st.subheader("🏘️ Room Type Mix by Borough (Stacked)")
    st.caption("Shows the composition of listing types across boroughs — coloured by population density.")

    room_mix = (
        fdf.groupby(["neighbourhood_group_cleansed", "room_type"])
        .size().reset_index(name="count")
    )
    room_mix_pct = room_mix.copy()
    totals = room_mix_pct.groupby("neighbourhood_group_cleansed")["count"].transform("sum")
    room_mix_pct["pct"] = (room_mix_pct["count"] / totals * 100).round(1)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            room_mix, x="neighbourhood_group_cleansed", y="count",
            color="room_type", barmode="stack",
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={"neighbourhood_group_cleansed": "Borough", "count": "Listings", "room_type": "Room Type"},
            title="Absolute Count"
        )
        # Overlay population density as line on secondary axis
        density_df = pd.DataFrame([
            {"Borough": k, "density": v} for k, v in BOROUGH_DENSITY.items()
            if k in boroughs
        ])
        fig.add_trace(go.Scatter(
            x=density_df["Borough"], y=density_df["density"],
            mode="lines+markers", name="Pop. Density (per km²)",
            yaxis="y2", line=dict(color="white", width=2, dash="dot"),
            marker=dict(size=8)
        ))
        fig.update_layout(
            yaxis2=dict(overlaying="y", side="right", title="Pop. Density"),
            legend=dict(orientation="h", y=-0.2), height=500
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(
            room_mix_pct, x="neighbourhood_group_cleansed", y="pct",
            color="room_type", barmode="stack",
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={"neighbourhood_group_cleansed": "Borough", "pct": "% of Listings", "room_type": "Room Type"},
            title="Percentage Share"
        )
        fig2.update_layout(legend=dict(orientation="h", y=-0.2), height=500)
        st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 4: DEMAND RANGE PER AREA (min to max)
# ══════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("📊 Demand Score Range by Neighbourhood")
    st.caption("Shows the spread from min to max demand score per area — wide range = high variability in listing quality.")

    top_n2 = st.slider("Show top N neighbourhoods by avg demand", 10, 40, 20, key="t4")

    range_df = (
        fdf.groupby(["neighbourhood_cleansed", "neighbourhood_group_cleansed"])
        ["demand_score"].agg(["min", "mean", "max"]).round(2).reset_index()
        .sort_values("mean", ascending=False).head(top_n2)
    )
    range_df.columns = ["Neighbourhood", "Borough", "Min", "Avg", "Max"]

    # Box-style range chart using error bars
    fig = go.Figure()
    for _, row in range_df.iterrows():
        color = BOROUGH_COLORS.get(row["Borough"], "#888")
        fig.add_trace(go.Scatter(
            x=[row["Min"], row["Avg"], row["Max"]],
            y=[row["Neighbourhood"]] * 3,
            mode="lines+markers",
            line=dict(color=color, width=2),
            marker=dict(size=[8, 12, 8], color=color),
            name=row["Borough"],
            showlegend=False,
            hovertemplate=f"<b>{row['Neighbourhood']}</b><br>Min: {row['Min']}<br>Avg: {row['Avg']}<br>Max: {row['Max']}<extra></extra>"
        ))

    # Add legend manually
    for borough, color in BOROUGH_COLORS.items():
        if borough in boroughs:
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(color=color, size=10),
                name=borough
            ))

    fig.update_layout(
        height=650,
        xaxis_title="Demand Score",
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", y=-0.1)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Boxplot for distribution
    st.subheader("📦 Demand Score Distribution by Borough")
    fig2 = px.box(
        fdf, x="neighbourhood_group_cleansed", y="demand_score",
        color="neighbourhood_group_cleansed",
        color_discrete_map=BOROUGH_COLORS,
        labels={"neighbourhood_group_cleansed": "Borough", "demand_score": "Demand Score"},
        points=False
    )
    fig2.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 5: SEASONALITY
# ══════════════════════════════════════════════════════════
with tabs[4]:
    st.subheader("📅 Review Activity by Month (Seasonality Proxy)")
    st.caption("Month of last review signals when listings are most actively booked. Peak months = peak demand seasons.")

    monthly_sorted = monthly.copy()
    monthly_sorted["last_review_month_name"] = pd.Categorical(
        monthly_sorted["last_review_month_name"], categories=MONTH_ORDER, ordered=True
    )
    monthly_sorted = monthly_sorted.sort_values("last_review_month_name")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=monthly_sorted["last_review_month_name"],
        y=monthly_sorted["review_activity"],
        name="Total Review Activity",
        marker_color="#457B9D", opacity=0.8
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=monthly_sorted["last_review_month_name"],
        y=monthly_sorted["avg_occupancy"],
        name="Avg Occupancy %",
        mode="lines+markers",
        line=dict(color="#E63946", width=2),
        marker=dict(size=8)
    ), secondary_y=True)
    fig.update_yaxes(title_text="Review Activity (total)", secondary_y=False)
    fig.update_yaxes(title_text="Avg Occupancy (%)", secondary_y=True)
    fig.update_layout(height=450, legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

    # Borough breakdown by month
    st.subheader("🗓️ Monthly Activity by Borough")
    monthly_borough = (
        fdf.dropna(subset=["last_review_month_name"])
        .groupby(["last_review_month_name", "neighbourhood_group_cleansed"])
        ["number_of_reviews"].sum().reset_index()
    )
    monthly_borough["last_review_month_name"] = pd.Categorical(
        monthly_borough["last_review_month_name"], categories=MONTH_ORDER, ordered=True
    )
    monthly_borough = monthly_borough.sort_values("last_review_month_name")

    fig2 = px.bar(
        monthly_borough,
        x="last_review_month_name", y="number_of_reviews",
        color="neighbourhood_group_cleansed",
        color_discrete_map=BOROUGH_COLORS,
        barmode="stack",
        labels={
            "last_review_month_name": "Month",
            "number_of_reviews": "Review Count",
            "neighbourhood_group_cleansed": "Borough"
        }
    )
    fig2.update_layout(height=400, legend=dict(orientation="h"))
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 6: LISTINGS VS OCCUPIED PER AREA
# ══════════════════════════════════════════════════════════
with tabs[5]:
    st.subheader("🏗️ Total Listings vs Occupied Listings by Neighbourhood")
    st.caption("Coloured by borough population density. Taller gap = more inactive/empty listings.")

    top_n3 = st.slider("Top N neighbourhoods by total listings", 10, 40, 25, key="t6")

    listings_occ = (
        fdf.groupby(["neighbourhood_cleansed", "neighbourhood_group_cleansed"]).agg(
            total=("id", "count"),
            occupied=("is_occupied", "sum"),
            density=("borough_density", "first")
        ).reset_index()
        .sort_values("total", ascending=False).head(top_n3)
    )
    listings_occ["unoccupied"] = listings_occ["total"] - listings_occ["occupied"]
    listings_occ["occ_rate"] = (listings_occ["occupied"] / listings_occ["total"] * 100).round(1)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=listings_occ["neighbourhood_cleansed"],
        y=listings_occ["occupied"],
        name="Occupied",
        marker=dict(
            color=listings_occ["density"],
            colorscale="Blues",
            showscale=True,
            colorbar=dict(title="Pop. Density")
        )
    ))
    fig.add_trace(go.Bar(
        x=listings_occ["neighbourhood_cleansed"],
        y=listings_occ["unoccupied"],
        name="Unoccupied",
        marker_color="rgba(150,150,150,0.3)"
    ))
    fig.add_trace(go.Scatter(
        x=listings_occ["neighbourhood_cleansed"],
        y=listings_occ["occ_rate"],
        name="Occupancy Rate %",
        mode="lines+markers",
        yaxis="y2",
        line=dict(color="#E63946", width=2),
        marker=dict(size=7)
    ))
    fig.update_layout(
        barmode="stack",
        yaxis2=dict(overlaying="y", side="right", title="Occupancy Rate (%)"),
        xaxis_tickangle=-45,
        height=550,
        legend=dict(orientation="h", y=-0.3)
    )
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 7: DEMAND / SQ FT
# ══════════════════════════════════════════════════════════
with tabs[6]:
    st.subheader("📐 Demand per Sq Ft Analysis")
    st.caption("Only 851 listings include sq ft in their description. Higher demand/sqft = more efficient high-demand space.")

    sqft_df = fdf[fdf["sqft"].notna() & (fdf["demand_score"] > 0)].copy()
    st.info(f"📌 {len(sqft_df):,} listings with sq ft data available out of {len(fdf):,} total.")

    col1, col2 = st.columns(2)

    with col1:
        # Scatter: sqft vs demand score
        fig = px.scatter(
            sqft_df, x="sqft", y="demand_score",
            color="neighbourhood_group_cleansed",
            color_discrete_map=BOROUGH_COLORS,
            labels={
                "sqft": "Size (sq ft)",
                "demand_score": "Demand Score",
                "neighbourhood_group_cleansed": "Borough"
            },
            opacity=0.6,
            trendline="ols",
            title="Size vs Demand Score"
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Avg demand per sqft by borough
        dpsf = sqft_df.groupby("neighbourhood_group_cleansed")["demand_per_sqft"].mean().round(4).reset_index()
        dpsf.columns = ["Borough", "Demand per Sq Ft"]
        fig2 = px.bar(
            dpsf, x="Borough", y="Demand per Sq Ft",
            color="Borough", color_discrete_map=BOROUGH_COLORS,
            text="Demand per Sq Ft",
            title="Avg Demand per Sq Ft by Borough"
        )
        fig2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig2.update_layout(showlegend=False, height=420)
        st.plotly_chart(fig2, use_container_width=True)

    # Top neighbourhoods by demand/sqft
    st.subheader("🏆 Top Neighbourhoods by Demand / Sq Ft")
    top_dpsf = (
        sqft_df.groupby(["neighbourhood_cleansed", "neighbourhood_group_cleansed"])
        ["demand_per_sqft"].mean().round(4).reset_index()
        .sort_values("demand_per_sqft", ascending=False).head(15)
    )
    fig3 = px.bar(
        top_dpsf, x="demand_per_sqft", y="neighbourhood_cleansed",
        orientation="h", color="neighbourhood_group_cleansed",
        color_discrete_map=BOROUGH_COLORS,
        labels={
            "demand_per_sqft": "Demand per Sq Ft",
            "neighbourhood_cleansed": "Neighbourhood",
            "neighbourhood_group_cleansed": "Borough"
        }
    )
    fig3.update_layout(yaxis=dict(autorange="reversed"), showlegend=True, height=500)
    st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 8: AI INSIGHTS
# ══════════════════════════════════════════════════════════
with tabs[7]:
    st.subheader("🤖 AI Business Insights")
    st.markdown("Ask the AI analyst anything about the filtered dataset.")

    question = st.text_input(
        "Your question:",
        placeholder="e.g. Which borough offers the best VFM for a solo traveller?"
    )

    if st.button("Generate Insight") and question:
        with st.spinner("Analysing..."):

            top_demand = (
                fdf.groupby("neighbourhood_cleansed")["demand_score"]
                .mean().sort_values(ascending=False).head(10).round(2).to_string()
            )
            top_vfm = (
                fdf.groupby("neighbourhood_cleansed")["vfm_score"]
                .mean().sort_values(ascending=False).head(10).round(2).to_string()
            )
            borough_summary = (
                fdf.groupby("neighbourhood_group_cleansed").agg(
                    listings=("id","count"),
                    occupied=("is_occupied","sum"),
                    avg_occupancy=("occupancy_rate_pct","mean"),
                    avg_demand=("demand_score","mean"),
                    avg_vfm=("vfm_score","mean")
                ).round(2).to_string()
            )
            room_occ = (
                fdf.groupby("room_type")["occupancy_rate_pct"]
                .mean().round(1).to_string()
            )

            prompt = f"""
You are a senior Airbnb business intelligence analyst for NYC.
Answer the question using the data provided. Be concise, specific, and reference actual numbers.

FILTERS ACTIVE: Boroughs={boroughs}, Room types={room_types}, Min reviews={min_reviews}
Total listings: {len(fdf):,} | Avg occupancy: {fdf['occupancy_rate_pct'].mean():.1f}% | Avg VFM: {fdf['vfm_score'].mean():.1f}

NOTE: Price data is unavailable in this dataset. Demand score (0-100) is used as a proxy,
derived from occupancy rate (60%) + review velocity (40%). VFM = (Rating × Demand) / Capacity.

BOROUGH SUMMARY:
{borough_summary}

TOP NEIGHBOURHOODS BY DEMAND:
{top_demand}

TOP NEIGHBOURHOODS BY VFM:
{top_vfm}

OCCUPANCY BY ROOM TYPE:
{room_occ}

QUESTION: {question}
"""
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}]
            )
            st.markdown("### 💡 AI Response")
            st.markdown(response.choices[0].message.content)

st.divider()
st.caption("Data: Inside Airbnb NYC · AI: Groq (Llama 3.3 70B) · Built with Streamlit & Plotly")