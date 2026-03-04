# 🏙️ NYC Airbnb Intelligence Dashboard

An end-to-end Business Intelligence project powered by real Airbnb data and AI-generated insights.

## 🔍 What it does
- **ETL Pipeline** — ingests and cleans 36,000+ real NYC Airbnb listings
- **AI Insights Layer** — uses an LLM to auto-generate business analysis from the data
- **Interactive Dashboard** — Streamlit + Plotly dashboard with filters and a live AI Q&A interface

## 🛠️ Tech Stack
- Python (pandas, plotly, streamlit)
- Groq API (Llama 3.3 70B)
- Inside Airbnb dataset (NYC)

## 🚀 How to run locally
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Add a `.env` file with your `GROQ_API_KEY`
4. Download the NYC listings dataset from [Inside Airbnb](http://insideairbnb.com/get-the-data) and place it in the root folder as `listings.csv.gz`
5. Run ETL: `python etl.py`
6. Launch dashboard: `streamlit run app.py`

## 📊 Key Findings
- Superhosts achieve **37.7% occupancy** vs **6.9%** for non-superhosts
- Outer borough neighbourhoods like Little Neck and Douglaston outperform Manhattan in occupancy
- Instant bookable listings show higher occupancy across all room types

## 📁 Project Structure
```
├── etl.py              # Data extraction, cleaning, transformation
├── insights.py         # AI-generated business insights
├── app.py              # Streamlit dashboard
├── requirements.txt    # Dependencies
└── README.md
```