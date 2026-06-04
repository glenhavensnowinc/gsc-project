import streamlit as st
import pandas as pd
import numpy as np
import pgeocode
import joblib
import os
import sys
import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from storage import save_estimate, load_estimates

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "perInchModel.pkl")

st.set_page_config(
    page_title="Per-Inch Pricing",
    page_icon="🌨️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("pi_last_zip", ""),
    ("pi_avg_snowfall", 22.0),
    ("pi_snowfall_source", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# ── Snowfall auto-populate (mirrors app.py) ───────────────────────────────────
@st.cache_data
def build_snowfall_lookup():
    df = pd.read_csv(os.path.join(BASE_DIR, "Zip_Snowfall_Reference.csv"), encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df["Zip Code"] = df["Zip Code"].astype(str).str.strip().str.zfill(5)
    nomi   = pgeocode.Nominatim("us")
    coords = nomi.query_postal_code(df["Zip Code"].tolist())
    df     = df.copy()
    df["lat"] = coords["latitude"].values
    df["lon"] = coords["longitude"].values
    return df.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def find_nearest_snowfall(zip_code):
    try:
        nomi   = pgeocode.Nominatim("us")
        target = nomi.query_postal_code(str(zip_code).strip())
        if pd.isna(target.latitude) or pd.isna(target.longitude):
            return None, None
        ref_df    = build_snowfall_lookup()
        distances = np.sqrt(
            (ref_df["lat"] - target.latitude) ** 2 +
            (ref_df["lon"] - target.longitude) ** 2
        )
        nearest = ref_df.loc[distances.idxmin()]
        return float(nearest["Avg Snowfall (15-Year)"]), nearest["Zip Code"]
    except Exception:
        return None, None


# ── Feature engineering (must match PerInchModelGeneration.py exactly) ────────
def create_features(df):
    df = df.copy()

    df["log_acreage"]         = np.log1p(df["Total Acreage"])
    df["sqrt_acreage"]        = np.sqrt(df["Total Acreage"])
    df["log_acreage_squared"] = df["log_acreage"] ** 2
    df["acreage_squared"]     = df["Total Acreage"] ** 2

    try:
        df["acreage_bin"] = pd.qcut(df["Total Acreage"], q=5, labels=False, duplicates="drop")
    except Exception:
        df["acreage_bin"] = 2

    acreage_33 = df["Total Acreage"].quantile(0.33)
    acreage_67 = df["Total Acreage"].quantile(0.67)
    df["is_small"]  = (df["Total Acreage"] < acreage_33).astype(int)
    df["is_medium"] = ((df["Total Acreage"] >= acreage_33) & (df["Total Acreage"] < acreage_67)).astype(int)
    df["is_large"]  = (df["Total Acreage"] > acreage_67).astype(int)

    df["log_snowfall"]           = np.log1p(df["Avg Snowfall (15-Year)"])
    df["snowfall_x_log_acreage"] = df["Avg Snowfall (15-Year)"] * df["log_acreage"]
    df["snowfall_squared"]       = df["Avg Snowfall (15-Year)"] ** 2

    return df


def predict_cost(total_acreage, avg_snowfall, property_type, property_region):
    try:
        config        = load_model()
        model         = config["model"]
        feature_cols  = config["feature_cols"]
        regional_stats = config["regional_stats"]

        prop_data = pd.DataFrame([{
            "Total Acreage":          total_acreage,
            "Avg Snowfall (15-Year)": avg_snowfall,
            "Property Type":          property_type,
            "Property Region":        property_region,
            "is_retail":     int(property_type == "Retail"),
            "is_industrial": int(property_type == "Industrial"),
            "is_office":     int(property_type == "Office"),
            "is_medical":    int(property_type == "Medical"),
        }])

        prop_data = create_features(prop_data)

        region = property_region.strip()
        if region in regional_stats.index:
            prop_data["region_cost_mean"]     = regional_stats.loc[region, "region_cost_mean"]
            prop_data["region_acreage_mean"]  = regional_stats.loc[region, "region_acreage_mean"]
            prop_data["region_snowfall_mean"] = regional_stats.loc[region, "region_snowfall_mean"]
        else:
            prop_data["region_cost_mean"]     = regional_stats["region_cost_mean"].mean()
            prop_data["region_acreage_mean"]  = regional_stats["region_acreage_mean"].mean()
            prop_data["region_snowfall_mean"] = regional_stats["region_snowfall_mean"].mean()

        avail = [c for c in feature_cols if c in prop_data.columns]
        return float(model.predict(prop_data[avail])[0]), "✅ Using trained per-inch model", "green"

    except Exception as e:
        fallback = 80 * total_acreage + (avg_snowfall * 5)
        return fallback, f"⚠️ Fallback calculation: {e}", "orange"


def calculate_markup_prices(base_cost, markups):
    return {f"{m*100:.0f}%": base_cost / (1 - m) for m in markups}


# ── UI ────────────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.image(os.path.join(BASE_DIR, "logo.png"), width=300)

st.markdown(
    '<h1 style="text-align:center;color:#2E86AB;">GSC Per-Inch Contract Pricing Tool</h1>',
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("Property Details")

site_name = st.sidebar.text_input(
    "Site Name",
    placeholder="e.g. Walmart - Norristown PA",
    help="Name this estimate for the Saved Estimates page",
)

total_acreage = st.sidebar.number_input(
    "Total Acreage",
    min_value=0.1, max_value=500.0, value=10.0, step=0.1,
)

property_type = st.sidebar.selectbox(
    "Property Type",
    options=["Retail", "Industrial", "Office", "Medical", "Residential"],
)

property_region = st.sidebar.selectbox(
    "Property Region",
    options=["Philly Metro", "Central", "West", "North", "National", "East"],
)

zip_code = st.sidebar.text_input(
    "Zip Code",
    value="19464",
    help="Auto-populates average snowfall from the nearest reference zip",
)

if zip_code and zip_code != st.session_state["pi_last_zip"]:
    st.session_state["pi_last_zip"] = zip_code
    snowfall_val, matched_zip = find_nearest_snowfall(zip_code)
    if snowfall_val is not None:
        st.session_state["pi_avg_snowfall"]    = snowfall_val
        st.session_state["pi_snowfall_source"] = matched_zip

avg_snowfall = st.sidebar.number_input(
    "Average Snowfall (15-Year)",
    min_value=0.0, max_value=100.0, step=0.5,
    key="pi_avg_snowfall",
    help="Auto-populated from nearest reference zip. Override manually if needed.",
)

if st.session_state["pi_snowfall_source"]:
    st.sidebar.caption(f"Snowfall sourced from zip {st.session_state['pi_snowfall_source']}")

# ── Prediction ────────────────────────────────────────────────────────────────
predicted_cost, model_status, model_color = predict_cost(
    total_acreage, avg_snowfall, property_type, property_region
)

st.markdown(f'<p style="color:{model_color};">{model_status}</p>', unsafe_allow_html=True)

# ── Main metrics ──────────────────────────────────────────────────────────────
col_main, col_summary = st.columns([2, 1])

with col_main:
    st.header("Pricing Analysis")
    st.subheader("Sub Base Cost")

    m1, m2 = st.columns(2)
    with m1:
        st.metric("Predicted Base Cost", f"${predicted_cost:,.2f}",
                  help="Direct subcontractor cost for this per-inch contract")
    with m2:
        cost_per_acre = predicted_cost / total_acreage if total_acreage > 0 else 0
        st.metric("Implied Cost / Acre", f"${cost_per_acre:,.2f}",
                  help="For reference only — this contract type prices by total site, not per acre")

with col_summary:
    st.header("Property Summary")
    st.markdown(f"""
    <div style="background-color:#f0f2f6;padding:1rem;border-radius:0.5rem;">
    <strong>Property Details:</strong><br>
    📍 Region: {property_region}<br>
    🏢 Type: {property_type}<br>
    📏 Acreage: {total_acreage} acres<br>
    ❄️ Snowfall: {avg_snowfall}" (15-yr avg)<br>
    📮 Zip Code: {zip_code}
    </div>
    """, unsafe_allow_html=True)

# ── Markup table ──────────────────────────────────────────────────────────────
st.header("Markup Pricing Options")

markups = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
markup_prices = calculate_markup_prices(predicted_cost, markups)
markup_rows = []
for m in markups:
    pct     = f"{m*100:.0f}%"
    price   = markup_prices[pct]
    profit  = price - predicted_cost
    margin  = m * 100
    markup_rows.append({
        "Markup":        pct,
        "Total Price":   f"${price:,.2f}",
        "Profit":        f"${profit:,.2f}",
        "Profit Margin": f"{margin:.0f}%",
    })

st.dataframe(pd.DataFrame(markup_rows), use_container_width=True, hide_index=True)

# ── Notes + Save ──────────────────────────────────────────────────────────────
st.divider()

notes = st.text_area(
    "Notes",
    placeholder="e.g. High-traffic entry points, salt included, access via rear lot only.",
    height=80,
    help="Optional notes saved with this estimate and printed on the PDF report.",
)

save_col, status_col = st.columns([1, 3])
with save_col:
    if st.button("💾 Save Estimate", type="primary", use_container_width=True):
        if not site_name.strip():
            st.warning("Enter a Site Name before saving.")
        else:
            save_estimate({
                "Saved At":       datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Site Name":      site_name.strip(),
                "Contract Type":  "Per-Inch",
                "Zip Code":       zip_code,
                "Property Type":  property_type,
                "Region":         property_region,
                "Total Acreage":  total_acreage,
                "Avg Snowfall":   avg_snowfall,
                "Predicted Cost": round(predicted_cost, 2),
                "Notes":          notes.strip(),
            })
            st.success(f"Saved **{site_name.strip()}** — view it on the Saved Estimates page.")

with status_col:
    count = len(load_estimates())
    if count:
        st.caption(
            f"{count} estimate{'s' if count != 1 else ''} saved this session — "
            "navigate to **Saved Estimates** in the sidebar to view them."
        )
