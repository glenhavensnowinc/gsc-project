import streamlit as st

pg = st.navigation([
    st.Page("MainEntry.py",          title="Seasonal Pricing",  icon="❄️"),
    st.Page("pages/Per_Inch_Pricing.py",    title="Per-Inch Pricing",  icon="🌨️"),
    st.Page("pages/Saved_Estimates.py",     title="Saved Estimates",   icon="📋"),
])
pg.run()
