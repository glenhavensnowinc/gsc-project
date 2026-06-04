import streamlit as st
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from storage import load_estimates, delete_estimate

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(
    page_title="Saved Estimates",
    page_icon="📋",
    layout="wide"
)


def generate_estimate_pdf(estimate):
    from fpdf import FPDF

    BLUE       = (46, 134, 171)
    DARK       = (30, 30, 30)
    MID        = (80, 80, 80)
    LIGHT_GRAY = (240, 242, 246)
    WHITE      = (255, 255, 255)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    pdf.set_margins(15, 15, 15)

    # ── Header ────────────────────────────────────────────────────
    logo_path = os.path.join(BASE_DIR, "logo.png")
    if os.path.exists(logo_path):
        pdf.image(logo_path, x=15, y=12, h=22)

    pdf.set_font("Helvetica", "B", 17)
    pdf.set_text_color(*BLUE)
    pdf.set_xy(62, 13)
    pdf.cell(0, 9, "GSC Subcontractor Bid Estimate")

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*MID)
    pdf.set_xy(62, 23)
    pdf.cell(0, 6, f"Prepared: {estimate.get('Saved At', '')}")

    pdf.set_draw_color(*BLUE)
    pdf.set_line_width(0.8)
    pdf.line(15, 38, 195, 38)

    # ── Site Name ─────────────────────────────────────────────────
    pdf.set_xy(15, 43)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(*DARK)
    pdf.cell(0, 9, estimate.get("Site Name", "Unnamed Estimate"), ln=True)
    pdf.ln(2)

    # ── Section helper ────────────────────────────────────────────
    def section_header(title):
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(*BLUE)
        pdf.cell(0, 8, title, ln=True)
        pdf.set_draw_color(200, 200, 200)
        pdf.set_line_width(0.3)
        pdf.line(15, pdf.get_y(), 195, pdf.get_y())
        pdf.ln(4)

    def row_pair(label1, val1, label2=None, val2=None, lw=55):
        pdf.set_text_color(*MID)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(lw, 6, label1 + ":", ln=False)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(85 - lw, 6, str(val1), ln=False)
        if label2:
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(lw, 6, label2 + ":", ln=False)
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(0, 6, str(val2), ln=True)
        else:
            pdf.ln()

    is_per_inch = estimate.get("Contract Type") == "Per-Inch"

    # ── Property Details ──────────────────────────────────────────
    section_header("Property Details")
    row_pair("Contract Type",  estimate.get("Contract Type", "Seasonal"),
             "Property Type",  estimate.get("Property Type", "-"))
    row_pair("Region",         estimate.get("Region", "-"),
             "Zip Code",       str(estimate.get("Zip Code", "-")))
    row_pair("Total Acreage",  f"{estimate.get('Total Acreage', 0)} acres",
             "Avg Snowfall",   f"{estimate.get('Avg Snowfall', 0)}\" (15-yr avg)")
    if not is_per_inch:
        row_pair("Sidewalk Acreage", f"{estimate.get('Sidewalk Acreage', 0)} acres",
                 "Complexity",       f"Level {estimate.get('Complexity', '-')}")
    pdf.ln(4)

    # ── Pricing Results ───────────────────────────────────────────
    section_header("Pricing Results")

    def price_row(label, value, bold_value=False):
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(*MID)
        pdf.cell(110, 7, label + ":", ln=False)
        pdf.set_font("Helvetica", "B" if bold_value else "", 10)
        pdf.set_text_color(*DARK)
        pdf.cell(0, 7, value, ln=True)

    if is_per_inch:
        price_row("Predicted Base Cost",
                  f"${estimate.get('Predicted Cost', 0):,.2f}", bold_value=True)
        acreage = float(estimate.get("Total Acreage", 1) or 1)
        implied = estimate.get("Predicted Cost", 0) / acreage
        price_row("Implied Cost / Acre (reference only)", f"${implied:,.2f}")
    else:
        price_row("Base Price / Acre (before complexity)",
                  f"${estimate.get('Base Price/Acre', 0):,.2f}")
        price_row("Final Price / Acre (complexity adjusted)",
                  f"${estimate.get('Final Price/Acre', 0):,.2f}")
        price_row("Total Sub Cost",
                  f"${estimate.get('Total Sub Cost', 0):,.2f}", bold_value=True)
    pdf.ln(4)

    # ── Markup Options Table ──────────────────────────────────────
    section_header("Markup Options")

    if is_per_inch:
        total_sub     = float(estimate.get("Predicted Cost", 0))
        total_acreage = float(estimate.get("Total Acreage", 1) or 1)
        col_w   = [32, 52, 52, 44]
        headers = ["Markup", "Total Price", "Profit", "Margin"]
    else:
        total_sub     = float(estimate.get("Total Sub Cost", 0))
        total_acreage = float(estimate.get("Total Acreage", 1) or 1)
        col_w   = [28, 40, 40, 40, 32]
        headers = ["Markup", "Price / Acre", "Total Price", "Profit", "Margin"]

    markups = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]

    # Header row
    pdf.set_fill_color(*BLUE)
    pdf.set_text_color(*WHITE)
    pdf.set_font("Helvetica", "B", 10)
    for h, w in zip(headers, col_w):
        pdf.cell(w, 8, h, fill=True, align="C", border=0)
    pdf.ln()

    # Data rows
    alt = False
    for m in markups:
        total_price = total_sub / (1 - m)
        price_acre  = total_price / total_acreage
        profit      = total_price - total_sub

        pdf.set_fill_color(*LIGHT_GRAY) if alt else pdf.set_fill_color(*WHITE)
        pdf.set_text_color(*DARK)
        pdf.set_font("Helvetica", "", 10)

        if is_per_inch:
            row = [f"{m*100:.0f}%", f"${total_price:,.2f}",
                   f"${profit:,.2f}", f"{m*100:.0f}%"]
        else:
            row = [f"{m*100:.0f}%", f"${price_acre:,.2f}",
                   f"${total_price:,.2f}", f"${profit:,.2f}", f"{m*100:.0f}%"]
        for val, w in zip(row, col_w):
            pdf.cell(w, 7, val, fill=True, align="C", border=0)
        pdf.ln()
        alt = not alt

    # ── Notes ─────────────────────────────────────────────────────
    notes = estimate.get("Notes", "").strip()
    if notes:
        pdf.ln(4)
        section_header("Notes")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(*MID)
        pdf.multi_cell(0, 6, notes)

    # ── Footer ────────────────────────────────────────────────────
    pdf.set_y(-18)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(160, 160, 160)
    pdf.cell(0, 6, "Glenhaven Snow Company, LLC  |  GSC Subcontractor Bid Pricing Tool", align="C")

    return bytes(pdf.output())


# ── Page UI ───────────────────────────────────────────────────────

st.title("📋 Saved Estimates")

estimates = load_estimates()

if not estimates:
    st.info("No estimates saved yet. Go to the pricing tool and click **Save Estimate** after entering your property details.")
else:
    df = pd.DataFrame(estimates)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.divider()

    # Bulk actions row
    col_csv, col_clear, _ = st.columns([1, 1, 4])
    with col_csv:
        st.download_button(
            label="⬇️ Download CSV",
            data=df.to_csv(index=False),
            file_name="saved_estimates.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_clear:
        if st.button("🗑️ Clear All", type="secondary", use_container_width=True):
            st.session_state["saved_estimates"] = []
            st.rerun()

    st.divider()

    # Per-estimate actions
    st.subheader("Individual Estimate Actions")
    site_labels = [
        f"{i+1}. {r.get('Site Name', 'Unnamed')} — {r.get('Saved At', '')}"
        for i, r in enumerate(estimates)
    ]
    selected_label = st.selectbox("Select an estimate", options=site_labels)
    selected_idx   = site_labels.index(selected_label)
    selected_est   = estimates[selected_idx]

    action_col1, action_col2, _ = st.columns([1, 1, 4])

    with action_col1:
        pdf_bytes = generate_estimate_pdf(selected_est)
        safe_name = selected_est.get("Site Name", "estimate").replace(" ", "_").replace("/", "-")
        st.download_button(
            label="📄 Export PDF",
            data=pdf_bytes,
            file_name=f"{safe_name}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

    with action_col2:
        if st.button("🗑️ Delete Selected", type="secondary", use_container_width=True):
            delete_estimate(selected_idx)
            st.success(f"Deleted: {selected_est.get('Site Name', 'estimate')}")
            st.rerun()
