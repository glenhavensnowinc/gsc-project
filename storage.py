import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Storage interface — to swap to a real backend (Google Sheets, Supabase, etc.)
# replace the bodies of load_estimates(), save_estimate(), and delete_estimate()
# with calls to your backend. The rest of the app never touches storage directly.
# ─────────────────────────────────────────────────────────────────────────────

def load_estimates():
    return st.session_state.get('saved_estimates', [])

def save_estimate(record):
    estimates = load_estimates()
    estimates.append(record)
    st.session_state['saved_estimates'] = estimates

def delete_estimate(index):
    estimates = load_estimates()
    if 0 <= index < len(estimates):
        estimates.pop(index)
        st.session_state['saved_estimates'] = estimates
