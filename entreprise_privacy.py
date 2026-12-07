"""Session-local payroll cleanup for Streamlit 1.39.
No persistence, no cross-session deletion, no payroll data in logs.
"""
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

def purge_analysis():
    state = st.session_state
    generation = state.get("entreprise_upload_generation", 0)
    key = f"entreprise_pdf_{generation}"
    ctx = get_script_run_ctx()
    if ctx is None:
        raise RuntimeError("No session context")
    # A rejected upload may no longer be present in widget state. Remove
    # every upload owned by this session, never another customer's files.
    ctx.uploaded_file_mgr.remove_session_files(ctx.session_id)
    uploaded = state.get(key)
    if uploaded is not None:
        uploaded.close()
    for name in list(state.keys()):
        if name.startswith(("entreprise_pdf_", "pd_tech_metrics_", "pd_tech_organisms_")):
            state.pop(name, None)
    state["entreprise_upload_generation"] = generation + 1
