"""Entry point for Streamlit Community Cloud: start the API, then show the app.

Locally and in Docker the two are started separately and this file is not used.
"""
import runpy
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.api_process import ROOT, start_api  # noqa: E402


# validate: start a new one if the old process has died (for example, out of memory)
@st.cache_resource(show_spinner="Starting the model...",
                   validate=lambda proc: proc is None or proc.poll() is None)
def api():
    return start_api()


api()
runpy.run_path(str(ROOT / "app" / "streamlit_app.py"), run_name="__main__")
