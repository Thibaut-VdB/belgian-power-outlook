"""Belgian Power Outlook: Streamlit hosts the Python forecasting; the interface is a phone-style web app."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from core import Forecaster, fetch_prices, fetch_weather_forecast, load_demo, TZ, MODELS
import payload

st.set_page_config(page_title="Belgian Power Outlook", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
#MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {display:none !important;}
html, body, .stApp, [data-testid="stAppViewContainer"] {background:#0d0e12 !important;}
.block-container {padding:0 !important; max-width:100% !important;}
iframe {display:block; height:calc(100dvh - 56px) !important; min-height:560px;}
</style>""", unsafe_allow_html=True)

HERE = Path(__file__).parent


@st.cache_resource
def get_model():
    return Forecaster()


@st.cache_data(ttl=3 * 3600, show_spinner="Fetching the latest prices and weather forecast…")
def get_data():
    try:
        return fetch_prices(), fetch_weather_forecast(), "live", pd.Timestamp.now(tz=TZ)
    except Exception as e:
        p, w = load_demo()
        return p, w, f"demo ({type(e).__name__})", pd.Timestamp.now(tz=TZ)


@st.cache_resource(show_spinner="Preparing the backtest and model comparison…")
def get_static():
    bt = pd.read_csv(MODELS / "backtest.csv", index_col=0)
    bt.index = pd.to_datetime(bt.index, utc=True).tz_convert(TZ)
    return payload.static_blocks(bt, get_model().meta)


@st.cache_data(ttl=3 * 3600, show_spinner="Running the forecast model…")
def get_payload(prices, wx, mode, fetched, track_sig):
    # track_sig changes whenever the daily robot adds a forecast, so the live record refreshes at once
    data = payload.build(get_model(), prices, wx, mode, fetched, get_static())
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def get_page(data_json):
    # the template is read on every run, so a new app.html shows up without a reboot
    html = (HERE / "frontend" / "app.html").read_text()
    html = html.replace("/*__CHARTJS__*/", (HERE / "frontend" / "chart.umd.js").read_text())
    return html.replace("/*__DATA__*/", data_json)


prices, wx, mode, fetched = get_data()
track_file = HERE / "track" / "forecasts.csv"
track_sig = f"{track_file.stat().st_mtime}-{track_file.stat().st_size}" if track_file.exists() else "none"
st.iframe(get_page(get_payload(prices, wx, mode, fetched, track_sig)), height=900)
