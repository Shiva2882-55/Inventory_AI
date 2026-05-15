import streamlit as st
import pandas as pd

from business.abc_xyz import abc_xyz_classification
from business.buffer import calculate_buffer
from business.trends import last_90_days
from data.loader import load_data
from features.feature_engineering import prepare_product_data
from models.benchmark import run_models
from ui.classification_ui import display_classification
from ui.forecast_ui import display_forecast, display_forecast_insights


st.set_page_config(page_title="Inventory AI", page_icon="📦", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #fff5e8 0%, #ffe8cc 100%);
    }
    /* Hide Streamlit top controls */
    #MainMenu {visibility: hidden;}
    [data-testid="stAppDeployButton"] {display: none !important;}
    [data-testid="stToolbar"] {display: none !important;}
    header {visibility: hidden;}

    /* Orange heading theme */
    h1, h2, h3, h4, h5, h6 {
        color: #d35400 !important;
    }
    /* Remove heading link/anchor symbols */
    [data-testid="stHeaderActionElements"] {
        display: none !important;
    }
    a[href^="#"] {
        display: none !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b253a 0%, #133b5c 100%);
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] h5,
    [data-testid="stSidebar"] h6 {
        color: #f4f8ff !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #f8fbff !important;
        border: 1px solid #b7c9da !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] *,
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] input {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        caret-color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] input::placeholder {
        color: #5c6b7a !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] div[role="combobox"] {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] div[role="option"] {
        color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="popover"] * {
        color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] svg {
        fill: #000000 !important;
    }
    div[data-baseweb="popover"] div[role="option"],
    div[data-baseweb="popover"] div[role="listbox"] *,
    div[data-baseweb="popover"] input {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    .block-container {
        padding-top: 1.2rem;
    }
    /* Colorful KPI cards */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        border: 1px solid #ffcc80;
        border-left: 6px solid #ef6c00;
        border-radius: 12px;
        padding: 10px 12px;
        box-shadow: 0 4px 10px rgba(239, 108, 0, 0.12);
    }
    [data-testid="stMetricLabel"] {
        color: #7f3600 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #bf360c !important;
        font-weight: 800 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Inventory Intelligence Platform")
st.caption("Forecasting, stock buffer guidance, and ABC-XYZ segmentation from your sales data.")

with st.expander("Quick Guide For Users"):
    data = load_data()
    data_start = pd.to_datetime(data["date"], errors="coerce").min()
    data_end = pd.to_datetime(data["date"], errors="coerce").max()
    if pd.notna(data_start) and pd.notna(data_end):
        st.caption(
            f"Data coverage in uploaded file: {data_start.strftime('%d-%m-%Y')} to {data_end.strftime('%d-%m-%Y')}."
        )
    else:
        st.caption("Data coverage in uploaded file: unavailable (invalid date values).")
    st.markdown(
        """
        - `Forecast` tab: shows future demand estimate for the selected product.
        - `Market Trend` tab: shows last 90 days of sales movement.
        - `Classification` tab: groups products by value and demand stability.
        - Lower error values usually mean a better model.
        - Use these insights to plan stock, avoid shortages, and reduce overstock.
        """
    )

products = sorted(data["product_name"].unique())

product = st.sidebar.selectbox("Select Product", products)
st.sidebar.caption(f"Products loaded: {len(products):,}")

loading_placeholder = st.empty()
loading_placeholder.markdown(
    """
    <style>
    .loading-overlay {
        position: fixed;
        inset: 0;
        background: rgba(255, 245, 232, 0.88);
        z-index: 99999;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-direction: column;
        pointer-events: all;
    }
    .loading-spinner {
        font-size: 64px;
        color: #d35400;
        animation: spin 1s linear infinite;
        line-height: 1;
    }
    .loading-text {
        margin-top: 12px;
        font-size: 18px;
        font-weight: 600;
        color: #8a3a00;
    }
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    </style>
    <div class="loading-overlay">
        <div class="loading-spinner">⟳</div>
        <div class="loading-text">Loading dashboard...</div>
    </div>
    """,
    unsafe_allow_html=True,
)

df, train, test = prepare_product_data(data, product)
model_table, best_model, best_pred = run_models(train, test)
classification = abc_xyz_classification(data)
loading_placeholder.empty()

tab1, tab2, tab3 = st.tabs(["Forecast", "Market Trend", "Classification"])

with tab1:
    forecast_ctx = display_forecast(
        test,
        best_pred,
        model_table,
        best_model,
        product=product,
    )
    calculate_buffer(df, best_pred)
    display_forecast_insights(**forecast_ctx)

with tab2:
    last_90_days(data, product)

with tab3:
    display_classification(classification, product)
