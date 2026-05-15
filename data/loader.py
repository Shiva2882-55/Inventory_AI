import pandas as pd
import streamlit as st

@st.cache_data
def load_data():
    df = pd.read_csv("overall_product_sale_with_active.csv")

    required_columns = [
        "date",
        "product_name",
        "sale_quantity",
        "sale_value",
        "pts",
        "final_ptr",
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "product_name"]).copy()

    numeric_columns = ["sale_quantity", "sale_value", "pts", "final_ptr"]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[numeric_columns] = df[numeric_columns].fillna(0)
    df["product_name"] = df["product_name"].astype(str).str.strip()
    df = df[df["product_name"] != ""]

    # Keep only active products when activity flag exists.
    active_col = None
    for col in ["is_Active", "is_active", "isActive", "active_flag"]:
        if col in df.columns:
            active_col = col
            break
    if active_col:
        df = df[df[active_col].astype(str).str.strip().str.upper() == "Y"].copy()

    # Remove impossible negatives and keep the most recent duplicate rows.
    df["sale_quantity"] = df["sale_quantity"].clip(lower=0)
    df["sale_value"] = df["sale_value"].clip(lower=0)
    df = df.sort_values("date").drop_duplicates(
        subset=["date", "product_name"], keep="last"
    )

    df["unit_price"] = (df["sale_value"] / df["sale_quantity"].replace(0, pd.NA)).fillna(0)
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.dayofweek
    return df
