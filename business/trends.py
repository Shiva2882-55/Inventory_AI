import streamlit as st
import pandas as pd

def last_90_days(data):

    max_date = data['date'].max()
    last_90 = data[data['date'] >= max_date - pd.Timedelta(days=90)]

    top = (
        last_90.groupby('product_name')['sale_quantity']
        .sum()
        .sort_values(ascending=False)
        .head(20)
    )

    st.subheader("🔥 Last 90 Days Top Products")
    st.dataframe(top)