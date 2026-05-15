import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd


def _show_scrollable_table(df: pd.DataFrame, hide_index: bool = False, max_rows: int = 10) -> None:
    visible_rows = min(max_rows, len(df))
    table_height = 38 + (visible_rows * 35)
    st.dataframe(df, use_container_width=True, hide_index=hide_index, height=table_height)


def _format_indian_number(value: object) -> str:
    n = int(round(float(value)))
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) <= 3:
        return f"{sign}{s}"
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return f"{sign}{','.join(parts)},{last3}"


def _format_lakh(value: object) -> str:
    v = float(value)
    if abs(v) >= 100000:
        s = f"{v / 100000:.1f}".rstrip("0").rstrip(".")
        return f"{s}L"
    return _format_indian_number(v)


def _wrap_product_name(value: object, max_len: int = 24) -> str:
    text = "" if value is None else str(value).strip()
    if not text or len(text) <= max_len or " " not in text:
        return text

    words = text.split()
    best_split = 1
    best_diff = float("inf")
    for i in range(1, len(words)):
        left = " ".join(words[:i])
        right = " ".join(words[i:])
        diff = abs(len(left) - len(right))
        if diff < best_diff:
            best_diff = diff
            best_split = i

    return f"{' '.join(words[:best_split])}\n{' '.join(words[best_split:])}"


def _add_classification_insights(classification: pd.DataFrame, product: str) -> None:
    work = classification.copy()
    work["sale_value"] = pd.to_numeric(work["sale_value"], errors="coerce").fillna(0.0)
    work["sale_quantity"] = pd.to_numeric(work["sale_quantity"], errors="coerce").fillna(0.0)
    if "available_quantity" in work.columns:
        work["available_quantity"] = pd.to_numeric(work["available_quantity"], errors="coerce").fillna(0.0)
    else:
        work["available_quantity"] = 0.0

    selected = work[work["product_name"] == product]
    if selected.empty:
        st.markdown("### Overall Insights")
        st.markdown("- Selected product not found in the classified dataset for deeper analytics.")
        return

    s = selected.iloc[0]
    total_products = max(int(work["product_name"].nunique()), 1)
    total_value = float(work["sale_value"].sum())
    total_qty = float(work["sale_quantity"].sum())
    rev_share = float(s["sale_value"] / total_value * 100) if total_value > 0 else 0.0
    qty_share = float(s["sale_quantity"] / total_qty * 100) if total_qty > 0 else 0.0

    work_sorted_rev = work.sort_values("sale_value", ascending=False).reset_index(drop=True)
    work_sorted_qty = work.sort_values("sale_quantity", ascending=False).reset_index(drop=True)
    rev_rank = int(work_sorted_rev.index[work_sorted_rev["product_name"] == product][0]) + 1
    qty_rank = int(work_sorted_qty.index[work_sorted_qty["product_name"] == product][0]) + 1
    rev_pctile = float((1 - (rev_rank - 1) / total_products) * 100)
    qty_pctile = float((1 - (qty_rank - 1) / total_products) * 100)

    cat = str(s["Category"])
    cat_group = work[work["Category"] == cat]
    cat_n = int(cat_group["product_name"].nunique())
    cat_value_share = float(cat_group["sale_value"].sum() / total_value * 100) if total_value > 0 else 0.0
    cat_qty_share = float(cat_group["sale_quantity"].sum() / total_qty * 100) if total_qty > 0 else 0.0

    stock_cover_days = float(s["available_quantity"] / s["sale_quantity"] * 90) if float(s["sale_quantity"]) > 0 else 0.0
    unit_value = float(s["sale_value"] / s["sale_quantity"]) if float(s["sale_quantity"]) > 0 else 0.0
    portfolio_hhi = float(((work["sale_value"] / total_value).pow(2)).sum()) if total_value > 0 else 0.0
    imbalance = abs(rev_share - qty_share)
    top_a_share = float(work[work["ABC"] == "A"]["sale_value"].sum() / total_value * 100) if total_value > 0 else 0.0
    top_x_share = float(work[work["XYZ"] == "X"]["sale_quantity"].sum() / total_qty * 100) if total_qty > 0 else 0.0

    insights = [
        f"`{product}` contributes `{rev_share:,.2f}%` of portfolio revenue and `{qty_share:,.2f}%` of volume, quantifying true portfolio dependence.",
        f"Revenue rank is `{rev_rank}/{total_products}` (top `{rev_pctile:,.1f}%`), while demand rank is `{qty_rank}/{total_products}` (top `{qty_pctile:,.1f}%`).",
        f"Current category `{cat}` contains `{cat_n}` products, representing `{cat_value_share:,.1f}%` of value and `{cat_qty_share:,.1f}%` of volume.",
        f"Value-per-unit for the selected product is `{unit_value:,.2f}`, useful for prioritizing fill-rate when constrained.",
        f"Revenue-vs-volume share gap is `{imbalance:,.2f}` points; larger gaps indicate pricing/mix sensitivity rather than pure demand scale.",
        f"Approximate stock cover based on available quantity is `{stock_cover_days:,.1f}` demand-days at historical pace.",
        f"Portfolio revenue concentration (HHI) is `{portfolio_hhi:,.4f}`; higher values imply stronger dependence on fewer SKUs.",
        f"ABC concentration check: A-class products hold `{top_a_share:,.1f}%` of revenue, guiding service focus and review frequency.",
        f"XYZ concentration check: X-class products hold `{top_x_share:,.1f}%` of quantity, guiding replenishment cadence.",
        f"For `{cat}`, planning should align with both value criticality and demand behavior to reduce stockout cost and excess holding.",
    ]

    st.markdown("### Overall Insights")
    for item in insights:
        st.markdown(f"- {item}")


def display_classification(classification, product):
    if classification.empty:
        st.info("Classification is unavailable for the current dataset.")
        return

    revenue_class_map = {"A": "High Revenue", "B": "Medium Revenue", "C": "Low Revenue"}
    demand_class_map = {"X": "High Demand", "Y": "Medium Demand", "Z": "Low Demand"}
    category_desc_map = {
        "AX": "High Revenue High Demand",
        "AY": "High Revenue Medium Demand",
        "AZ": "High Revenue Low Demand",
        "BX": "Medium Revenue High Demand",
        "BY": "Medium Revenue Medium Demand",
        "BZ": "Medium Revenue Low Demand",
        "CX": "Low Revenue High Demand",
        "CY": "Low Revenue Medium Demand",
        "CZ": "Low Revenue Low Demand",
    }

    class_table = classification.copy()
    class_table["Revenue Class"] = class_table["ABC"].map(revenue_class_map)
    class_table["Demand Class"] = class_table["XYZ"].map(demand_class_map)
    class_table = class_table[
        ["product_name", "Revenue Class", "Demand Class", "Category"]
    ].rename(
        columns={
            "product_name": "Product Name",
            "Category": "Final Category",
        }
    )

    st.markdown("### Product Classification")
    selected_row = class_table[class_table["Product Name"] == product].copy()
    if selected_row.empty:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Product", product if product else "-")
        k2.metric("Revenue Class", "-")
        k3.metric("Demand Class", "-")
        k4.metric("Final Category", "-")
    else:
        details = selected_row.iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Product", str(details["Product Name"]))
        k2.metric("Revenue Class", str(details["Revenue Class"]))
        k3.metric("Demand Class", str(details["Demand Class"]))
        k4.metric("Final Category", str(details["Final Category"]))

    st.subheader("ABC-XYZ Classification")
    st.caption(
        "Key insight: segments products by revenue and demand behavior to define stocking, service, and control priorities."
    )
    with st.expander("ABC-XYZ Description"):
        st.markdown(
            """
            - ABC is based on cumulative Sale Value (Revenue) by product.
            - Calculation: cum revenue % = running sale value / total sale value
            - A: products in top 0-20% cumulative revenue.
            - B: products in 21-50% cumulative revenue.
            - C: products in 51-100% cumulative revenue.
            - XYZ is based on cumulative Sale Quantity by product.
            - Calculation: cum quantity % = running sale quantity / total sale quantity
            - X: products in top 0-20% cumulative quantity.
            - Y: products in 21-50% cumulative quantity.
            - Z: products in 51-100% cumulative quantity.
            """
        )
    show_cols = [
        "product_name",
        "sale_quantity",
        "sale_value",
        "ABC",
        "XYZ",
        "Category",
    ]
    table = classification[show_cols].rename(
        columns={
            "product_name": "Product Name",
            "sale_quantity": "Sale Quantity",
            "sale_value": "Sale Value",
        }
    )
    table["Sale Quantity"] = pd.to_numeric(table["Sale Quantity"], errors="coerce").fillna(0).round(0).astype(int)
    table["Sale Value"] = pd.to_numeric(table["Sale Value"], errors="coerce").fillna(0).round(0).astype(int)
    table["Product Name"] = table["Product Name"].apply(_wrap_product_name)
    table.index = range(1, len(table) + 1)
    table_display = table.copy()
    table_display["Sale Value"] = table_display["Sale Value"].apply(_format_lakh)
    table_display["Sale Quantity"] = table_display["Sale Quantity"].apply(_format_indian_number)
    _show_scrollable_table(table_display)

    cat_counts = classification["Category"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(cat_counts.index, cat_counts.values, color="#219EBC")
    ax.set_title("Product Mix by ABC-XYZ Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.2,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.markdown("### Category Wise Product Tables")
    st.caption(
        "Key insight: gives action-ready product lists per category so teams can execute category-specific planning."
    )
    st.markdown(
        """
        <style>
        h4 {
            font-size: 0.95rem !important;
            margin-bottom: 0.15rem !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.15rem !important;
            line-height: 1.1 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    base = classification.rename(
        columns={
            "product_name": "Product Name",
            "sale_value": "Sale Value",
            "sale_quantity": "Sale Quantity",
            "available_quantity": "Available Quantity",
            "Category": "Final Category",
        }
    ).copy()

    layout_rows = [
        ["AX", "AY", "AZ"],
        ["BX", "BY", "BZ"],
        ["CX", "CY", "CZ"],
    ]
    out_cols = ["Product Name", "Sale Value", "Sale Quantity"]

    for row in layout_rows:
        cols = st.columns(3)
        for idx, cat in enumerate(row):
            with cols[idx]:
                cat_df = base[base["Final Category"] == cat].copy()
                desc = category_desc_map.get(cat, "Category Mix")

                total_products = int(cat_df["Product Name"].nunique())
                total_revenue = float(cat_df["Sale Value"].sum()) if not cat_df.empty else 0.0
                total_quantity = float(cat_df["Sale Quantity"].sum()) if not cat_df.empty else 0.0

                st.markdown(f"#### {cat} - {desc}")
                st.metric("Total Products", f"{total_products:,}")
                st.metric("Total Revenue", f"{total_revenue:,.0f}")
                st.metric("Total Quantity", f"{total_quantity:,.0f}")

                if cat_df.empty:
                    st.caption("No products in this category.")
                else:
                    cat_show = cat_df[out_cols].copy()
                    cat_show["Sale Value"] = pd.to_numeric(cat_show["Sale Value"], errors="coerce").fillna(0).round(0).astype(int)
                    cat_show["Sale Quantity"] = pd.to_numeric(cat_show["Sale Quantity"], errors="coerce").fillna(0).round(0).astype(int)
                    cat_show["Product Name"] = cat_show["Product Name"].apply(_wrap_product_name)
                    cat_show = cat_show.sort_values("Sale Value", ascending=False).reset_index(drop=True)
                    cat_show.index = range(1, len(cat_show) + 1)
                    cat_show_display = cat_show.copy()
                    cat_show_display["Sale Value"] = cat_show_display["Sale Value"].apply(_format_lakh)
                    cat_show_display["Sale Quantity"] = cat_show_display["Sale Quantity"].apply(_format_indian_number)
                    _show_scrollable_table(cat_show_display)

    _add_classification_insights(classification, product)
