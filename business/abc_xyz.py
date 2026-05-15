import numpy as np
import pandas as pd

def abc_xyz_classification(data):
    working = data.copy()

    # Core product totals for display columns.
    totals = (
        working.groupby("product_name", as_index=False)
        .agg(
            sale_quantity=("sale_quantity", "sum"),
            sale_value=("sale_value", "sum"),
        )
    )
    if "available_quantity" in working.columns:
        latest_available = (
            working.sort_values("date")
            .groupby("product_name", as_index=False)["available_quantity"]
            .last()
        )
    else:
        latest_available = totals[["product_name"]].copy()
        latest_available["available_quantity"] = 0
    totals = totals.merge(latest_available, on="product_name", how="left")
    totals["available_quantity"] = totals["available_quantity"].fillna(0)

    # ABC by revenue contribution
    abc = totals[["product_name", "sale_value"]].sort_values("sale_value", ascending=False)
    revenue_total = abc["sale_value"].sum()
    abc["cum_pct"] = abc["sale_value"].cumsum() / (revenue_total if revenue_total else 1)
    abc["cum_pct"] = abc["sale_value"].cumsum() / abc["sale_value"].sum()

    abc["ABC"] = np.where(
        abc["cum_pct"] <= 0.20,
        "A",
        np.where(abc["cum_pct"] <= 0.50, "B", "C"),
    )

    # XYZ by quantity contribution
    xyz = totals[["product_name", "sale_quantity"]].sort_values("sale_quantity", ascending=False)
    qty_total = xyz["sale_quantity"].sum()
    xyz["cum_pct_qty"] = xyz["sale_quantity"].cumsum() / (qty_total if qty_total else 1)
    xyz["XYZ"] = np.where(
        xyz["cum_pct_qty"] <= 0.20,
        "X",
        np.where(xyz["cum_pct_qty"] <= 0.50, "Y", "Z"),
    )

    result = abc.merge(xyz[["product_name", "XYZ"]], on="product_name")
    result = result.merge(
        totals[["product_name", "sale_quantity", "available_quantity"]],
        on="product_name",
        how="left",
    )
    result["Category"] = result["ABC"] + result["XYZ"]

    return result
