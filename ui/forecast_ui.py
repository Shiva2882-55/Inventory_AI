import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _show_scrollable_table(df: pd.DataFrame, hide_index: bool = False, max_rows: int = 10) -> None:
    visible_rows = min(max_rows, len(df))
    table_height = 38 + (visible_rows * 35)
    st.dataframe(df, use_container_width=True, hide_index=hide_index, height=table_height)


def display_forecast_insights(
    comparison: pd.DataFrame,
    rmse: float,
    mae: float,
    bias: float,
    best_model_text: str,
    product: str | None,
) -> None:
    actual = comparison["Actual"].astype(float)
    pred = comparison["Predicted"].astype(float)
    error = comparison["Error"].astype(float)

    mean_actual = float(actual.mean()) if len(actual) else 0.0
    cv_actual = float(actual.std() / mean_actual) if mean_actual > 0 else 0.0
    mape = float((error.abs() / actual.replace(0, np.nan)).dropna().mean() * 100) if len(actual) else 0.0
    over_rate = float((error > 0).mean() * 100) if len(error) else 0.0
    under_rate = float((error < 0).mean() * 100) if len(error) else 0.0
    within_1 = float((error.abs() <= 1).mean() * 100) if len(error) else 0.0
    within_2 = float((error.abs() <= 2).mean() * 100) if len(error) else 0.0
    actual_range = float(actual.max() - actual.min()) if len(actual) else 0.0
    signal_ratio = float(rmse / mean_actual) if mean_actual > 0 else 0.0
    trend_match = float(
        (
            np.sign(actual.diff().fillna(0))
            == np.sign(pred.diff().fillna(0))
        ).mean()
        * 100
    ) if len(actual) > 1 else 0.0

    insights = [
        f"Selected product `{product}` is currently best modeled by `{best_model_text}`, indicating this model is the most stable fit for its demand pattern.",
        f"Average absolute error is `{mae:,.2f}` units, which is about `{(mae / mean_actual * 100) if mean_actual else 0:,.1f}%` of average demand.",
        f"RMSE is `{rmse:,.2f}` and captures occasional misses; signal-to-noise ratio (`RMSE/mean`) is `{signal_ratio:,.2f}`.",
        f"Bias is `{bias:,.2f}` units, suggesting a {'small over-forecast tendency' if bias > 0 else ('small under-forecast tendency' if bias < 0 else 'neutral forecast center')}.",
        f"Error direction split is `{over_rate:,.1f}%` over-forecast vs `{under_rate:,.1f}%` under-forecast, useful for setting reorder conservatism.",
        f"`{within_1:,.1f}%` of forecast points are within +/-1 unit and `{within_2:,.1f}%` are within +/-2 units.",
        f"Demand volatility in the test horizon is `{cv_actual:,.2f}` CV; this indicates {'high' if cv_actual > 0.8 else ('moderate' if cv_actual > 0.4 else 'low')} short-term uncertainty.",
        f"Approximate relative error (MAPE) is `{mape:,.1f}%`, which helps benchmark forecast quality across products with different scales.",
        f"Directional movement match is `{trend_match:,.1f}%`, showing how often predicted up/down movement aligns with actual shifts.",
        f"Observed demand range is `{actual_range:,.0f}` units in the horizon; this spread should guide buffer band sizing and service-level choices.",
    ]

    st.markdown("### Overall Insights")
    for item in insights:
        st.markdown(f"- {item}")


def display_forecast(
    test,
    prediction,
    model_table,
    best_model,
    product=None,
    future_dates=None,
    future_prediction=None,
):
    with st.expander("What This Means (Simple Notes)"):
        st.markdown(
            """
            - Each row is one forecasting method (ARIMA, Random Forest, Prophet, ensembles, etc.).
            - `Best Model` is the model with the lowest RMSE for this product.
            - `RMSE`: average size of error (lower is better).
            - `MAE`: average absolute error in units (lower is better).
            - `Forecast Bias`: positive means over-forecasting, negative means under-forecasting.
            """
        )

    best_model_text = best_model or "-"
    rmse_text = "-"
    mae_text = "-"
    if model_table is not None and not model_table.empty and "Model" in model_table.columns:
        metric_row = model_table[model_table["Model"] == best_model].copy()
        if metric_row.empty:
            metric_row = model_table.sort_values("RMSE", ascending=True).head(1).copy()
            if not metric_row.empty:
                best_model_text = str(metric_row.iloc[0]["Model"])
        if not metric_row.empty:
            if "RMSE" in metric_row.columns:
                rmse_text = f"{float(metric_row.iloc[0]['RMSE']):,.2f}"
            if "MAE" in metric_row.columns:
                mae_text = f"{float(metric_row.iloc[0]['MAE']):,.2f}"

    k1, k2, k3 = st.columns(3)
    k1.metric("Selected Product", product if product else "All Products")
    k2.metric("Best Model", best_model_text)
    k3.metric("Why Best", f"Lowest RMSE ({rmse_text})")
    st.caption(
        f"How it helps: improves forecast confidence for stock planning, with MAE {mae_text} units."
    )

    comparison = pd.DataFrame(
        {"Actual": test["sale_quantity"], "Predicted": prediction},
        index=test.index,
    )
    comparison["Error"] = comparison["Predicted"] - comparison["Actual"]
    if len(comparison) > 0:
        test_start = pd.to_datetime(comparison.index.min(), errors="coerce")
        test_end = pd.to_datetime(comparison.index.max(), errors="coerce")
        if pd.notna(test_start) and pd.notna(test_end):
            st.caption(
                f"Validation uses actual data comparison from {test_start.strftime('%d-%m-%Y')} to {test_end.strftime('%d-%m-%Y')}."
            )

    rmse = mean_squared_error(comparison["Actual"], comparison["Predicted"]) ** 0.5
    mae = mean_absolute_error(comparison["Actual"], comparison["Predicted"])
    bias = comparison["Error"].mean()

    m1, m2, m3 = st.columns(3)
    m1.metric("RMSE", f"{rmse:,.2f}")
    m2.metric("MAE", f"{mae:,.2f}")
    m3.metric("Forecast Bias", f"{bias:,.2f}")

    st.subheader("Model Ranking")
    st.caption(
        "Key insight: compares forecasting approaches to pick the most reliable model, reducing planning risk."
    )
    model_table = model_table.copy()
    model_table.index = range(1, len(model_table) + 1)
    _show_scrollable_table(model_table)
    st.success(f"Best Model: {best_model}")

    if len(comparison) > 0:
        latest_actual_date = pd.to_datetime(comparison.index.max(), errors="coerce")
        if pd.notna(latest_actual_date):
            latest_period = pd.Period(latest_actual_date, freq="M")
            latest_actual_cmp = comparison[
                pd.to_datetime(comparison.index, errors="coerce").to_period("M") == latest_period
            ].copy()
            if not latest_actual_cmp.empty:
                st.subheader(
                    f"Latest Actual Comparison ({latest_actual_date.strftime('%m-%Y')})"
                )
                latest_actual_display = pd.DataFrame(
                    {
                        "Date": pd.to_datetime(
                            latest_actual_cmp.index, errors="coerce"
                        ).strftime("%d-%m-%Y"),
                        "Actual": np.rint(latest_actual_cmp["Actual"]).astype(int),
                        "Predicted": np.round(latest_actual_cmp["Predicted"], 2),
                        "Error": np.round(latest_actual_cmp["Error"], 2),
                    }
                )
                _show_scrollable_table(latest_actual_display, hide_index=True)

    fig, ax = plt.subplots(figsize=(11, 4))
    if future_dates is not None and future_prediction is not None and len(future_dates) > 0:
        fd = pd.to_datetime(future_dates, errors="coerce")
        fp = np.asarray(future_prediction, dtype=float)
        if len(fp) != len(fd):
            fp = np.resize(fp if len(fp) else np.array([0.0]), len(fd))
        ax.plot(comparison.index, comparison["Actual"], label="Actual (Recent)", color="#006D77", linewidth=2.2)
        ax.plot(fd, fp, label="Predicted (Future)", color="#EE9B00", linewidth=2.0)
    else:
        ax.plot(
            comparison.index,
            comparison["Actual"],
            label="Actual",
            color="#006D77",
            linewidth=2.2,
        )
        ax.plot(
            comparison.index,
            comparison["Predicted"],
            label="Predicted",
            color="#EE9B00",
            linewidth=2.0,
        )
        ax.fill_between(
            comparison.index,
            comparison["Actual"],
            comparison["Predicted"],
            color="#EE9B00",
            alpha=0.12,
        )
    ax.set_title("Actual vs Predicted Sales")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m-%Y"))
    fig.autofmt_xdate()
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    return {
        "comparison": comparison,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "best_model_text": best_model_text,
        "product": product,
    }
