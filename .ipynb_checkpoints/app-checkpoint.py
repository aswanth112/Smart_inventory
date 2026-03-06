"""
=====================================================================
  SMART INVENTORY OPTIMIZER — PART 3: Streamlit Dashboard
  Run   : streamlit run app.py
  Author: Portfolio Project (BCA + Data Science)
=====================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib, os, warnings
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title  = "Smart Inventory Optimizer",
    page_icon   = "🏪",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
OUTPUT_DIR    = "outputs"
DATASET_PATH  = os.path.join(OUTPUT_DIR, "inventory_data.csv")
KPI_PATH      = os.path.join(OUTPUT_DIR, "inventory_kpis.csv")
FORECAST_PATH = os.path.join(OUTPUT_DIR, "forecast_7day.csv")
MODEL_DIR     = os.path.join(OUTPUT_DIR, "models")

HOLDING_COST_RATE = 0.25
ORDERING_COST     = 50.0

# ─────────────────────────────────────────────
# DARK THEME CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  /* Main background */
  .stApp { background-color: #0f1117; color: #ffffff; }
  section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, #1a1f36 0%, #0f1117 100%);
  }
  /* Metric cards */
  div[data-testid="metric-container"] {
      background-color: #1e2130;
      border: 1px solid #2d3250;
      border-radius: 10px;
      padding: 12px 16px;
  }
  div[data-testid="metric-container"] label {
      color: #8892b0 !important;
  }
  /* Alert box */
  .alert-critical {
      background: linear-gradient(90deg,#ff4757,#ff6b81);
      border-radius: 8px; padding: 10px 16px;
      color: white; font-weight: bold; margin: 4px 0;
  }
  .alert-warning {
      background: linear-gradient(90deg,#ffa502,#ff7f50);
      border-radius: 8px; padding: 10px 16px;
      color: white; font-weight: bold; margin: 4px 0;
  }
  .alert-ok {
      background: linear-gradient(90deg,#2ed573,#1e90ff);
      border-radius: 8px; padding: 10px 16px;
      color: white; font-weight: bold; margin: 4px 0;
  }
  /* Section header */
  .section-header {
      font-size: 1.3rem; font-weight: 700;
      color: #00d4ff; margin-top: 1.5rem;
      border-left: 4px solid #00d4ff;
      padding-left: 10px;
  }
  /* Optimizer card */
  .optimizer-card {
      background: #1e2130;
      border: 1px solid #00d4ff;
      border-radius: 12px; padding: 20px;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADERS (cached for performance)
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    """Load and validate all data files with error handling."""
    errors = []

    try:
        df = pd.read_csv(DATASET_PATH, parse_dates=["Date"])
    except FileNotFoundError:
        st.error(f"❌ Dataset not found: {DATASET_PATH}  "
                 f"— Run **Part 1** first.")
        st.stop()

    try:
        kpis = pd.read_csv(KPI_PATH)
    except FileNotFoundError:
        kpis = None
        errors.append("KPI file missing — run Part 1.")

    try:
        fc7 = pd.read_csv(FORECAST_PATH, parse_dates=["Forecast_Date"])
    except FileNotFoundError:
        fc7 = None
        errors.append("Forecast file missing — run Part 2.")

    if errors:
        for e in errors:
            st.warning(f"⚠️ {e}")

    return df, kpis, fc7


@st.cache_resource(show_spinner=False)
def load_models():
    xgb_path = os.path.join(MODEL_DIR, "xgb_model.pkl")
    rf_path  = os.path.join(MODEL_DIR, "rf_model.pkl")
    if os.path.exists(xgb_path) and os.path.exists(rf_path):
        return joblib.load(xgb_path), joblib.load(rf_path)
    return None, None


# ─────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────
def compute_stock_level(df: pd.DataFrame,
                        product_id: str) -> pd.DataFrame:
    """Simulate a rolling stock level from sales."""
    sub = (df[df["Product_ID"] == product_id]
           .sort_values("Date")
           .copy())
    initial_stock = int(sub["Units_Sold"].mean() * 30)
    stock = [initial_stock]
    for i in range(1, len(sub)):
        new_level = max(0, stock[-1] - sub["Units_Sold"].iloc[i])
        # simulate restocking when near ROP
        rop = sub["Reorder_Point"].iloc[i]
        if new_level < rop * 1.1:
            eoq = compute_eoq(sub["Avg_Daily_Demand"].iloc[i],
                              sub["Unit_Cost"].iloc[i])
            new_level += eoq
        stock.append(new_level)
    sub["Stock_Level"] = stock
    return sub


def compute_eoq(annual_demand: float, unit_cost: float) -> float:
    H = HOLDING_COST_RATE * unit_cost * 365
    if H <= 0 or annual_demand <= 0:
        return 0
    daily_to_annual = annual_demand * 365
    return max(1, round(np.sqrt(
        (2 * daily_to_annual * ORDERING_COST) / H
    ), 0))


def stockout_risk(stock_level: float, rop: float,
                  safety_stock: float) -> str:
    ratio = stock_level / max(rop, 1)
    if stock_level <= safety_stock:
        return "🔴 CRITICAL"
    elif ratio < 1.2:
        return "🟡 WARNING"
    else:
        return "🟢 SAFE"


# ─────────────────────────────────────────────
# CHART BUILDERS
# ─────────────────────────────────────────────
def build_stock_chart(sub_df: pd.DataFrame,
                      product_name: str) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=["Stock Level vs Reorder Point",
                        "Daily Units Sold"],
        vertical_spacing=0.08
    )
    # stock level
    fig.add_trace(go.Scatter(
        x=sub_df["Date"], y=sub_df["Stock_Level"],
        name="Stock Level",
        line=dict(color="#00d4ff", width=2),
        fill="tozeroy", fillcolor="rgba(0,212,255,0.08)"
    ), row=1, col=1)
    # ROP line
    fig.add_trace(go.Scatter(
        x=sub_df["Date"], y=sub_df["Reorder_Point"],
        name="Reorder Point (ROP)",
        line=dict(color="#ff6b6b", width=2, dash="dash")
    ), row=1, col=1)
    # safety stock
    fig.add_trace(go.Scatter(
        x=sub_df["Date"], y=sub_df["Safety_Stock"],
        name="Safety Stock",
        line=dict(color="#ffd166", width=1.5, dash="dot")
    ), row=1, col=1)
    # units sold
    fig.add_trace(go.Bar(
        x=sub_df["Date"], y=sub_df["Units_Sold"],
        name="Units Sold",
        marker_color="#06d6a0", opacity=0.7
    ), row=2, col=1)

    fig.update_layout(
        title=dict(text=f"📦 {product_name} — Inventory Overview",
                   font=dict(color="white", size=16)),
        paper_bgcolor="#0f1117", plot_bgcolor="#1e2130",
        font=dict(color="white"),
        legend=dict(bgcolor="#1e2130", bordercolor="#444"),
        height=500, margin=dict(l=20, r=20, t=60, b=20)
    )
    fig.update_xaxes(gridcolor="#2d3250", zeroline=False)
    fig.update_yaxes(gridcolor="#2d3250", zeroline=False)
    return fig


def build_forecast_chart(fc_df: pd.DataFrame,
                         product_id: str,
                         product_name: str) -> go.Figure:
    sub = fc_df[fc_df["Product_ID"] == product_id].copy()
    if sub.empty:
        return go.Figure()

    colors = ["#ff6b6b" if w else "#00d4ff"
              for w in sub["Is_Weekend"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=sub["Forecast_Date"].astype(str),
        y=sub["Predicted_Units"],
        marker_color=colors,
        text=[f"{v:.0f}" for v in sub["Predicted_Units"]],
        textposition="outside",
        name="Predicted Demand"
    ))
    fig.add_hline(
        y=sub["Predicted_Units"].mean(),
        line_dash="dash", line_color="#ffd166",
        annotation_text="Avg Forecast",
        annotation_font_color="white"
    )
    fig.update_layout(
        title=dict(text=f"🔮 {product_name} — 7-Day Demand Forecast "
                        f"<span style='color:#ff6b6b'>■</span> Weekend  "
                        f"<span style='color:#00d4ff'>■</span> Weekday",
                   font=dict(color="white", size=14)),
        paper_bgcolor="#0f1117", plot_bgcolor="#1e2130",
        font=dict(color="white"), height=320,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    fig.update_xaxes(gridcolor="#2d3250")
    fig.update_yaxes(gridcolor="#2d3250", title="Predicted Units")
    return fig


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
def render_sidebar(df, kpis):
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/inventory.png",
                 width=64)
        st.title("🏪 Smart Inventory\nOptimizer")
        st.markdown("---")

        # Product selector
        products = df["Product_ID"].unique().tolist()
        product_labels = {
            pid: f"{pid} — {df[df['Product_ID']==pid]['Product_Name'].iloc[0]}"
            for pid in products
        }
        selected_id = st.selectbox(
            "📦 Select Product",
            options=products,
            format_func=lambda x: product_labels[x]
        )

        # Date range
        st.markdown("### 📅 Date Range")
        min_d = df["Date"].min().date()
        max_d = df["Date"].max().date()
        start_d = st.date_input("From", value=max_d - timedelta(days=180),
                                 min_value=min_d, max_value=max_d)
        end_d   = st.date_input("To",   value=max_d,
                                 min_value=min_d, max_value=max_d)

        # KPI snapshot
        if kpis is not None:
            row = kpis[kpis["Product_ID"] == selected_id]
            if not row.empty:
                r = row.iloc[0]
                st.markdown("---")
                st.markdown("### 📊 KPI Snapshot")
                st.metric("EOQ (units)",    f"{int(r['EOQ_Units']):,}")
                st.metric("Safety Stock",   f"{int(r['Safety_Stock']):,}")
                st.metric("Reorder Point",  f"{int(r['Reorder_Point_ROP']):,}")
                st.metric("Total Inv. Cost",f"${r['Total_Inv_Cost_$']:,.0f}/yr")

        st.markdown("---")
        st.caption("Built with ❤️ | BCA Portfolio Project")

    return selected_id, start_d, end_d


# ─────────────────────────────────────────────
# MAIN DASHBOARD
# ─────────────────────────────────────────────
def render_main(df, kpis, fc7, selected_id, start_d, end_d):

    product_name = df[df["Product_ID"]==selected_id]["Product_Name"].iloc[0]
    st.title(f"🏪 Smart Inventory Optimizer")
    st.caption(f"Analysing: **{selected_id} — {product_name}**  |  "
               f"{start_d} → {end_d}")

    # ── Top KPI row ───────────────────────────
    if kpis is not None:
        row = kpis[kpis["Product_ID"]==selected_id].iloc[0]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("📦 EOQ",         f"{int(row['EOQ_Units']):,} units")
        c2.metric("🛡️ Safety Stock", f"{int(row['Safety_Stock']):,} units")
        c3.metric("🔁 ROP",         f"{int(row['Reorder_Point_ROP']):,} units")
        c4.metric("💰 Unit Cost",   f"${row['Unit_Cost']:.0f}")
        c5.metric("📈 Avg Demand",  f"{row['Avg_Daily_Demand']:.1f}/day")

    # ── Stock Level Chart ─────────────────────
    st.markdown('<p class="section-header">📈 Stock Level vs. Reorder Point</p>',
                unsafe_allow_html=True)
    sub_full = compute_stock_level(df, selected_id)
    sub      = sub_full[
        (sub_full["Date"].dt.date >= start_d) &
        (sub_full["Date"].dt.date <= end_d)
    ]
    if sub.empty:
        st.warning("No data for selected date range.")
    else:
        st.plotly_chart(build_stock_chart(sub, product_name),
                        use_container_width=True)

    # ── Risk Alert Table ──────────────────────
    st.markdown('<p class="section-header">🚨 Stock-Out Risk Alert</p>',
                unsafe_allow_html=True)

    if kpis is not None:
        risk_rows = []
        for _, krow in kpis.iterrows():
            pid  = krow["Product_ID"]
            sl   = compute_stock_level(df, pid)["Stock_Level"].iloc[-1]
            rop  = krow["Reorder_Point_ROP"]
            ss   = krow["Safety_Stock"]
            risk = stockout_risk(sl, rop, ss)
            days_cover = round(sl / max(krow["Avg_Daily_Demand"], 1), 1)
            risk_rows.append({
                "Product"         : f"{pid} — {krow['Product_Name']}",
                "Current Stock"   : int(sl),
                "Reorder Point"   : int(rop),
                "Safety Stock"    : int(ss),
                "Days of Cover"   : days_cover,
                "Status"          : risk,
            })
        rdf = pd.DataFrame(risk_rows).sort_values("Days of Cover")

        for _, rrow in rdf.iterrows():
            s = rrow["Status"]
            css = ("alert-critical" if "CRITICAL" in s
                   else "alert-warning" if "WARNING" in s
                   else "alert-ok")
            st.markdown(
                f'<div class="{css}">'
                f'{s}  &nbsp;|&nbsp; <b>{rrow["Product"]}</b>'
                f'&nbsp; — Stock: <b>{rrow["Current Stock"]:,}</b>'
                f'&nbsp;|&nbsp; ROP: <b>{rrow["Reorder Point"]:,}</b>'
                f'&nbsp;|&nbsp; Cover: <b>{rrow["Days of Cover"]} days</b>'
                f'</div>',
                unsafe_allow_html=True
            )

    # ── 7-Day Forecast ────────────────────────
    st.markdown('<p class="section-header">🔮 7-Day Demand Forecast</p>',
                unsafe_allow_html=True)
    if fc7 is not None:
        st.plotly_chart(
            build_forecast_chart(fc7, selected_id, product_name),
            use_container_width=True
        )
        # Forecast table
        fc_sub = (fc7[fc7["Product_ID"]==selected_id]
                  [["Forecast_Date","Predicted_Units","Is_Weekend",
                    "Is_Holiday_Season"]]
                  .copy())
        fc_sub["Day Type"] = fc_sub["Is_Weekend"].map(
            {True: "🏖️ Weekend", False: "💼 Weekday"})
        fc_sub.drop(columns=["Is_Weekend","Is_Holiday_Season"],
                    inplace=True)
        fc_sub.columns = ["Date","Predicted Units","Day Type"]
        st.dataframe(fc_sub.reset_index(drop=True),
                     use_container_width=True)
    else:
        st.info("Run Part 2 to generate the 7-day forecast.")

    # ── Optimizer Section ─────────────────────
    st.markdown('<p class="section-header">⚙️ Purchase Optimizer</p>',
                unsafe_allow_html=True)

    if kpis is not None:
        krow    = kpis[kpis["Product_ID"]==selected_id].iloc[0]
        sl_now  = compute_stock_level(df, selected_id)["Stock_Level"].iloc[-1]
        rop     = krow["Reorder_Point_ROP"]
        eoq     = krow["EOQ_Units"]
        ss      = krow["Safety_Stock"]
        uc      = krow["Unit_Cost"]
        avg_d   = krow["Avg_Daily_Demand"]

        # Demand over next 7 days
        if fc7 is not None:
            demand_7 = (fc7[fc7["Product_ID"]==selected_id]
                        ["Predicted_Units"].sum())
        else:
            demand_7 = avg_d * 7

        shortfall    = max(0, demand_7 + ss - sl_now)
        units_to_buy = max(int(np.ceil(shortfall / max(eoq, 1)) * eoq), 0)
        order_cost   = units_to_buy * uc
        holding_ann  = eoq / 2 * HOLDING_COST_RATE * uc
        orders_yr    = (avg_d * 365) / max(eoq, 1)
        ordering_ann = orders_yr * ORDERING_COST
        total_ann    = holding_ann + ordering_ann

        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            st.markdown('<div class="optimizer-card">', unsafe_allow_html=True)
            st.markdown(f"### 📦 Order Recommendation")
            if units_to_buy > 0:
                st.error(
                    f"⚠️ **Order {units_to_buy:,} units** of "
                    f"**{product_name}** immediately to avoid stock-out."
                )
            else:
                st.success(
                    f"✅ Stock is sufficient. **No immediate order needed.**"
                )

            st.markdown(f"""
| Parameter | Value |
|-----------|-------|
| Current Stock Level | **{int(sl_now):,} units** |
| Forecast Demand (7-day) | **{demand_7:.0f} units** |
| Shortfall to Cover | **{shortfall:.0f} units** |
| Economic Order Qty (EOQ) | **{int(eoq):,} units** |
| **Units to Buy** | **{units_to_buy:,} units** |
| **Order Cost** | **${order_cost:,.2f}** |
""")
            st.markdown('</div>', unsafe_allow_html=True)

        with col_b:
            st.markdown('<div class="optimizer-card">', unsafe_allow_html=True)
            st.markdown("### 💡 Annual Cost Breakdown")
            fig_cost = go.Figure(go.Pie(
                labels=["Holding Cost", "Ordering Cost"],
                values=[round(holding_ann, 2), round(ordering_ann, 2)],
                marker_colors=["#00d4ff", "#ff6b6b"],
                hole=0.55,
            ))
            fig_cost.update_layout(
                paper_bgcolor="#1e2130",
                font=dict(color="white"),
                height=230,
                margin=dict(l=10, r=10, t=10, b=10),
                showlegend=True,
                legend=dict(bgcolor="#1e2130",
                            bordercolor="#444",
                            font=dict(color="white"))
            )
            fig_cost.add_annotation(
                text=f"${total_ann:,.0f}<br>/yr",
                x=0.5, y=0.5, font_size=14,
                font_color="white", showarrow=False
            )
            st.plotly_chart(fig_cost, use_container_width=True)
            st.caption(f"Optimal reorder point: **{int(rop):,} units**  "
                       f"| Safety stock: **{int(ss):,} units**")
            st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
def main():
    df, kpis, fc7 = load_data()
    xgb_model, rf_model = load_models()

    selected_id, start_d, end_d = render_sidebar(df, kpis)
    render_main(df, kpis, fc7, selected_id, start_d, end_d)


if __name__ == "__main__":
    main()
