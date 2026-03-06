"""
=====================================================================
  SMART INVENTORY OPTIMIZER — PART 1: Data Generation & EDA
  Role   : Senior Supply Chain Data Scientist
  Author : Portfolio Project (BCA + Data Science)
=====================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings, os

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OUTPUT_DIR   = "outputs"
DATASET_PATH = os.path.join(OUTPUT_DIR, "inventory_data.csv")
EDA_PLOT     = os.path.join(OUTPUT_DIR, "eda_dashboard.png")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PRODUCTS = {
    "P001": {"name": "Laptop",        "base_demand": 15, "cost": 850},
    "P002": {"name": "USB Hub",        "base_demand": 60, "cost": 22},
    "P003": {"name": "Monitor",        "base_demand": 12, "cost": 320},
    "P004": {"name": "Keyboard",       "base_demand": 40, "cost": 55},
    "P005": {"name": "Mouse",          "base_demand": 55, "cost": 30},
    "P006": {"name": "Webcam",         "base_demand": 30, "cost": 75},
    "P007": {"name": "Headphones",     "base_demand": 25, "cost": 120},
    "P008": {"name": "Desk Lamp",      "base_demand": 35, "cost": 45},
    "P009": {"name": "Chair Mat",      "base_demand": 20, "cost": 38},
    "P010": {"name": "Cable Organizer","base_demand": 50, "cost": 18},
}

WAREHOUSES      = ["WH-North", "WH-South", "WH-East", "WH-West"]
START_DATE      = "2022-01-01"
END_DATE        = "2026-12-31"   # ~5 years → 2000+ rows easily


# ─────────────────────────────────────────────
# CLASS: DataGenerator
# ─────────────────────────────────────────────
class InventoryDataGenerator:
    """Generates a realistic synthetic retail inventory dataset."""

    def __init__(self, products: dict, warehouses: list,
                 start: str, end: str):
        self.products   = products
        self.warehouses = warehouses
        self.dates      = pd.date_range(start, end, freq="D")

    # ── helpers ──────────────────────────────
    @staticmethod
    def _weekend_multiplier(date) -> float:
        return 1.35 if date.weekday() >= 5 else 1.0

    @staticmethod
    def _seasonal_multiplier(month: int) -> float:
        """Nov–Dec holiday spike, Jan–Feb dip."""
        seasonality = {
            1: 0.80, 2: 0.82, 3: 0.95, 4: 0.98,
            5: 1.00, 6: 1.05, 7: 1.08, 8: 1.10,
            9: 1.05,10: 1.10,11: 1.30,12: 1.50,
        }
        return seasonality.get(month, 1.0)

    @staticmethod
    def _trend_multiplier(date, start_date) -> float:
        """Slight upward YoY growth trend (~8 % per year)."""
        years_elapsed = (date - start_date).days / 365
        return 1 + 0.08 * years_elapsed

    def _lead_time(self) -> int:
        return int(np.random.triangular(left=2, mode=5, right=14))

    def _reorder_point(self, avg_daily: float, lead: int,
                       safety: float) -> float:
        return round(avg_daily * lead + safety, 2)

    # ── main builder ─────────────────────────
    def build(self) -> pd.DataFrame:
        rows = []
        start_ts = self.dates[0]

        for pid, meta in self.products.items():
            base   = meta["base_demand"]
            cost   = meta["cost"]
            wh     = np.random.choice(self.warehouses)

            # rolling stats for ROP
            demand_history = []

            for date in self.dates:
                wknd    = self._weekend_multiplier(date)
                seas    = self._seasonal_multiplier(date.month)
                trend   = self._trend_multiplier(date, start_ts)
                noise   = np.random.normal(1.0, 0.12)

                units_sold = max(0, int(
                    base * wknd * seas * trend * noise
                ))
                demand_history.append(units_sold)

                # safety stock = Z * σ_demand * √lead_time
                if len(demand_history) >= 30:
                    sigma  = np.std(demand_history[-30:])
                    avg_d  = np.mean(demand_history[-30:])
                else:
                    sigma  = base * 0.15
                    avg_d  = base

                lead_time    = self._lead_time()
                safety_stock = round(1.65 * sigma * np.sqrt(lead_time), 2)
                rop          = self._reorder_point(avg_d, lead_time, safety_stock)

                rows.append({
                    "Date"             : date,
                    "Product_ID"       : pid,
                    "Product_Name"     : meta["name"],
                    "Warehouse_Location": wh,
                    "Units_Sold"       : units_sold,
                    "Lead_Time_Days"   : lead_time,
                    "Unit_Cost"        : cost,
                    "Safety_Stock"     : safety_stock,
                    "Reorder_Point"    : rop,
                    "Avg_Daily_Demand" : round(avg_d, 2),
                    "Demand_Std"       : round(sigma, 2),
                })

        df = pd.DataFrame(rows)
        df["Date"] = pd.to_datetime(df["Date"])
        df.sort_values(["Product_ID", "Date"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df


# ─────────────────────────────────────────────
# CLASS: EOQ & Safety Stock Calculator
# ─────────────────────────────────────────────
class InventoryOptimizer:
    """
    Calculates key supply-chain KPIs per product.
    EOQ  = √( 2·D·S / H )
    ROP  = d̄·L + Z·σ·√L
    """

    HOLDING_COST_RATE = 0.25   # 25 % of unit cost per year
    ORDERING_COST     = 50.0   # fixed cost per order placed
    SERVICE_LEVEL_Z   = 1.65   # 95 % service level

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def _eoq(self, annual_demand: float, unit_cost: float) -> float:
        H = self.HOLDING_COST_RATE * unit_cost
        if H <= 0 or annual_demand <= 0:
            return 0
        return round(np.sqrt((2 * annual_demand * self.ORDERING_COST) / H), 2)

    def compute_kpis(self) -> pd.DataFrame:
        results = []
        for pid, grp in self.df.groupby("Product_ID"):
            annual_demand = grp["Units_Sold"].sum() / (
                (grp["Date"].max() - grp["Date"].min()).days / 365
            )
            avg_lead   = grp["Lead_Time_Days"].mean()
            sigma_d    = grp["Units_Sold"].std()
            avg_daily  = grp["Units_Sold"].mean()
            unit_cost  = grp["Unit_Cost"].iloc[0]
            name       = grp["Product_Name"].iloc[0]

            safety     = round(self.SERVICE_LEVEL_Z * sigma_d * np.sqrt(avg_lead), 2)
            rop        = round(avg_daily * avg_lead + safety, 2)
            eoq        = self._eoq(annual_demand, unit_cost)
            annual_h   = round(eoq / 2 * self.HOLDING_COST_RATE * unit_cost, 2)
            annual_o   = round((annual_demand / eoq) * self.ORDERING_COST
                               if eoq > 0 else 0, 2)
            total_cost = round(annual_h + annual_o, 2)

            results.append({
                "Product_ID"        : pid,
                "Product_Name"      : name,
                "Annual_Demand"     : round(annual_demand, 0),
                "Avg_Daily_Demand"  : round(avg_daily, 2),
                "Avg_Lead_Time"     : round(avg_lead, 1),
                "Demand_Std"        : round(sigma_d, 2),
                "Safety_Stock"      : safety,
                "Reorder_Point_ROP" : rop,
                "EOQ_Units"         : eoq,
                "Annual_Holding_$"  : annual_h,
                "Annual_Ordering_$" : annual_o,
                "Total_Inv_Cost_$"  : total_cost,
                "Unit_Cost"         : unit_cost,
            })
        return pd.DataFrame(results)


# ─────────────────────────────────────────────
# CLASS: EDA Visualiser
# ─────────────────────────────────────────────
class EDAVisualiser:
    """Produces a publication-quality EDA dashboard figure."""

    PALETTE = "husl"

    def __init__(self, df: pd.DataFrame, kpis: pd.DataFrame):
        self.df   = df
        self.kpis = kpis

    def plot(self, save_path: str):
        fig = plt.figure(figsize=(22, 16), facecolor="#0f1117")
        fig.suptitle(
            "🏪  Smart Inventory Optimizer — EDA Dashboard",
            fontsize=22, fontweight="bold", color="white", y=0.98
        )

        gs  = gridspec.GridSpec(3, 3, figure=fig,
                                hspace=0.45, wspace=0.35)
        ax1 = fig.add_subplot(gs[0, :2])   # daily sales trend
        ax2 = fig.add_subplot(gs[0, 2])    # warehouse dist
        ax3 = fig.add_subplot(gs[1, 0])    # EOQ bar
        ax4 = fig.add_subplot(gs[1, 1])    # safety stock
        ax5 = fig.add_subplot(gs[1, 2])    # ROP bar
        ax6 = fig.add_subplot(gs[2, :])    # monthly heatmap

        dark_bg  = "#1e2130"
        for ax in [ax1,ax2,ax3,ax4,ax5,ax6]:
            ax.set_facecolor(dark_bg)
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")
            ax.yaxis.label.set_color("white")
            ax.xaxis.label.set_color("white")
            ax.title.set_color("white")

        # 1 — Daily sales trend (top-2 products)
        top2 = (self.df.groupby("Product_ID")["Units_Sold"]
                .sum().nlargest(2).index.tolist())
        colors = ["#00d4ff", "#ff6b6b"]
        for pid, col in zip(top2, colors):
            sub = (self.df[self.df["Product_ID"] == pid]
                   .set_index("Date")["Units_Sold"]
                   .resample("W").sum())
            name = PRODUCTS[pid]["name"]
            ax1.plot(sub.index, sub.values, label=name,
                     color=col, linewidth=1.6, alpha=0.9)
        ax1.set_title("Weekly Units Sold — Top 2 Products")
        ax1.legend(facecolor="#1e2130", labelcolor="white",
                   fontsize=9)
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Units Sold (weekly)")

        # 2 — Warehouse distribution pie
        wh_dist = self.df.groupby("Warehouse_Location")["Units_Sold"].sum()
        wedge_colors = ["#00d4ff","#ff6b6b","#ffd166","#06d6a0"]
        wedges, texts, autotexts = ax2.pie(
            wh_dist.values, labels=wh_dist.index,
            autopct="%1.1f%%", colors=wedge_colors,
            textprops={"color": "white", "fontsize": 9},
            wedgeprops={"edgecolor": "#0f1117", "linewidth": 1.5}
        )
        for at in autotexts:
            at.set_color("white")
        ax2.set_title("Sales by Warehouse")

        # 3 — EOQ
        kdf = self.kpis.sort_values("EOQ_Units", ascending=True)
        bars = ax3.barh(kdf["Product_Name"], kdf["EOQ_Units"],
                        color="#00d4ff", edgecolor="#0f1117")
        ax3.set_title("EOQ per Product (units)")
        ax3.set_xlabel("EOQ (units)")
        for bar, val in zip(bars, kdf["EOQ_Units"]):
            ax3.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                     f"{int(val)}", va="center", color="white", fontsize=8)

        # 4 — Safety Stock
        kdf2 = self.kpis.sort_values("Safety_Stock", ascending=True)
        bars2 = ax4.barh(kdf2["Product_Name"], kdf2["Safety_Stock"],
                         color="#ffd166", edgecolor="#0f1117")
        ax4.set_title("Safety Stock (units)")
        ax4.set_xlabel("Safety Stock")
        for bar, val in zip(bars2, kdf2["Safety_Stock"]):
            ax4.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                     f"{val:.0f}", va="center", color="white", fontsize=8)

        # 5 — ROP
        kdf3 = self.kpis.sort_values("Reorder_Point_ROP", ascending=True)
        bars3 = ax5.barh(kdf3["Product_Name"], kdf3["Reorder_Point_ROP"],
                         color="#ff6b6b", edgecolor="#0f1117")
        ax5.set_title("Reorder Point — ROP (units)")
        ax5.set_xlabel("ROP (units)")
        for bar, val in zip(bars3, kdf3["Reorder_Point_ROP"]):
            ax5.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                     f"{val:.0f}", va="center", color="white", fontsize=8)

        # 6 — Monthly demand heatmap
        heat = (self.df.groupby(
            [self.df["Date"].dt.year.rename("Year"),
             self.df["Date"].dt.month.rename("Month")])["Units_Sold"]
            .sum().unstack("Month"))
        heat.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                         "Jul","Aug","Sep","Oct","Nov","Dec"]
        sns.heatmap(heat, ax=ax6, cmap="YlOrRd",
                    linewidths=0.4, linecolor="#0f1117",
                    annot=True, fmt=".0f",
                    annot_kws={"size": 8, "color": "black"},
                    cbar_kws={"shrink": 0.5})
        ax6.set_title("Monthly Total Units Sold — Seasonality Heatmap")
        ax6.set_ylabel("Year")

        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        print(f"  ✅  EDA dashboard saved → {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run_part1():
    print("\n" + "="*60)
    print("  PART 1 — Data Generation & EDA")
    print("="*60)

    # 1. Generate dataset
    print("\n[1/4] Generating synthetic inventory dataset …")
    gen = InventoryDataGenerator(PRODUCTS, WAREHOUSES, START_DATE, END_DATE)
    df  = gen.build()
    df.to_csv(DATASET_PATH, index=False)
    print(f"  ✅  Dataset saved → {DATASET_PATH}")
    print(f"  📊  Rows: {len(df):,}  |  Columns: {df.shape[1]}")
    print(f"  📅  Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")

    # 2. Missing-data guard
    print("\n[2/4] Validating data quality …")
    missing = df.isnull().sum()
    if missing.any():
        print(f"  ⚠️  Missing values found:\n{missing[missing>0]}")
        df.fillna(df.median(numeric_only=True), inplace=True)
    else:
        print("  ✅  No missing values detected.")

    # 3. KPI computation
    print("\n[3/4] Computing inventory KPIs (EOQ / Safety Stock / ROP) …")
    opt  = InventoryOptimizer(df)
    kpis = opt.compute_kpis()
    kpi_path = os.path.join(OUTPUT_DIR, "inventory_kpis.csv")
    kpis.to_csv(kpi_path, index=False)
    print(f"  ✅  KPIs saved → {kpi_path}")
    print("\n  ── KPI Summary ──")
    print(kpis[["Product_Name","EOQ_Units","Safety_Stock",
                "Reorder_Point_ROP","Total_Inv_Cost_$"]]
          .to_string(index=False))

    # 4. EDA visualisation
    print("\n[4/4] Generating EDA dashboard …")
    viz = EDAVisualiser(df, kpis)
    viz.plot(EDA_PLOT)

    print("\n✅  Part 1 complete.\n")
    return df, kpis


if __name__ == "__main__":
    df, kpis = run_part1()
