"""
=====================================================================
  SMART INVENTORY OPTIMIZER — PART 2: ML Demand Forecasting
  Model  : XGBoost + Random Forest (ensemble)
  Author : Portfolio Project (BCA + Data Science)
=====================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import GradientBoostingRegressor
import joblib, os, warnings

warnings.filterwarnings("ignore")
np.random.seed(42)

OUTPUT_DIR   = "outputs"
DATASET_PATH = os.path.join(OUTPUT_DIR, "inventory_data.csv")
MODEL_DIR    = os.path.join(OUTPUT_DIR, "models")
FORECAST_PATH= os.path.join(OUTPUT_DIR, "forecast_7day.csv")
ML_PLOT      = os.path.join(OUTPUT_DIR, "ml_forecast_dashboard.png")
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# CLASS: Feature Engineer
# ─────────────────────────────────────────────
class FeatureEngineer:
    """
    Transforms raw inventory rows into ML-ready features,
    explicitly capturing seasonality (weekend / holiday effects).
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.le = LabelEncoder()

    def build_features(self) -> pd.DataFrame:
        df = self.df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df.sort_values(["Product_ID", "Date"], inplace=True)

        # ── Calendar features ────────────────
        df["DayOfWeek"]    = df["Date"].dt.dayofweek
        df["Month"]        = df["Date"].dt.month
        df["Quarter"]      = df["Date"].dt.quarter
        df["WeekOfYear"]   = df["Date"].dt.isocalendar().week.astype(int)
        df["DayOfYear"]    = df["Date"].dt.dayofyear
        df["Year"]         = df["Date"].dt.year
        df["Is_Weekend"]   = (df["DayOfWeek"] >= 5).astype(int)  # ← key feature
        df["Is_MonthEnd"]  = df["Date"].dt.is_month_end.astype(int)
        df["Is_MonthStart"]= df["Date"].dt.is_month_start.astype(int)

        # ── Holiday season flag (Nov–Dec) ─────
        df["Is_Holiday_Season"] = df["Month"].isin([11, 12]).astype(int)

        # ── Cyclical encoding (sin/cos) ───────
        df["Month_sin"]  = np.sin(2 * np.pi * df["Month"]     / 12)
        df["Month_cos"]  = np.cos(2 * np.pi * df["Month"]     / 12)
        df["DOW_sin"]    = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
        df["DOW_cos"]    = np.cos(2 * np.pi * df["DayOfWeek"] / 7)

        # ── Lag features (per product) ────────
        for pid, grp in df.groupby("Product_ID"):
            idx = grp.index
            for lag in [1, 3, 7, 14, 21]:
                df.loc[idx, f"lag_{lag}"] = grp["Units_Sold"].shift(lag)
            # rolling statistics
            df.loc[idx, "roll_7_mean"] = (grp["Units_Sold"]
                                          .shift(1).rolling(7).mean())
            df.loc[idx, "roll_7_std"]  = (grp["Units_Sold"]
                                          .shift(1).rolling(7).std())
            df.loc[idx, "roll_30_mean"]= (grp["Units_Sold"]
                                          .shift(1).rolling(30).mean())

        # ── Encode Product_ID ─────────────────
        df["Product_Enc"] = self.le.fit_transform(df["Product_ID"])

        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    @property
    def feature_columns(self):
        return [
            "Product_Enc", "DayOfWeek", "Month", "Quarter",
            "WeekOfYear", "DayOfYear", "Year",
            "Is_Weekend", "Is_MonthEnd", "Is_MonthStart",
            "Is_Holiday_Season",
            "Month_sin", "Month_cos", "DOW_sin", "DOW_cos",
            "lag_1", "lag_3", "lag_7", "lag_14", "lag_21",
            "roll_7_mean", "roll_7_std", "roll_30_mean",
            "Lead_Time_Days", "Unit_Cost",
        ]


# ─────────────────────────────────────────────
# CLASS: DemandForecaster
# ─────────────────────────────────────────────
class DemandForecaster:
    """
    Trains XGBoost & Random Forest on time-series CV splits,
    then blends predictions for final 7-day forecast.
    """

    XGB_PARAMS = dict(
        n_estimators     = 400,
        max_depth        = 6,
        learning_rate    = 0.05,
        subsample        = 0.8,
        min_samples_split= 5,
        random_state     = 42,
    )
    RF_PARAMS  = dict(
        n_estimators = 300,
        max_depth    = 12,
        min_samples_split = 5,
        random_state = 42,
        n_jobs       = -1,
    )
    BLEND_WEIGHT_XGB = 0.60   # 60 % XGBoost, 40 % RF

    def __init__(self, df_feat: pd.DataFrame, features: list):
        self.df       = df_feat
        self.features = features
        self.xgb_model = None
        self.rf_model  = None

    def _split_data(self):
        tscv  = TimeSeriesSplit(n_splits=5)
        X     = self.df[self.features].values
        y     = self.df["Units_Sold"].values
        splits= list(tscv.split(X))
        tr, te = splits[-1]         # use last fold as hold-out
        return X[tr], X[te], y[tr], y[te]

    def train(self):
        print("  → Splitting data (TimeSeriesSplit) …")
        X_tr, X_te, y_tr, y_te = self._split_data()

        print("  → Training XGBoost …")
        self.xgb_model = GradientBoostingRegressor(**self.XGB_PARAMS)
        self.xgb_model.fit(X_tr, y_tr)

        print("  → Training Random Forest …")
        self.rf_model  = RandomForestRegressor(**self.RF_PARAMS)
        self.rf_model.fit(X_tr, y_tr)

        return X_te, y_te

    def evaluate(self, X_te, y_te) -> dict:
        xgb_pred  = self.xgb_model.predict(X_te)
        rf_pred   = self.rf_model.predict(X_te)
        blend     = (self.BLEND_WEIGHT_XGB * xgb_pred +
                     (1 - self.BLEND_WEIGHT_XGB) * rf_pred)

        def _metrics(pred, name):
            mae  = mean_absolute_error(y_te, pred)
            rmse = np.sqrt(mean_squared_error(y_te, pred))
            r2   = r2_score(y_te, pred)
            return {"Model": name, "MAE": round(mae,2),
                    "RMSE": round(rmse,2), "R2": round(r2,4)}

        results = [
            _metrics(xgb_pred,  "GradientBoosting"),
            _metrics(rf_pred,   "Random Forest"),
            _metrics(blend,     "Ensemble (Blend)"),
        ]
        return results, blend, y_te

    def save_models(self):
        joblib.dump(self.xgb_model, os.path.join(MODEL_DIR, "xgb_model.pkl"))
        joblib.dump(self.rf_model,  os.path.join(MODEL_DIR, "rf_model.pkl"))
        print(f"  ✅  Models saved → {MODEL_DIR}/")

    def feature_importance(self) -> pd.DataFrame:
        imp = pd.DataFrame({
            "Feature"       : self.features,
            "XGB_Importance": self.xgb_model.feature_importances_,
            "RF_Importance" : self.rf_model.feature_importances_,
        })
        imp["Avg_Importance"] = (imp["XGB_Importance"] +
                                  imp["RF_Importance"]) / 2
        return imp.sort_values("Avg_Importance", ascending=False)


# ─────────────────────────────────────────────
# CLASS: 7-Day Forecaster
# ─────────────────────────────────────────────
class SevenDayForecaster:
    """
    Rolls forward 7 days per product using the trained ensemble,
    updating lag features at each step.
    """

    def __init__(self, df_feat: pd.DataFrame, features: list,
                 xgb_model, rf_model,
                 blend_w: float = 0.60):
        self.df      = df_feat
        self.features= features
        self.xgb     = xgb_model
        self.rf      = rf_model
        self.bw      = blend_w

    def _predict_one(self, row_dict: dict) -> float:
        X = np.array([[row_dict[f] for f in self.features]])
        return (self.bw * self.xgb.predict(X)[0] +
                (1 - self.bw) * self.rf.predict(X)[0])

    def forecast(self) -> pd.DataFrame:
        all_preds = []

        for pid, grp in self.df.groupby("Product_ID"):
            grp = grp.sort_values("Date").copy()
            last_date    = grp["Date"].max()
            history      = grp["Units_Sold"].tolist()

            base_row = grp.iloc[-1].to_dict()

            for d in range(1, 8):
                forecast_date = last_date + pd.Timedelta(days=d)

                row = base_row.copy()
                row["Date"]         = forecast_date
                row["DayOfWeek"]    = forecast_date.dayofweek
                row["Month"]        = forecast_date.month
                row["Quarter"]      = (forecast_date.month - 1) // 3 + 1
                row["WeekOfYear"]   = forecast_date.isocalendar()[1]
                row["DayOfYear"]    = forecast_date.timetuple().tm_yday
                row["Year"]         = forecast_date.year
                row["Is_Weekend"]   = int(forecast_date.weekday() >= 5)
                row["Is_MonthEnd"]  = int(forecast_date == (
                    forecast_date + pd.offsets.MonthEnd(0)))
                row["Is_MonthStart"]= int(forecast_date.day == 1)
                row["Is_Holiday_Season"] = int(forecast_date.month in [11,12])
                row["Month_sin"]    = np.sin(2*np.pi*row["Month"]/12)
                row["Month_cos"]    = np.cos(2*np.pi*row["Month"]/12)
                row["DOW_sin"]      = np.sin(2*np.pi*row["DayOfWeek"]/7)
                row["DOW_cos"]      = np.cos(2*np.pi*row["DayOfWeek"]/7)

                n = len(history)
                row["lag_1"]        = history[-1]  if n>=1  else 0
                row["lag_3"]        = history[-3]  if n>=3  else 0
                row["lag_7"]        = history[-7]  if n>=7  else 0
                row["lag_14"]       = history[-14] if n>=14 else 0
                row["lag_21"]       = history[-21] if n>=21 else 0
                row["roll_7_mean"]  = np.mean(history[-7:])  if n>=7  else np.mean(history)
                row["roll_7_std"]   = np.std(history[-7:])   if n>=7  else np.std(history)
                row["roll_30_mean"] = np.mean(history[-30:]) if n>=30 else np.mean(history)

                pred = max(0, round(self._predict_one(row), 1))
                history.append(pred)

                all_preds.append({
                    "Product_ID"       : pid,
                    "Product_Name"     : grp["Product_Name"].iloc[0],
                    "Forecast_Date"    : forecast_date.date(),
                    "Predicted_Units"  : pred,
                    "Is_Weekend"       : bool(row["Is_Weekend"]),
                    "Is_Holiday_Season": bool(row["Is_Holiday_Season"]),
                })

        return pd.DataFrame(all_preds)


# ─────────────────────────────────────────────
# CLASS: ML Visualiser
# ─────────────────────────────────────────────
class MLVisualiser:

    def __init__(self, metrics: list, blend_pred, y_te,
                 forecast_df: pd.DataFrame, feat_imp: pd.DataFrame):
        self.metrics     = metrics
        self.blend_pred  = blend_pred
        self.y_te        = y_te
        self.forecast_df = forecast_df
        self.feat_imp    = feat_imp

    def plot(self, save_path: str):
        fig = plt.figure(figsize=(22, 16), facecolor="#0f1117")
        fig.suptitle("🤖  Smart Inventory Optimizer — ML Forecast Dashboard",
                     fontsize=22, fontweight="bold",
                     color="white", y=0.98)

        gs  = gridspec.GridSpec(3, 3, figure=fig,
                                hspace=0.45, wspace=0.35)
        ax1 = fig.add_subplot(gs[0, :2])   # actual vs predicted
        ax2 = fig.add_subplot(gs[0, 2])    # metrics table
        ax3 = fig.add_subplot(gs[1, :2])   # 7-day forecast
        ax4 = fig.add_subplot(gs[1, 2])    # feature importance
        ax5 = fig.add_subplot(gs[2, :])    # residuals

        dark_bg = "#1e2130"
        for ax in [ax1,ax2,ax3,ax4,ax5]:
            ax.set_facecolor(dark_bg)
            ax.tick_params(colors="white")
            for sp in ax.spines.values():
                sp.set_edgecolor("#444")
            ax.yaxis.label.set_color("white")
            ax.xaxis.label.set_color("white")
            ax.title.set_color("white")

        n_plot = min(300, len(self.y_te))
        ax1.plot(self.y_te[:n_plot],  label="Actual",
                 color="#00d4ff", linewidth=1.4)
        ax1.plot(self.blend_pred[:n_plot], label="Ensemble Forecast",
                 color="#ff6b6b", linewidth=1.4, alpha=0.85)
        ax1.fill_between(range(n_plot),
                         self.y_te[:n_plot], self.blend_pred[:n_plot],
                         alpha=0.15, color="#ffd166")
        ax1.set_title("Actual vs. Predicted Units Sold (Hold-out Set, first 300)")
        ax1.set_xlabel("Time Step")
        ax1.set_ylabel("Units Sold")
        ax1.legend(facecolor="#1e2130", labelcolor="white", fontsize=9)

        # Metrics table
        ax2.axis("off")
        mdf = pd.DataFrame(self.metrics)
        tbl = ax2.table(
            cellText   = mdf.values,
            colLabels  = mdf.columns,
            cellLoc    = "center",
            loc        = "center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1.2, 2.0)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_facecolor("#2d3250" if r > 0 else "#00d4ff")
            cell.set_text_props(color="white" if r > 0 else "#0f1117",
                                fontweight="bold")
            cell.set_edgecolor("#444")
        ax2.set_title("Model Evaluation Metrics", pad=12)

        # 7-day forecast (top-3 products)
        top3 = (self.forecast_df.groupby("Product_ID")["Predicted_Units"]
                .sum().nlargest(3).index.tolist())
        colors = ["#00d4ff", "#ff6b6b", "#ffd166"]
        for pid, col in zip(top3, colors):
            sub  = self.forecast_df[self.forecast_df["Product_ID"] == pid]
            name = sub["Product_Name"].iloc[0]
            ax3.plot(range(7), sub["Predicted_Units"].values,
                     marker="o", label=name, color=col, linewidth=2)
            # weekend shading
            for i, (_, row) in enumerate(sub.iterrows()):
                if row["Is_Weekend"]:
                    ax3.axvspan(i-0.5, i+0.5,
                                alpha=0.12, color="yellow")
        ax3.set_title("7-Day Demand Forecast (Top 3 Products) — Weekend shaded")
        ax3.set_xlabel("Day")
        ax3.set_ylabel("Predicted Units")
        ax3.set_xticks(range(7))
        ax3.set_xticklabels(
            self.forecast_df[self.forecast_df["Product_ID"]==top3[0]]
            ["Forecast_Date"].astype(str).tolist(),
            rotation=30, fontsize=8, color="white"
        )
        ax3.legend(facecolor="#1e2130", labelcolor="white", fontsize=9)

        # Feature importance (top-12)
        top_imp = self.feat_imp.head(12)
        y_pos   = range(len(top_imp))
        ax4.barh(y_pos, top_imp["XGB_Importance"],
                 0.4, label="XGBoost", color="#00d4ff", align="center")
        ax4.barh([y + 0.4 for y in y_pos], top_imp["RF_Importance"],
                 0.4, label="RF", color="#ff6b6b", align="center")
        ax4.set_yticks([y + 0.2 for y in y_pos])
        ax4.set_yticklabels(top_imp["Feature"], fontsize=8, color="white")
        ax4.set_title("Feature Importance (Top 12)")
        ax4.legend(facecolor="#1e2130", labelcolor="white", fontsize=8)

        # Residuals
        residuals = self.y_te - self.blend_pred
        ax5.scatter(range(len(residuals)), residuals,
                    color="#06d6a0", alpha=0.4, s=6)
        ax5.axhline(0, color="#ffd166", linewidth=1.4, linestyle="--")
        ax5.set_title("Residuals (Actual − Predicted) — Random scatter = good fit")
        ax5.set_xlabel("Time Step")
        ax5.set_ylabel("Residual (units)")

        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        print(f"  ✅  ML dashboard saved → {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run_part2():
    print("\n" + "="*60)
    print("  PART 2 — ML Demand Forecasting")
    print("="*60)

    # Load data
    print("\n[1/5] Loading dataset …")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. Run Part 1 first.")
    df = pd.read_csv(DATASET_PATH, parse_dates=["Date"])
    print(f"  ✅  Loaded {len(df):,} rows.")

    # Feature engineering
    print("\n[2/5] Engineering features …")
    fe      = FeatureEngineer(df)
    df_feat = fe.build_features()
    print(f"  ✅  Feature matrix: {df_feat.shape}")

    # Train
    print("\n[3/5] Training models …")
    forecaster = DemandForecaster(df_feat, fe.feature_columns)
    X_te, y_te = forecaster.train()
    forecaster.save_models()

    # Evaluate
    print("\n[4/5] Evaluating …")
    metrics, blend_pred, y_te = forecaster.evaluate(X_te, y_te)
    print("\n  ── Model Metrics ──")
    for m in metrics:
        print(f"  {m['Model']:25s}  MAE={m['MAE']:6.2f}  "
              f"RMSE={m['RMSE']:6.2f}  R²={m['R2']:.4f}")

    # 7-day forecast
    print("\n[5/5] Generating 7-day forecast …")
    s7   = SevenDayForecaster(df_feat, fe.feature_columns,
                               forecaster.xgb_model, forecaster.rf_model)
    fc7  = s7.forecast()
    fc7.to_csv(FORECAST_PATH, index=False)
    print(f"  ✅  Forecast saved → {FORECAST_PATH}")

    # Visualise
    imp = forecaster.feature_importance()
    viz = MLVisualiser(metrics, blend_pred, y_te, fc7, imp)
    viz.plot(ML_PLOT)

    print("\n✅  Part 2 complete.\n")
    return df_feat, fc7, metrics


if __name__ == "__main__":
    df_feat, fc7, metrics = run_part2()
