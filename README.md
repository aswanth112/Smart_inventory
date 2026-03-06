🏪 Smart Inventory Optimizer

An end-to-end Supply Chain Analytics & Machine Learning project built with Python and Streamlit.


📌 Project Overview
Retail businesses lose money in two ways:

📦 Overstocking — too much money stuck in the warehouse
❌ Stockouts — customers leave because items are unavailable

The Smart Inventory Optimizer solves both problems by combining supply chain mathematics with machine learning to tell a business manager exactly:

When to reorder stock
How many units to order
Which products are at risk of running out
What demand will look like for the next 7 days


🎯 Key Features
FeatureDescription📊 Data Generation18,260 rows of realistic retail data with seasonality and trends🧮 EOQ CalculatorEconomic Order Quantity using mathematical optimization🛡️ Safety StockStatistical buffer stock at 95% service level🔁 Reorder PointAutomatic ROP calculation per product🤖 ML Forecasting7-day demand forecast using ensemble ML model (R² = 0.90)🚨 Risk AlertsColor-coded stockout risk 🔴 Critical / 🟡 Warning / 🟢 Safe⚙️ OptimizerTells exactly how many units to buy to minimize total cost📈 DashboardInteractive Streamlit web app with Plotly charts

🛠️ Tech Stack
CategoryTools UsedLanguagePython 3.10+DataPandas, NumPyVisualizationMatplotlib, Seaborn, PlotlyMathematicsSciPyMachine LearningScikit-learn (Gradient Boosting + Random Forest)DashboardStreamlitModel SavingJoblib

📐 Supply Chain Formulas Used
Safety Stock
Safety Stock = Z × σ × √L

Z = 1.65 (95% service level)
σ = standard deviation of daily demand
L = lead time in days

Reorder Point (ROP)
ROP = Average Daily Demand × Lead Time + Safety Stock
Economic Order Quantity (EOQ)
EOQ = √(2 × D × S / H)

D = Annual demand
S = Ordering cost per order (₹50)
H = Holding cost per unit per year (25% of unit cost)


🤖 Machine Learning Details
Models Used

Gradient Boosting Regressor — captures complex demand patterns
Random Forest Regressor — handles noise and outliers
Ensemble Blend — 60% GBR + 40% RF for best accuracy

Model Performance
ModelMAERMSER²Gradient Boosting5.697.950.9054Random Forest5.758.000.9041Ensemble (Final)5.647.870.9073

📁 Project Structure
smart-inventory-optimizer/
├── part1_data_generation.py
├── part2_ml_forecasting.py
├── app.py
└── outputs/
├── inventory_data.csv
├── inventory_kpis.csv
├── forecast_7day.csv
├── eda_dashboard.png
├── ml_forecast_dashboard.png
└── models/
├── xgb_model.pkl
└── rf_model.pkl

🚀 How to Run
Step 1 — Install dependencies
pip install pandas numpy matplotlib seaborn scipy scikit-learn joblib streamlit plotly
Step 2 — Generate data and train model
python part1_data_generation.py
python part2_ml_forecasting.py
Step 3 — Launch dashboard
streamlit run app.py
Step 4 — Open browser
http://localhost:8501

📊 Dataset Details
PropertyValueTotal Rows18,260Products10 (Laptop, Monitor, Keyboard, Mouse etc.)Warehouses4 (North, South, East, West)Date Range2022 — 2026
Realistic Patterns Built In

Weekend demand is 35% higher than weekdays
November–December holiday season spike (30–50% higher)
8% year-over-year growth trend
Random noise using normal distribution


💡 Business Impact
A retail manager using this tool can:

Reduce stockouts by ~40% using safety stock buffer
Cut ordering costs by ordering at EOQ
Plan purchases using 7-day ML forecast
Prioritize action using color-coded risk alerts
