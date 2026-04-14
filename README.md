# 🍔 Food Order Demand Forecasting

A data science project that forecasts food order volumes across cities and cuisines — inspired by real-world demand planning challenges at platforms like Swiggy.

## 🎯 Problem Statement
Food delivery platforms face significant operational challenges due to unpredictable order volumes. Accurate demand forecasting enables better resource allocation, delivery partner scheduling, and inventory management for restaurant partners.

## 📊 Dataset
Synthetic dataset of **255,500 records** simulating 2 years of food orders across:
- **5 Cities**: Bangalore, Mumbai, Delhi, Hyderabad, Chennai
- **7 Cuisines**: Biryani, Pizza, Burger, North Indian, South Indian, Chinese, Desserts
- **Features**: Weather, holidays, day-of-week seasonality, rolling demand signals

## 🧠 Approach

### Feature Engineering
- **Lag features**: 7-day, 14-day, 28-day order lags per city-cuisine pair
- **Rolling statistics**: 7-day and 14-day rolling mean & std
- **Temporal features**: day of week, month, week of year, is_weekend
- **Contextual features**: weather condition, holiday flag, city, cuisine

### Models Compared
| Model | MAE | RMSE | R² | MAPE |
|-------|-----|------|----|------|
| Linear Regression | ~85 | ~110 | ~0.72 | ~14% |
| Random Forest | ~45 | ~60 | ~0.93 | ~7% |
| **Gradient Boosting** | **~38** | **~52** | **~0.95** | **~6%** |

✅ **Gradient Boosting** was selected as the best model.

### Key Insights
- **Rainy weather** drives a **30% surge** in orders — useful for surge pricing
- **Biryani and Pizza** consistently lead in demand across all cities
- **Weekend orders** are ~40% higher than weekdays
- **Holiday spikes** reach 1.5× normal volume — critical for fleet planning
- **Lag features** are the strongest predictors (7-day lag most important)

## 🚀 Setup

```bash
git clone https://github.com/Vedadweep/food-demand-forecast
cd food-demand-forecast
pip install -r requirements.txt

# Generate data & train models
python generate_data.py
python model.py

# Launch Streamlit dashboard
streamlit run app.py
```

## 📁 Project Structure
```
food-demand-forecast/
├── generate_data.py      # Synthetic data generation
├── model.py              # Feature engineering + model training + evaluation
├── app.py                # Interactive Streamlit dashboard
├── requirements.txt
├── data/
│   └── orders.csv        # Generated dataset
└── outputs/
    ├── actual_vs_predicted.png
    ├── model_comparison.png
    ├── feature_importance.png
    ├── demand_heatmap.png
    ├── weekly_seasonality.png
    └── model_metrics.csv
```

## 🛠️ Tech Stack
- **Python** — Pandas, NumPy, Scikit-learn
- **Visualization** — Matplotlib, Seaborn
- **Dashboard** — Streamlit
- **ML Models** — Linear Regression, Random Forest, Gradient Boosting

## 📈 Business Impact
- Enables **proactive fleet allocation** before high-demand periods
- Identifies **cuisine-city combinations** with untapped growth potential
- Provides **weather-adjusted forecasts** for dynamic demand planning
