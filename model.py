import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, os
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

# ── Load & feature engineer ─────────────────────────────────────────────────
def load_and_engineer(path="data/orders.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Encode categoricals
    le_city    = LabelEncoder()
    le_cuisine = LabelEncoder()
    le_weather = LabelEncoder()
    df["city_enc"]    = le_city.fit_transform(df["city"])
    df["cuisine_enc"] = le_cuisine.fit_transform(df["cuisine"])
    df["weather_enc"] = le_weather.fit_transform(df["weather"])

    # Lag features (per city+cuisine group)
    df = df.sort_values(["city", "cuisine", "date"])
    for lag in [7, 14, 28]:
        df[f"lag_{lag}"] = df.groupby(["city", "cuisine"])["orders"].shift(lag)

    # Rolling features
    for window in [7, 14]:
        df[f"rolling_mean_{window}"] = (
            df.groupby(["city", "cuisine"])["orders"]
              .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        df[f"rolling_std_{window}"] = (
            df.groupby(["city", "cuisine"])["orders"]
              .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std().fillna(0))
        )

    df = df.dropna().reset_index(drop=True)
    return df, le_city, le_cuisine, le_weather

# ── Train / evaluate ─────────────────────────────────────────────────────────
def train_and_evaluate(df):
    feature_cols = [
        "city_enc", "cuisine_enc", "weather_enc",
        "day_of_week", "month", "week_of_year", "is_weekend", "is_holiday",
        "lag_7", "lag_14", "lag_28",
        "rolling_mean_7", "rolling_mean_14",
        "rolling_std_7", "rolling_std_14"
    ]

    X = df[feature_cols]
    y = df["orders"]

    # Time-series split — no leakage
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    models = {
        "Linear Regression":    LinearRegression(),
        "Random Forest":        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting":    GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100
        results[name] = {"model": model, "preds": preds, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}
        print(f"{name:22s}  MAE={mae:.1f}  RMSE={rmse:.1f}  R²={r2:.3f}  MAPE={mape:.1f}%")

    best_name = min(results, key=lambda k: results[k]["RMSE"])
    print(f"\n✅ Best model: {best_name}")
    return results, best_name, X_test, y_test, feature_cols, split_idx, df

# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_all(results, best_name, X_test, y_test, df, feature_cols, split_idx):
    best = results[best_name]

    # 1. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y_test.values[:200], label="Actual", linewidth=1.5, color="#e74c3c")
    ax.plot(best["preds"][:200],  label=f"Predicted ({best_name})", linewidth=1.5, color="#2ecc71", linestyle="--")
    ax.set_title("Actual vs Predicted Orders (first 200 test samples)")
    ax.set_xlabel("Sample"); ax.set_ylabel("Orders")
    ax.legend(); plt.tight_layout()
    plt.savefig("outputs/actual_vs_predicted.png", dpi=150)
    plt.close()

    # 2. Model comparison bar chart
    names = list(results.keys())
    rmses = [results[n]["RMSE"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, rmses, color=["#3498db", "#e74c3c", "#2ecc71"])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_title("Model Comparison — RMSE (lower is better)")
    ax.set_ylabel("RMSE"); plt.tight_layout()
    plt.savefig("outputs/model_comparison.png", dpi=150)
    plt.close()

    # 3. Feature importance (RF)
    rf = results["Random Forest"]["model"]
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    importances.tail(10).plot(kind="barh", color="#9b59b6", ax=ax)
    ax.set_title("Top 10 Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()

    # 4. Demand heatmap by city & cuisine
    pivot = df.groupby(["city", "cuisine"])["orders"].mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax)
    ax.set_title("Average Orders: City × Cuisine")
    plt.tight_layout()
    plt.savefig("outputs/demand_heatmap.png", dpi=150)
    plt.close()

    # 5. Weekly seasonality
    weekly = df.groupby("day_of_week")["orders"].mean()
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(days, weekly.values, color="#f39c12")
    ax.set_title("Average Orders by Day of Week")
    ax.set_ylabel("Avg Orders"); plt.tight_layout()
    plt.savefig("outputs/weekly_seasonality.png", dpi=150)
    plt.close()

    print("✅ All plots saved to outputs/")

# ── Save metrics CSV ──────────────────────────────────────────────────────────
def save_metrics(results):
    rows = []
    for name, r in results.items():
        rows.append({"Model": name, "MAE": round(r["MAE"],2),
                     "RMSE": round(r["RMSE"],2), "R2": round(r["R2"],3),
                     "MAPE(%)": round(r["MAPE"],2)})
    pd.DataFrame(rows).to_csv("outputs/model_metrics.csv", index=False)
    print("✅ Metrics saved to outputs/model_metrics.csv")

if __name__ == "__main__":
    print("Loading data...")
    df, *encoders = load_and_engineer()
    print(f"Dataset shape after feature engineering: {df.shape}\n")

    print("Training models...")
    results, best_name, X_test, y_test, feature_cols, split_idx, df = train_and_evaluate(df)

    print("\nGenerating plots...")
    plot_all(results, best_name, X_test, y_test, df, feature_cols, split_idx)
    save_metrics(results)
