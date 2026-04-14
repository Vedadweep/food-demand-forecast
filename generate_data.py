import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

def generate_food_orders(n_days=730):
    """Generate synthetic food order data mimicking a delivery platform."""
    start = datetime(2023, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n_days)]

    records = []
    cities = ["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Chennai"]
    cuisines = ["North Indian", "South Indian", "Chinese", "Pizza", "Biryani", "Burger", "Desserts"]
    weather = ["Clear", "Rainy", "Cloudy", "Hot"]

    for date in dates:
        for city in cities:
            for cuisine in cuisines:
                # Base demand
                base = np.random.randint(200, 800)

                # Day of week effect (weekend boost)
                dow = date.weekday()
                dow_mult = 1.4 if dow >= 5 else (1.2 if dow == 4 else 1.0)

                # Month seasonality
                month = date.month
                season_mult = 1.3 if month in [12, 1, 2] else (1.15 if month in [6, 7, 8] else 1.0)

                # Cuisine-specific patterns
                cuisine_mult = {
                    "Biryani": 1.5, "Pizza": 1.3, "Burger": 1.2,
                    "North Indian": 1.1, "Chinese": 1.0,
                    "South Indian": 0.9, "Desserts": 0.8
                }[cuisine]

                # Weather effect
                w = np.random.choice(weather, p=[0.5, 0.2, 0.2, 0.1])
                weather_mult = 1.3 if w == "Rainy" else (0.9 if w == "Hot" else 1.0)

                # City effect
                city_mult = {"Bangalore": 1.3, "Mumbai": 1.2, "Delhi": 1.1,
                             "Hyderabad": 1.0, "Chennai": 0.95}[city]

                # Is holiday
                is_holiday = 1 if (date.month == 10 and date.day in [2, 24]) or \
                                   (date.month == 12 and date.day == 25) or \
                                   (date.month == 1 and date.day == 1) else 0
                holiday_mult = 1.5 if is_holiday else 1.0

                # Final orders with noise
                orders = int(base * dow_mult * season_mult * cuisine_mult *
                             weather_mult * city_mult * holiday_mult *
                             np.random.uniform(0.85, 1.15))

                records.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "city": city,
                    "cuisine": cuisine,
                    "orders": orders,
                    "weather": w,
                    "is_holiday": is_holiday,
                    "day_of_week": dow,
                    "month": month,
                    "week_of_year": date.isocalendar()[1],
                    "is_weekend": int(dow >= 5)
                })

    df = pd.DataFrame(records)
    df.to_csv("data/orders.csv", index=False)
    print(f"Generated {len(df)} records across {n_days} days, {len(cities)} cities, {len(cuisines)} cuisines.")
    return df

if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = generate_food_orders()
    print(df.head())
    print(df.describe())
