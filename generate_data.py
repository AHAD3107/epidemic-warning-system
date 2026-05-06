import pandas as pd
import numpy as np

print("Generating 3 years of synthetic public health data...")
np.random.seed(42)
weeks = pd.date_range(start='2023-01-01', periods=156, freq='W')

# Weather patterns
temperature = 25 + 10 * np.sin(np.linspace(0, 6 * np.pi, 156)) + np.random.normal(0, 2, 156)
rainfall = np.where(temperature > 28, np.random.normal(50, 20, 156), np.random.normal(5, 5, 156))
rainfall = np.clip(rainfall, 0, None) 

# Dengue cases (lagging behind rainfall)
shifted_rain = pd.Series(rainfall).shift(3).fillna(0).values
cases = 5 + (shifted_rain * 0.5) + np.random.normal(0, 5, 156)
cases = np.clip(cases, 0, None).astype(int)

# Compile and save
df = pd.DataFrame({
    'Temperature_C': temperature,
    'Rainfall_mm': rainfall,
    'Cases': cases
}, index=weeks)

df.to_csv("kolhapur_synthetic_health.csv")
print("Saved to kolhapur_synthetic_health.csv")