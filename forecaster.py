import pandas as pd
from sktime.forecasting.compose import make_reduction
from sktime.split import temporal_train_test_split
from xgboost import XGBRegressor
from sktime.forecasting.base import ForecastingHorizon

def load_data(filepath):
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    df.index.freq = 'W-SUN' # Define the weekly frequency explicitly
    return df

def train_model(df):
    # Target (y) and Exogenous Variables (X)
    y = df[['Cases']]
    X = df[['Temperature_C', 'Rainfall_mm']]

    # Split into training (past) and testing (future)
    y_train, y_test, X_train, X_test = temporal_train_test_split(y, X, test_size=12)

    # Build the sktime reduction pipeline
    print("Training XGBoost Time-Series Forecaster...")
    regressor = XGBRegressor(n_estimators=100, learning_rate=0.1)

    # window_length=4 means it looks at the past month to predict next week
    forecaster = make_reduction(regressor, window_length=4, strategy="recursive")
    forecaster.fit(y=y_train, X=X_train)

    return forecaster, X_test, y_test

if __name__ == "__main__":
    df = load_data("kolhapur_synthetic_health.csv")
    model, X_test, y_test = train_model(df)

    # Forecast the next 12 weeks
    fh = ForecastingHorizon(y_test.index, is_relative=False)
    predictions = model.predict(fh=fh, X=X_test)

    print("\n--- Next 12 Weeks Forecast ---")
    print(predictions)
    # Define the municipal crisis threshold
    EPIDEMIC_THRESHOLD = 25  

    print("\n--- EARLY WARNING RADAR ---")
    for date, row in predictions.iterrows():
        predicted_cases = int(row['Cases'])
        if predicted_cases >= EPIDEMIC_THRESHOLD:
            print(f"⚠️ [ALERT] Week of {date.date()}: High risk detected ({predicted_cases} cases). Recommend immediate vector control.")
        else:
            print(f"✅ [SAFE]  Week of {date.date()}: Normal levels ({predicted_cases} cases).")
            