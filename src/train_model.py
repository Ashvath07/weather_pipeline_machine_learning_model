import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


MODEL_DIR = os.path.join(
    os.path.dirname(
        os.path.dirname(__file__)
    ),
    "models",
    "temperature_models"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


FEATURES = [
    "DAY_OF_YEAR",
    "MONTH",
    "DAY_OF_WEEK",
    "TEMP_LAG_1",
    "TEMP_LAG_3",
    "TEMP_LAG_7",
    "TEMP_ROLLING_3"
]

TARGET = "TEMPERATURE"


def train_model(
    daily_df,
    city="Chennai"
):

    city_df = daily_df[
        daily_df["CITY"].str.upper()
        == city.upper()
    ].copy()

    city_df = city_df.sort_values(
        "DATE"
    ).reset_index(drop=True)

    print(
        f"\nTraining model for: {city}"
    )

    print(
        f"Usable records: "
        f"{len(city_df)}"
    )

    # --------------------------------
    # Minimum data check
    # --------------------------------

    if len(city_df) < 15:

        print(
            f"Not enough data for {city}. "
            f"Skipping model."
        )

        return None

    # --------------------------------
    # Features and target
    # --------------------------------

    X = city_df[FEATURES]

    y = city_df[TARGET]

    # --------------------------------
    # Time-series split
    # --------------------------------

    split_index = int(
        len(city_df) * 0.8
    )

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    # --------------------------------
    # Random Forest
    # --------------------------------

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=6,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------
    # Test prediction
    # --------------------------------

    predictions = model.predict(
        X_test
    )

    # --------------------------------
    # Metrics
    # --------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    if len(y_test) > 1:
        r2 = r2_score(
            y_test,
            predictions
        )
    else:
        r2 = 0.0

    print(
        f"\n===== MODEL RESULTS: {city} ====="
    )

    print(
        f"MAE  : {mae:.2f} °C"
    )

    print(
        f"RMSE : {rmse:.2f} °C"
    )

    print(
        f"R²   : {r2:.2f}"
    )

    # --------------------------------
    # Save model
    # --------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        f"{city.lower()}_temperature_model.pkl"
    )

    joblib.dump(
        model,
        model_path
    )

    print(
        f"\nModel saved:"
    )

    print(
        model_path
    )

    return (
        model,
        city_df.iloc[:split_index],
        city_df.iloc[split_index:]
    )