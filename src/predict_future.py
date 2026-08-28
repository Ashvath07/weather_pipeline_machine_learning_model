import pandas as pd


FEATURES = [
    "DAY_OF_YEAR",
    "MONTH",
    "DAY_OF_WEEK",
    "TEMP_LAG_1",
    "TEMP_LAG_3",
    "TEMP_LAG_7",
    "TEMP_ROLLING_3"
]


def forecast_future(
    model,
    historical_df,
    target_date
):

    historical_df = (
        historical_df
        .copy()
        .sort_values("DATE")
        .reset_index(drop=True)
    )

    # --------------------------------
    # Check historical data
    # --------------------------------

    if len(historical_df) < 7:

        raise ValueError(
            "At least 7 historical "
            "temperature records are "
            "required."
        )

    # --------------------------------
    # Temperature history
    # --------------------------------

    temperatures = (
        historical_df["TEMPERATURE"]
        .astype(float)
        .tolist()
    )

    last_date = pd.to_datetime(
        historical_df["DATE"].iloc[-1]
    )

    target_date = pd.to_datetime(
        target_date
    )

    predictions = []

    current_date = last_date

    # --------------------------------
    # Recursive forecasting
    # --------------------------------

    while current_date < target_date:

        current_date = (
            current_date
            + pd.Timedelta(days=1)
        )

        # Lag features

        lag_1 = temperatures[-1]

        lag_3 = temperatures[-3]

        lag_7 = temperatures[-7]

        # Rolling average

        rolling_3 = sum(
            temperatures[-3:]
        ) / 3

        # Calendar features

        day_of_year = (
            current_date.dayofyear
        )

        month = (
            current_date.month
        )

        day_of_week = (
            current_date.dayofweek
        )

        # --------------------------------
        # Create input
        # --------------------------------

        X_future = pd.DataFrame([
            {
                "DAY_OF_YEAR":
                    day_of_year,

                "MONTH":
                    month,

                "DAY_OF_WEEK":
                    day_of_week,

                "TEMP_LAG_1":
                    lag_1,

                "TEMP_LAG_3":
                    lag_3,

                "TEMP_LAG_7":
                    lag_7,

                "TEMP_ROLLING_3":
                    rolling_3
            }
        ])

        # --------------------------------
        # Predict
        # --------------------------------

        prediction = model.predict(
            X_future[FEATURES]
        )[0]

        prediction = float(
            prediction
        )

        # --------------------------------
        # Add prediction to history
        # --------------------------------

        temperatures.append(
            prediction
        )

        predictions.append(
            {
                "DATE": current_date,
                "PREDICTED_TEMPERATURE":
                    round(
                        prediction,
                        2
                    )
            }
        )

    # --------------------------------
    # Result
    # --------------------------------

    forecast_df = pd.DataFrame(
        predictions
    )

    print(
        "\n===== FUTURE FORECAST ====="
    )

    print(
        forecast_df
        .to_string(index=False)
    )

    return forecast_df