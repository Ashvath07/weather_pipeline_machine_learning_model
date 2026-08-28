import os
import pandas as pd

from config import (
    MODEL_PATH,
    OUTPUT_DIR,
    PREDICTION_OUTPUT
)

from load_data import load_weather_data
from preprocessing import prepare_daily_data
from train_model import train_model
from evaluate_model import evaluate_model
from predict_future import forecast_future


def main():

    print("\n========================================")
    print("          WEATHER ML PIPELINE")
    print("========================================")

    # =================================
    # 0. Create output directory
    # =================================

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # =================================
    # 1. Ask user for city
    # =================================

    print("\nEnter the city you want to predict.")

    city_input = input(
        "City Name: "
    ).strip()

    if not city_input:

        print(
            "\n❌ City name cannot be empty."
        )

        return

    # =================================
    # 2. Ask user for prediction date
    # =================================

    print(
        "\nEnter the date you want to predict."
    )

    date_input = input(
        "Prediction Date (YYYY-MM-DD): "
    ).strip()

    if not date_input:

        print(
            "\n❌ Prediction date cannot be empty."
        )

        return

    # =================================
    # Validate date
    # =================================

    try:

        prediction_date = pd.to_datetime(
            date_input
        ).normalize()

    except Exception:

        print(
            "\n❌ Invalid date format."
        )

        print(
            "Please use YYYY-MM-DD."
        )

        return

    print(
        f"\n✓ Selected City : {city_input}"
    )

    print(
        f"✓ Selected Date : "
        f"{prediction_date.date()}"
    )

    # =================================
    # 3. Load Snowflake data
    # =================================

    print(
        "\n[1/7] Loading weather data..."
    )

    df = load_weather_data()

    if df is None or df.empty:

        print(
            "\n❌ No weather data found."
        )

        return

    print(
        f"✓ Loaded records: "
        f"{len(df):,}"
    )

    # =================================
    # 4. Preprocessing
    # =================================

    print(
        "\n[2/7] Preprocessing data..."
    )

    daily_df = prepare_daily_data(
        df
    )

    if daily_df is None or daily_df.empty:

        print(
            "\n❌ No data available "
            "after preprocessing."
        )

        return

    # Make sure DATE is datetime
    daily_df["DATE"] = pd.to_datetime(
        daily_df["DATE"]
    ).dt.normalize()

    print(
        f"✓ Daily records: "
        f"{len(daily_df):,}"
    )

    # =================================
    # 5. Check city exists
    # =================================

    available_cities = (
        daily_df["CITY"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
        .unique()
    )

    if city_input.upper() not in available_cities:

        print(
            f"\n❌ City '{city_input}' "
            "was not found in the dataset."
        )

        print(
            "\nAvailable cities:"
        )

        for available_city in sorted(
            available_cities
        ):

            print(
                f"  - {available_city}"
            )

        return

    # =================================
    # Get actual city name
    # =================================

    city = (
        daily_df.loc[
            daily_df["CITY"]
            .astype(str)
            .str.strip()
            .str.upper()
            == city_input.upper(),
            "CITY"
        ]
        .iloc[0]
    )

    # =================================
    # 6. Prepare historical city data
    # =================================

    print(
        f"\n[3/7] Preparing historical "
        f"data for {city}..."
    )

    historical_city_df = (
        daily_df[
            daily_df["CITY"]
            .astype(str)
            .str.strip()
            .str.upper()
            == city.upper()
        ]
        .dropna(
            subset=[
                "DATE",
                "TEMPERATURE"
            ]
        )
        .sort_values("DATE")
        .reset_index(drop=True)
    )

    if historical_city_df.empty:

        print(
            f"\n❌ No historical data "
            f"found for {city}."
        )

        return

    print(
        f"✓ Historical records: "
        f"{len(historical_city_df):,}"
    )

    # =================================
    # Find last historical date
    # =================================

    last_date = (
        historical_city_df["DATE"]
        .max()
    )

    print(
        f"✓ Last historical date: "
        f"{last_date.date()}"
    )

    # =================================
    # Check requested date
    # =================================

    if prediction_date <= last_date:

        print(
            "\n⚠️ The requested date is "
            "already available in historical data."
        )

        existing_record = (
            historical_city_df[
                historical_city_df["DATE"]
                == prediction_date
            ]
        )

        if not existing_record.empty:

            actual_temperature = (
                existing_record[
                    "TEMPERATURE"
                ]
                .iloc[0]
            )

            print(
                "\n========================================"
            )

            print(
                "       HISTORICAL WEATHER DATA"
            )

            print(
                "========================================"
            )

            print(
                f"City                  : {city}"
            )

            print(
                f"Date                  : "
                f"{prediction_date.date()}"
            )

            print(
                f"Actual Temperature    : "
                f"{float(actual_temperature):.2f} °C"
            )

            print(
                "========================================"
            )

            return

        else:

            print(
                "\n❌ Requested date is before "
                "the available historical range."
            )

            return

    # =================================
    # Calculate forecast days
    # =================================

    forecast_days = (
        prediction_date - last_date
    ).days

    print(
        f"\nDays to forecast: "
        f"{forecast_days}"
    )

    # =================================
    # 7. Train model
    # =================================

    print(
        f"\n[4/7] Training model "
        f"for {city}..."
    )

    result = train_model(
        daily_df,
        city=city
    )

    if result is None:

        print(
            f"\n❌ Model training failed "
            f"for {city}."
        )

        return

    (
        model,
        train_df,
        test_df
    ) = result

    print(
        "✓ Model training completed."
    )

    # =================================
    # 8. Evaluate model
    # =================================

    print(
        "\n[5/7] Evaluating model..."
    )

    results, metrics = evaluate_model(
        model,
        test_df
    )

    print(
        "✓ Model evaluation completed."
    )

    # =================================
    # Model metrics
    # =================================

    print(
        "\n---------- MODEL METRICS ----------"
    )

    if metrics is not None:

        if isinstance(metrics, dict):

            for metric, value in metrics.items():

                try:

                    print(
                        f"{metric:<15}: "
                        f"{float(value):.4f}"
                    )

                except (
                    ValueError,
                    TypeError
                ):

                    print(
                        f"{metric:<15}: "
                        f"{value}"
                    )

        else:

            print(metrics)

    # =================================
    # 9. Generate forecast
    # =================================

    print(
        "\n[6/7] Generating forecast..."
    )

    print(
        f"Forecasting from "
        f"{last_date.date()} "
        f"to "
        f"{prediction_date.date()}..."
    )

    forecast = forecast_future(
        model=model,

        historical_df=
            historical_city_df[
                [
                    "DATE",
                    "TEMPERATURE"
                ]
            ],

        target_date=prediction_date
    )

    if forecast is None or forecast.empty:

        print(
            "\n❌ Forecast generation failed."
        )

        return

    # =================================
    # Make sure forecast date is datetime
    # =================================

    if "DATE" in forecast.columns:

        forecast["DATE"] = pd.to_datetime(
            forecast["DATE"]
        ).dt.normalize()

    # =================================
    # Find prediction column
    # =================================

    prediction_column = None

    possible_columns = [
        "PREDICTED_TEMPERATURE",
        "PREDICTION",
        "PREDICTED_TEMP",
        "FORECAST_TEMPERATURE",
        "FORECAST",
        "PREDICTED"
    ]

    for column in possible_columns:

        if column in forecast.columns:

            prediction_column = column

            break

    if prediction_column is None:

        print(
            "\n❌ Prediction column not found."
        )

        print(
            "Available columns:"
        )

        print(
            list(forecast.columns)
        )

        return

    # =================================
    # Find requested date prediction
    # =================================

    requested_prediction = (
        forecast[
            forecast["DATE"]
            == prediction_date
        ]
    )

    if requested_prediction.empty:

        print(
            "\n❌ Requested prediction date "
            "was not generated."
        )

        print(
            "\nGenerated forecast:"
        )

        print(
            forecast.to_string(
                index=False
            )
        )

        return

    predicted_temperature = (
        requested_prediction[
            prediction_column
        ]
        .iloc[0]
    )

    try:

        predicted_temperature = float(
            predicted_temperature
        )

    except (
        ValueError,
        TypeError
    ):

        print(
            "\n❌ Invalid predicted "
            "temperature value."
        )

        return

    # =================================
    # Save forecast
    # =================================

    print(
        "\n[7/7] Saving forecast..."
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    forecast.to_csv(
        PREDICTION_OUTPUT,
        index=False
    )

    print(
        "✓ Forecast saved successfully."
    )

    # =================================
    # FINAL WEATHER PREDICTION
    # =================================

    print(
        "\n\n========================================"
    )

    print(
        "          WEATHER PREDICTION"
    )

    print(
        "========================================"
    )

    print(
        f"City                  : {city}"
    )

    print(
        f"Prediction Date       : "
        f"{prediction_date.date()}"
    )

    print(
        f"Predicted Temperature : "
        f"{predicted_temperature:.2f} °C"
    )

    print(
        "========================================"
    )

    # =================================
    # Forecast information
    # =================================

    print(
        "\n===== FORECAST INFORMATION ====="
    )

    print(
        f"Last Historical Date : "
        f"{last_date.date()}"
    )

    print(
        f"Forecast Days        : "
        f"{forecast_days}"
    )

    print(
        f"Prediction File      : "
        f"{PREDICTION_OUTPUT}"
    )

    # =================================
    # Requested prediction
    # =================================

    print(
        "\n===== REQUESTED DATE PREDICTION ====="
    )

    print(
        requested_prediction.to_string(
            index=False
        )
    )

    # =================================
    # Model information
    # =================================

    print(
        "\n===== MODEL INFORMATION ====="
    )

    print(
        f"Model Path: "
        f"{MODEL_PATH}"
    )

    # =================================
    # Pipeline completed
    # =================================

    print(
        "\n========================================"
    )

    print(
        "     ✓ PIPELINE COMPLETED SUCCESSFULLY"
    )

    print(
        "========================================\n"
    )


if __name__ == "__main__":
    main()

# .\weather_ml_env\Scripts\Activate.ps1