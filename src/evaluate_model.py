import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from config import (
    CITY_NAME,
    TEST_OUTPUT,
    METRICS_OUTPUT
)

from train_model import FEATURES


def evaluate_model(
    model,
    test_df
):

    X_test = test_df[
        FEATURES
    ]

    y_test = test_df[
        "TEMPERATURE"
    ]

    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nMODEL PERFORMANCE")
    print("-------------------------")

    print(
        f"MAE  : {mae:.2f} °C"
    )

    print(
        f"RMSE : {rmse:.2f} °C"
    )

    print(
        f"R²   : {r2:.4f}"
    )

    results = test_df[
        ["DATE", "CITY", "TEMPERATURE"]
    ].copy()

    results[
        "PREDICTED_TEMPERATURE"
    ] = predictions

    results["ABS_ERROR"] = abs(
        results["TEMPERATURE"]
        -
        results["PREDICTED_TEMPERATURE"]
    )

    results.to_csv(
        TEST_OUTPUT,
        index=False
    )

    metrics = pd.DataFrame({
        "CITY": [CITY_NAME],
        "MAE": [mae],
        "RMSE": [rmse],
        "R2": [r2]
    })

    metrics.to_csv(
        METRICS_OUTPUT,
        index=False
    )

    return results, metrics