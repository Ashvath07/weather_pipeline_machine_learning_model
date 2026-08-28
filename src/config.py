import os
from dotenv import load_dotenv

load_dotenv()

SNOWFLAKE_CONFIG = {
    "user": os.getenv("SNOWFLAKE_USER"),
    "password": os.getenv("SNOWFLAKE_PASSWORD"),
    "account": os.getenv("SNOWFLAKE_ACCOUNT"),
    "warehouse": os.getenv(
        "SNOWFLAKE_WAREHOUSE",
        "WEATHER_WH"
    ),
    "database": os.getenv(
        "SNOWFLAKE_DATABASE",
        "WEATHER_DB"
    ),
    "schema": os.getenv(
        "SNOWFLAKE_SCHEMA",
        "WEATHER_SCHEMA"
    )
}

SNOWFLAKE_TABLE = os.getenv(
    "SNOWFLAKE_TABLE",
    "WEATHER_SILVER"
)

CITY_NAME = "Chennai"

MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

MODEL_PATH = (
    f"{MODEL_DIR}/"
    f"{CITY_NAME.lower()}_temperature_model.pkl"
)

METADATA_PATH = (
    f"{MODEL_DIR}/"
    f"{CITY_NAME.lower()}_temperature_metadata.pkl"
)

PREDICTION_OUTPUT = (
    f"{OUTPUT_DIR}/future_forecast.csv"
)

TEST_OUTPUT = (
    f"{OUTPUT_DIR}/test_predictions.csv"
)

METRICS_OUTPUT = (
    f"{OUTPUT_DIR}/model_metrics.csv"
)