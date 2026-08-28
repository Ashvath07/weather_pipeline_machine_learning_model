import pandas as pd

from config import SNOWFLAKE_TABLE
from snowflake_connection import get_connection


def load_weather_data():

    conn = get_connection()

    query = f"""
        SELECT *
        FROM {SNOWFLAKE_TABLE}
    """

    df = pd.read_sql(
        query,
        conn
    )

    # ==========================================
    # SHOW ACTUAL COLUMNS
    # ==========================================

    print("\n===== ACTUAL COLUMNS =====")

    print(df.columns.tolist())

    # ==========================================
    # CONVERT TIMESTAMP
    # ==========================================

    if "INGESTION_TIME" in df.columns:

        df["INGESTION_TIME"] = pd.to_datetime(
            df["INGESTION_TIME"],
            errors="coerce"
        )

    # ==========================================
    # CITY COUNTS
    # ==========================================

    print("\n===== CITY COUNTS =====")

    if "CITY" in df.columns:

        print(
            df["CITY"]
            .value_counts()
            .head(30)
        )

    # ==========================================
    # CHENNAI DATA
    # ==========================================

    if (
        "CITY" in df.columns
        and "INGESTION_TIME" in df.columns
    ):

        print("\n===== CHENNAI DATA =====")

        chennai = df[
            df["CITY"]
            .astype(str)
            .str.strip()
            .str.upper()
            == "CHENNAI"
        ].copy()

        print(
            "Chennai raw records:",
            len(chennai)
        )

        print(
            "Chennai date range:",
            chennai["INGESTION_TIME"].min(),
            "to",
            chennai["INGESTION_TIME"].max()
        )

        print(
            "Chennai unique days:",
            chennai["INGESTION_TIME"]
            .dt.date
            .nunique()
        )

    # ==========================================
    # CLOSE CONNECTION
    # ==========================================

    conn.close()

    print(
        f"\nLoaded {len(df):,} records "
        f"from Snowflake."
    )

    return df