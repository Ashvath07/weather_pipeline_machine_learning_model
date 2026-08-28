import pandas as pd


def prepare_daily_data(df):

    df = df.copy()

    # --------------------------------
    # Standardize column names
    # --------------------------------

    df.columns = (
        df.columns
        .str.strip()
        .str.upper()
    )

    print("\n===== PREPROCESSING COLUMNS =====")
    print(df.columns.tolist())

    # --------------------------------
    # Required columns
    # --------------------------------

    required_columns = [
        "CITY",
        "INGESTION_TIME",
        "TEMPERATURE"
    ]

    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # --------------------------------
    # Convert timestamp
    # --------------------------------

    df["INGESTION_TIME"] = pd.to_datetime(
        df["INGESTION_TIME"],
        errors="coerce"
    )

    # --------------------------------
    # Convert temperature
    # --------------------------------

    df["TEMPERATURE"] = pd.to_numeric(
        df["TEMPERATURE"],
        errors="coerce"
    )

    # --------------------------------
    # Remove invalid records
    # --------------------------------

    df = df.dropna(
        subset=[
            "CITY",
            "INGESTION_TIME",
            "TEMPERATURE"
        ]
    )

    # --------------------------------
    # Clean city names
    # --------------------------------

    df["CITY"] = (
        df["CITY"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    # --------------------------------
    # Create date
    # --------------------------------

    df["DATE"] = (
        df["INGESTION_TIME"]
        .dt.floor("D")
    )

    # --------------------------------
    # Daily aggregation
    # --------------------------------

    daily_df = (
        df.groupby(
            ["CITY", "DATE"],
            as_index=False
        )
        .agg(
            TEMPERATURE=(
                "TEMPERATURE",
                "mean"
            )
        )
    )

    # --------------------------------
    # Sort
    # --------------------------------

    daily_df = (
        daily_df
        .sort_values(
            ["CITY", "DATE"]
        )
        .reset_index(drop=True)
    )

    # --------------------------------
    # Calendar features
    # --------------------------------

    daily_df["DAY_OF_YEAR"] = (
        daily_df["DATE"].dt.dayofyear
    )

    daily_df["MONTH"] = (
        daily_df["DATE"].dt.month
    )

    daily_df["DAY_OF_WEEK"] = (
        daily_df["DATE"].dt.dayofweek
    )

    # --------------------------------
    # Lag features
    # --------------------------------

    daily_df["TEMP_LAG_1"] = (
        daily_df
        .groupby("CITY")["TEMPERATURE"]
        .shift(1)
    )

    daily_df["TEMP_LAG_3"] = (
        daily_df
        .groupby("CITY")["TEMPERATURE"]
        .shift(3)
    )

    daily_df["TEMP_LAG_7"] = (
        daily_df
        .groupby("CITY")["TEMPERATURE"]
        .shift(7)
    )

    # --------------------------------
    # Rolling 3-day average
    # --------------------------------

    daily_df["TEMP_ROLLING_3"] = (
        daily_df
        .groupby("CITY")["TEMPERATURE"]
        .transform(
            lambda x:
            x.shift(1)
            .rolling(3)
            .mean()
        )
    )

    # --------------------------------
    # Remove unavailable features
    # --------------------------------

    daily_df = daily_df.dropna(
        subset=[
            "TEMP_LAG_1",
            "TEMP_LAG_3",
            "TEMP_LAG_7",
            "TEMP_ROLLING_3"
        ]
    )

    print(
        f"\nPrepared daily records: "
        f"{len(daily_df):,}"
    )

    return daily_df