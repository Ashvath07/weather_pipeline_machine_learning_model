# 🌦️ Weather ML Data Pipeline

A complete **end-to-end Weather Data Engineering and Machine Learning pipeline** that collects weather data, processes and stores it in a **Snowflake Data Warehouse**, performs analytics, trains machine learning models, and generates future weather predictions.

The project follows a layered data architecture with **Bronze → Silver → Gold** data processing and integrates data engineering with machine learning.

---

## 🚀 Project Overview

This project is designed to simulate a real-world **Analytics Engineering + Data Engineering + Machine Learning workflow**.

The pipeline performs the following steps:

```text
Weather API
     │
     ▼
┌──────────────┐
│ Bronze Layer │
│ Raw Weather  │
│    Data      │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Silver Layer │
│ Cleaned &    │
│ Standardized │
│    Data      │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Gold Layer  │
│ Analytics-   │
│ Ready Data   │
└──────┬───────┘
       │
       ├──────────────► SQL Analytics
       │
       ▼
┌──────────────────┐
│ Machine Learning │
│     Pipeline     │
└────────┬─────────┘
         │
         ▼
   Future Weather
     Predictions
```

---

# 🎯 Objectives

* Collect weather data from an external weather API.
* Store raw weather data in the Bronze layer.
* Clean and transform weather data.
* Store standardized data in Snowflake Silver tables.
* Create Gold-layer analytical tables.
* Perform SQL-based weather analytics.
* Build machine learning models for weather forecasting.
* Generate future weather predictions.
* Create a reusable and modular data pipeline.
* Implement environment-based configuration using `.env`.

---

# 🛠️ Technologies Used

| Technology            | Purpose                         |
| --------------------- | ------------------------------- |
| 🐍 Python             | Data processing & ML            |
| 🐼 Pandas             | Data manipulation               |
| 🔢 NumPy              | Numerical operations            |
| 🤖 Scikit-learn       | Machine Learning                |
| ❄️ Snowflake          | Cloud Data Warehouse            |
| 🗄️ SQL               | Data transformation & analytics |
| 🌐 Weather API        | Weather data ingestion          |
| 📊 Power BI / Tableau | Data visualization              |
| 🐙 Git & GitHub       | Version control                 |
| 📓 Jupyter Notebook   | Exploration & experimentation   |

---

# 📁 Project Structure

```text
weather_ml/
│
├── config.py
├── load_data.py
├── preprocessing.py
├── train_model.py
├── evaluate_model.py
├── predict_future.py
├── run_pipeline.py
│
├── models/
│   └── ...
│
├── outputs/
│   └── ...
│
├── notebooks/
│   └── ...
│
├── sql/
│   ├── bronze.sql
│   ├── silver.sql
│   └── gold.sql
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

# 🔄 Data Pipeline

## 1. Data Ingestion

Weather information is collected from a weather API based on the selected city.

Example:

```text
City: Chennai
Country: India
Temperature: 31°C
Humidity: 75%
Wind Speed: 4.2 m/s
Weather: Clear
```

The raw data is stored before applying transformations.

---

## 2. Bronze Layer

The Bronze layer contains the **raw weather data** received from the source.

Typical information includes:

* City
* Country
* Latitude
* Longitude
* Temperature
* Feels Like
* Minimum Temperature
* Maximum Temperature
* Humidity
* Pressure
* Wind Speed
* Wind Direction
* Cloudiness
* Visibility
* Weather
* Description
* Ingestion Time
* Source

---

## 3. Silver Layer

The Silver layer contains cleaned and standardized weather data.

Example Snowflake table:

```sql
CREATE TABLE IF NOT EXISTS WEATHER_SILVER (
    CITY            VARCHAR(100),
    COUNTRY         VARCHAR(10),

    LATITUDE        FLOAT,
    LONGITUDE       FLOAT,

    TEMPERATURE     FLOAT,
    FEELS_LIKE      FLOAT,
    TEMP_MIN        FLOAT,
    TEMP_MAX        FLOAT,

    HUMIDITY        INTEGER,
    PRESSURE        FLOAT,

    WIND_SPEED      FLOAT,
    WIND_DIRECTION  FLOAT,

    CLOUDINESS      INTEGER,
    VISIBILITY      INTEGER,

    WEATHER         VARCHAR(100),
    DESCRIPTION     VARCHAR(255),

    INGESTION_TIME   TIMESTAMP,
    SOURCE           VARCHAR(255)
);
```

---

# 🥇 Gold Layer

The Gold layer contains **business-ready and analytics-ready datasets**.

Possible analytical metrics include:

* Average temperature by city
* Maximum temperature
* Minimum temperature
* Average humidity
* Average wind speed
* Weather condition distribution
* Temperature trends
* City-level weather ranking
* Forecast results

Example:

```sql
SELECT
    CITY,
    AVG(TEMPERATURE) AS AVG_TEMPERATURE,
    MAX(TEMPERATURE) AS MAX_TEMPERATURE,
    MIN(TEMPERATURE) AS MIN_TEMPERATURE,
    AVG(HUMIDITY) AS AVG_HUMIDITY
FROM WEATHER_SILVER
GROUP BY CITY;
```

---

# 🤖 Machine Learning Pipeline

The ML pipeline consists of several stages.

```text
Weather Data
     │
     ▼
Data Preprocessing
     │
     ▼
Feature Engineering
     │
     ▼
Train/Test Split
     │
     ▼
Model Training
     │
     ▼
Model Evaluation
     │
     ▼
Future Prediction
```

### Main ML Components

### `preprocessing.py`

Responsible for:

* Cleaning data
* Handling missing values
* Preparing features
* Preparing target variables
* Creating training datasets

### `train_model.py`

Responsible for:

* Training the machine learning model
* Saving the trained model
* Preparing model artifacts

### `evaluate_model.py`

Responsible for evaluating model performance using appropriate metrics.

Example metrics:

```text
MAE
RMSE
R² Score
```

### `predict_future.py`

Generates predictions for future dates.

Example:

```text
City: Chennai
Prediction Date: 2026-09-10

Predicted Temperature: XX °C
Predicted Humidity: XX %
Predicted Wind Speed: XX m/s
Predicted Weather: Clear
```

---

# ▶️ How to Run the Project

## 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/weather_ml.git
```

Move into the project:

```bash
cd weather_ml
```

---

## 2. Create Virtual Environment

Windows:

```powershell
python -m venv weather_ml_env
```

Activate it:

```powershell
weather_ml_env\Scripts\activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔐 Environment Variables

Create a `.env` file in the project root.

```env
WEATHER_API_KEY=your_api_key

SNOWFLAKE_USER=your_username
SNOWFLAKE_PASSWORD=your_password
SNOWFLAKE_ACCOUNT=your_account
SNOWFLAKE_WAREHOUSE=your_warehouse
SNOWFLAKE_DATABASE=your_database
SNOWFLAKE_SCHEMA=your_schema
```

⚠️ **Never commit ****`.env`**** to GitHub.**

The project uses `.gitignore` to prevent sensitive credentials from being uploaded.

For other developers, create:

```text
.env.example
```

Example:

```env
WEATHER_API_KEY=

SNOWFLAKE_USER=
SNOWFLAKE_PASSWORD=
SNOWFLAKE_ACCOUNT=
SNOWFLAKE_WAREHOUSE=
SNOWFLAKE_DATABASE=
SNOWFLAKE_SCHEMA=
```

---

# ▶️ Run the Pipeline

Run the complete pipeline using:

```bash
python run_pipeline.py
```

The pipeline will execute the different stages and generate the required outputs.

---

# 📊 SQL Analytics

The project also includes SQL queries for analyzing weather data.

Example:

```sql
WITH weather_pred AS (
    SELECT
        WEATHER,
        TEMPERATURE,
        CITY,
        ROW_NUMBER() OVER (
            PARTITION BY CITY
            ORDER BY TEMPERATURE DESC
        ) AS weather_rank
    FROM WEATHER_SILVER
)
SELECT
    TEMPERATURE,
    CITY,
    weather_rank
FROM weather_pred
WHERE WEATHER = 'Clear'
ORDER BY weather_rank ASC;
```

This query ranks weather observations by temperature for each city.

---

# 📈 Example Use Cases

The pipeline can be used for:

* 🌡️ Temperature forecasting
* 🌧️ Weather condition prediction
* 💧 Humidity analysis
* 💨 Wind analysis
* 🏙️ City-level weather comparison
* 📊 Weather dashboards
* 📈 Historical weather analytics
* 🤖 ML-based forecasting

---

# 🔒 Security

Sensitive files are excluded from Git using `.gitignore`.

```gitignore
.env
.env.*
```

Other excluded files include:

```text
__pycache__/
*.pyc
weather_ml_env/
venv/
models/*.pkl
outputs/*.csv
```

---

# 🧪 Future Improvements

Planned improvements include:

* [ ] Apache Airflow orchestration
* [ ] Docker containerization
* [ ] AWS cloud deployment
* [ ] Automated daily weather ingestion
* [ ] Data quality checks
* [ ] Incremental data loading
* [ ] Advanced feature engineering
* [ ] ML model comparison
* [ ] Model monitoring
* [ ] Power BI dashboard
* [ ] CI/CD using GitHub Actions
* [ ] Automated Snowflake data loading

---

# 🏗️ Architecture

```text
             ┌─────────────────┐
             │   Weather API   │
             └────────┬────────┘
                      │
                      ▼
             ┌─────────────────┐
             │ Python Ingestion│
             └────────┬────────┘
                      │
                      ▼
             ┌─────────────────┐
             │ Bronze Layer    │
             │ Raw Data        │
             └────────┬────────┘
                      │
                      ▼
             ┌─────────────────┐
             │ Silver Layer    │
             │ Clean Data      │
             └────────┬────────┘
                      │
                      ▼
             ┌─────────────────┐
             │ Gold Layer      │
             │ Analytics Data  │
             └───────┬─┬───────┘
                     │ │
             ┌───────┘ └────────┐
             ▼                  ▼
       ┌───────────┐      ┌─────────────┐
       │ SQL       │      │ ML Pipeline │
       │ Analytics │      │             │
       └─────┬─────┘      └──────┬──────┘
             │                    │
             ▼                    ▼
       ┌───────────┐      ┌─────────────┐
       │ Dashboard │      │ Predictions │
       └───────────┘      └─────────────┘
```

---

# 👨‍💻 Author

**Ashvath M**

Computer Science & Engineering

Interested in:

* Data Engineering
* Analytics Engineering
* Data Analytics
* Machine Learning
* Cloud Data Platforms

---

# ⭐ If You Like This Project

If you find this project useful, feel free to ⭐ star the repository and explore the code.
