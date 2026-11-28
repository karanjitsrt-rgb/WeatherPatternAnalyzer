# ATMOS — Weather Pattern Analyzer

A college-ready Big Data project using **Apache Spark + Scala** to analyze historical weather observations.

## Features
- Historical daily weather data download from the Open-Meteo Archive API
- Spark DataFrames and Spark SQL aggregations
- Monthly temperature, precipitation and wind analytics
- Spark MLlib K-Means clustering to group weather patterns
- Statistical z-score anomaly flags for unusual temperature/rainfall observations
- Responsive glassmorphism dashboard built with HTML, CSS and Chart.js
- Static hosting using GitHub Pages

## Architecture

Open-Meteo Archive API → CSV → Apache Spark (Scala) → JSON → Static HTML dashboard

The dashboard is static; Spark runs in Colab to generate the JSON file. GitHub Pages does not execute Scala or Spark.

## Run in Google Colab
1. Open `notebooks/WeatherPatternAnalyzer_Colab.ipynb` in Google Colab.
2. Run all cells.
3. Change `CITY`, `LATITUDE`, `LONGITUDE`, `START_DATE` and `END_DATE` in the data-download cell if required.
4. The notebook downloads historical weather data, runs the Scala Spark job and generates `docs/data/weather_summary.json`.
5. Download the output ZIP and copy the generated `docs/data/weather_summary.json` into this repository's `docs/data/` folder. Keep `docs/index.html` unchanged.

The notebook installs Java 17 and Spark 3.5.1 (Scala 2.12 build).

## Run / publish the static dashboard
1. Push the repository to GitHub.
2. Open **Settings → Pages**.
3. Under Build and deployment, choose **Deploy from a branch**.
4. Select your main branch and the `/docs` folder.
5. Save. GitHub Pages will publish `docs/index.html`.

## Data fields
- `date`
- `temperature_2m_max` (°C)
- `temperature_2m_min` (°C)
- `precipitation_sum` (mm)
- `wind_speed_10m_max` (km/h)

## Important notes
- The included JSON is demo data so the dashboard has something to display immediately. Replace it with generated data from Colab before presenting results.
- K-Means cluster numbers are group identifiers, not ranked weather severity categories.
- Statistical anomalies are exploratory outliers, not official weather alerts.
- This project analyzes historical observations; it does not produce meteorological forecasts.
- Respect the dataset/API provider's terms and attribution requirements.

## Repository structure
```text
WeatherPatternAnalyzer/
├── notebooks/
│   └── WeatherPatternAnalyzer_Colab.ipynb
├── scala/
│   └── WeatherAnalyzer.scala
├── docs/
│   ├── index.html
│   └── data/
│       └── weather_summary.json
└── README.md
```
