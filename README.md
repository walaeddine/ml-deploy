# 🚛 Fuel Theft Detection System

An enterprise-grade, unsupervised machine learning system designed to detect fuel theft anomalies in fleet telemetry data.

![Status](https://img.shields.io/badge/Status-Production%20Ready-green)
![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Docker](https://img.shields.io/badge/Docker-Supported-blue)

## 📌 Overview

This solution processes vehicle telemetry (Fuel Level, Odometer, Timestamp) to identify suspicious fuel drops. Unlike simple threshold-based rules, it uses an **Isolation Forest** model combined with smart feature engineering to distinguish between:
*   **True Theft**: Siphoning while parked, overnight draining, or high-intensity drops.
*   **Normal Consumption**: Driving, idling, and sensor noise.

## ✨ Features

*   **Unsupervised Learning**: No labeled data required. Detects anomalies based on deviation from "normal" fleet behavior.
*   **Real-Time API**: FastAPI-based inference service for streaming pipelines.
*   **Interactive Dashboard**: Streamlit app for visualizing vehicle history and anomalies.
*   **Context Aware**: Differentiates between moving consumption and stationary theft.
*   **Dockerized**: Production-ready container deployment.

## 🚀 Quick Start (Docker)

The easiest way to run the system is via Docker.

### 1. Build the Image
```bash
docker build -t fuel-api .
```

### 2. Run the API
```bash
docker run -p 8000:8000 fuel-api
```
The API is now live at `http://localhost:8000`.

## 📡 API Usage

**Endpoint:** `POST /predict`

The API is stateless. It requires the **Current** message and the **Previous** message to calculate the rate of change.

**Request Payload:**
```json
{
  "previous": {
    "messageTimestamp": "2024-01-01T10:00:00",
    "odometer": 10000,
    "fuelLevel": 90,
    "totalRuntime": 5000
  },
  "current": {
    "messageTimestamp": "2024-01-01T10:10:00",
    "odometer": 10000,
    "fuelLevel": 70,
    "totalRuntime": 5000
  }
}
```

**Response (Theft Detected):**
```json
{
  "is_anomaly": true,
  "confidence": -0.15,
  "features": {
    "fuel_loss_rate_per_hr": 120.0,
    "is_moving": 0
  }
}
```

## 📊 Analytics Dashboard

To explore the data and model performance visually:

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run Dashboard**:
    ```bash
    streamlit run dashboard.py
    ```
3.  **Access**: Open `http://localhost:8501` in your browser.

## 🧠 Model Details

*   **Algorithm**: [Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) (Outlier Detection).
*   **Key Features**:
    *   `fuel_loss_rate_per_hr`: The primary indicator.
    *   `fuel_drop_engine_off`: Explicitly captures drops when `totalRuntime` is unchanged.
    *   `is_moving` / `is_idling`: Contextual flags.
*   **Logic**:
    *   The model learns the distribution of "Normal" drops (driving consumption).
    *   Rare, high-intensity drops are flagged as outliers.
    *   A post-processing rule filters out negligible drops (noise < 5%).

## 📂 Project Structure

```
├── app.py                  # API Entrypoint (FastAPI)
├── config/                 # Configuration (Thresholds, Paths)
├── dashboard.py            # Streamlit Dashboard
├── Dockerfile              # Container Definition
├── py_fuel/                # Core Library
│   ├── models/             # ML Model Wrapper
│   ├── preprocessing/      # Feature Engineering
│   └── utils/              # Common Utilities
└── train_detector.py       # Training Script
```

## 🧪 Verification

The system has been verified against multiple scenarios:
*   ✅ **Fast Theft**: 20L drop in 3 minutes -> **Caught**.
*   ✅ **Slow Theft**: 20L drop over 10 hours (Overnight) -> **Caught**.
*   ✅ **Normal Use**: Driving consumption -> **Ignored**.
*   ✅ **Short Duration**: Works with as little as 2 data points (12-hour history not required for API).
