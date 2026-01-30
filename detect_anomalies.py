import sys
import os
import argparse
import pandas as pd
from py_fuel.utils.common import load_model
from py_fuel.preprocessing.features import compute_single_row_features
from config.fuel_config import MODEL_PATH
from py_fuel.models.isolation_forest import FuelAnomalyDetector

# Helper to wrap the loaded raw sklearn model back into our class if needed,
# or just use the raw model if we only saved the sklearn object.
# In train_detector.py, we did: save_model(model.model, output_path)
# So we are loading the raw sklearn model.

def detect(model_path, odo_current, fuel_current, time_current, 
            odo_prev, fuel_prev, time_prev):
    
    sklearn_model = load_model(model_path)
    
    # Calculate Deltas
    odo_delta = odo_current - odo_prev
    fuel_delta = fuel_current - fuel_prev
    time_delta = time_current - time_prev
    
    features = compute_single_row_features(odo_delta, fuel_delta, time_delta)
    
    # Sklearn Isolation Forest predict: 1=normal, -1=anomaly
    raw_pred = sklearn_model.predict(features)[0]
    is_anomaly = 1 if raw_pred == -1 else 0
    
    score = sklearn_model.decision_function(features)[0]
    
    return is_anomaly, score

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=MODEL_PATH)
    # Current
    parser.add_argument('--odo', type=float, required=True)
    parser.add_argument('--fuel', type=float, required=True)
    parser.add_argument('--time', type=float, required=True) # Epoch seconds
    # Previous
    parser.add_argument('--prev_odo', type=float, required=True)
    parser.add_argument('--prev_fuel', type=float, required=True)
    parser.add_argument('--prev_time', type=float, required=True)
    
    args = parser.parse_args()
    
    is_anomaly, score = detect(
        args.model, 
        args.odo, args.fuel, args.time,
        args.prev_odo, args.prev_fuel, args.prev_time
    )
    
    label = "ANOMALY" if is_anomaly else "Normal"
    print(f"Result: {label} (Score: {score:.4f})")
