import sys
import os
import argparse
from sklearn.metrics import classification_report

# Ensure we can import from py-fuel
sys.path.append(os.getcwd())

from py_fuel.datasets.datasetloader import load_fleet_data
from py_fuel.preprocessing.features import preprocess_features
from py_fuel.models.isolation_forest import FuelAnomalyDetector
from py_fuel.utils.common import save_model
from config.fuel_config import (
    DATASET_PATH, MODEL_PATH, FEATURES,
    ISOLATION_FOREST_ESTIMATORS, ISOLATION_FOREST_CONTAMINATION, ISOLATION_FOREST_RANDOM_STATE
)

def train(data_path, output_path):
    print(f"Loading data from {data_path}...")
    try:
        raw_df = load_fleet_data(data_path)
    except FileNotFoundError:
        print("Dataset not found. Please run 'python build_dataset.py' first.")
        sys.exit(1)
        
    print("Preprocessing...")
    df = preprocess_features(raw_df)
    
    if df.empty:
        print("No valid data after preprocessing. Exiting.")
        sys.exit(1)
        
    X = df[FEATURES]
    
    print(f"Training Isolation Forest (n_estimators={ISOLATION_FOREST_ESTIMATORS})...")
    model = FuelAnomalyDetector(
        n_estimators=ISOLATION_FOREST_ESTIMATORS,
        contamination=ISOLATION_FOREST_CONTAMINATION,
        random_state=ISOLATION_FOREST_RANDOM_STATE
    )
    model.fit(X)
    
    # Evaluation (Only if labels exist)
    if 'is_anomaly' in raw_df.columns:
        print("Evaluating on training set (Labels found)...")
        # Note: preprocess_features filters rows, so we need to ensure alignment.
        # df is the filtered preprocessed dataframe.
        # But 'is_anomaly' should be in it if it was in raw_df? 
        # Wait, preprocess_features converts raw_df to features. 
        # Let's check if it preserved 'is_anomaly'.
        # Assuming preprocess_features copies all columns or we can re-fetch.
        
        # Let's inspect features.py ... it says "cleaned_df = df[mask].copy()".
        # So it preserves columns.
        if 'is_anomaly' in df.columns:
             y_true = df['is_anomaly']
             y_pred = model.predict(X)
             print(classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly']))
    else:
        print("No ground truth labels found. Skipping evaluation.")
    
    save_model(model.model, output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=DATASET_PATH)
    parser.add_argument('--output', type=str, default=MODEL_PATH)
    args = parser.parse_args()
    
    train(args.data, args.output)
