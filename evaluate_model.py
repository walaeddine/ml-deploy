import sys
import os
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# Add root to python path to import config
sys.path.append(os.getcwd())

from config.fuel_config import MODEL_PATH, DEFAULT_N_VEHICLES, FEATURES, MIN_FUEL_DROP_THRESHOLD
from py_fuel.datasets.generator import generate_fleet_data
from py_fuel.utils.common import load_model
from py_fuel.preprocessing.features import preprocess_features


def evaluate():
    print("----------------------------------------------------------------")
    print("Evaluating Model against Synthetic Ground Truth (Hidden Labels)")
    print("----------------------------------------------------------------")
    
    # 1. Generate NEW data WITH labels (the generator returns 'is_anomaly' by default)
    # We use a separate seed or just new random call.
    print(f"Generating synthetic test set (50 vehicles, 2 years)...")
    df_test = generate_fleet_data(n_vehicles=50) # This has 'is_anomaly'
    
    print(f"Test Set Size: {len(df_test)} rows")
    
    # 2. Load Model
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Train first!")
        return
        
    print(f"Loading model from {MODEL_PATH}...")
    model = load_model(MODEL_PATH)
    
    # 3. Preprocess
    # This filters rows (removes first row per vehicle etc if logic requires, but our preprocess keeps logic aligned)
    # Important: preprocess_features calculates features.
    print("Preprocessing test data...")
    df_features = preprocess_features(df_test)
    
    # Isolation Forest Predict
    X = df_features[FEATURES] # Ensure consistent feature set
    
    # Fill N/As
    X = X.fillna(0)
    
    y_pred_iso = model.predict(X)
    # Convert -1 (Anomaly) to 1, 1 (Normal) to 0
    y_pred = [1 if x == -1 else 0 for x in y_pred_iso]
    
    # Apply Business Rule Filter
    # Ignore if fuel_delta > -5.0 (i.e. magnitude < 5%)
    # Using list comprehension or vector op. Using df index match assuming no reshuffle (X aligns with df_features)
    # df_features has 'fuel_delta'
    
    filtered_preds = []
    dropped_count = 0
    for i, pred in enumerate(y_pred):
        if pred == 1:
            fuel_delta = df_features.iloc[i]['fuel_delta']
            if fuel_delta > -MIN_FUEL_DROP_THRESHOLD:
                filtered_preds.append(0) # Revert to normal
                dropped_count += 1
            else:
                filtered_preds.append(1)
        else:
            filtered_preds.append(0)
            
    y_pred = filtered_preds
    print(f"Filtered {dropped_count} small-drop predictions as Normal (Threshold < {MIN_FUEL_DROP_THRESHOLD}%)")
    
    y_true = df_features['is_anomaly']
    
    # 4. Metrics
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly']))
    
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)
    print(f"\nCaught {cm[1,1]} out of {cm[1,1]+cm[1,0]} anomalies.")
    print(f"False Alarms: {cm[0,1]}")

if __name__ == "__main__":
    evaluate()
