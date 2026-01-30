import sys
import os
import pandas as pd
import datetime
import uuid
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# Add root to python path to import config
sys.path.append(os.getcwd())

from config.fuel_config import MODEL_PATH, FEATURES, MIN_FUEL_DROP_THRESHOLD
from py_fuel.datasets.generator import generate_vehicle_data
from py_fuel.utils.common import load_model
from py_fuel.preprocessing.features import preprocess_features

def verify_multiple_runs(n_runs=10):
    print("----------------------------------------------------------------")
    print(f"Running {n_runs} Iterations of Short Duration Verification (approx 100 rows / 12h)")
    print("----------------------------------------------------------------")
    
    if not os.path.exists(MODEL_PATH):
        print("Model not found!")
        return
    model = load_model(MODEL_PATH)

    results = []

    for i in range(n_runs):
        print(f"\n--- Run {i+1}/{n_runs} ---")
        
        # 1. Generate Data (Short set ~ 100 rows)
        # 100 points * 7 mins = 700 mins = ~11.6 hours
        start_date = datetime.datetime(2024, 1, 1)
        end_date = start_date + datetime.timedelta(hours=12) 
        v_id = str(uuid.uuid4())
        
        df = generate_vehicle_data(v_id, start_date, end_date)
        print(f"Generated {len(df)} rows.")
        
        true_anomalies = df[df['is_anomaly'] == 1]
        n_thefts = len(true_anomalies)
        
        # 2. Preprocess
        df_features = preprocess_features(df)
        
        # 3. Predict
        if df_features.empty:
             print("Empty dataframe after preprocessing (segment too short).")
             caught = 0
             false_alarms = 0
        else:
            X = df_features[FEATURES].fillna(0)
            preds = model.predict(X)
            
            # 4. Filter
            filtered_preds = []
            for j, pred in enumerate(preds):
                if pred == -1:
                    fuel_delta = df_features.iloc[j]['fuel_delta']
                    if fuel_delta > -MIN_FUEL_DROP_THRESHOLD:
                        filtered_preds.append(0) 
                    else:
                        filtered_preds.append(1)
                else:
                    filtered_preds.append(0)
                    
            # 5. Metrics
            y_true = df_features['is_anomaly']
            y_pred = filtered_preds
            
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            
            caught = tp
            false_alarms = fp
        
        print(f"Vehicle: {v_id}")
        print(f"Thefts Injected: {n_thefts}")
        print(f"Thefts Caught:   {caught}")
        print(f"False Alarms:    {false_alarms}")
        
        results.append({
            'run': i+1,
            'thefts': n_thefts,
            'caught': caught,
            'false_alarms': false_alarms,
            'rows': len(df)
        })

    # Summary
    print("\n================================================================")
    print(f"SUMMARY ({n_runs} Runs)")
    print("================================================================")
    
    total_thefts = sum(r['thefts'] for r in results)
    total_caught = sum(r['caught'] for r in results)
    total_false_alarms = sum(r['false_alarms'] for r in results)
    avg_false_alarms = total_false_alarms / n_runs
    avg_rows = sum(r['rows'] for r in results) / n_runs
    
    # Calculate Recall
    if total_thefts > 0:
        recall = total_caught / total_thefts
    else:
        recall = 1.0 # default
        
    print(f"Avg Segment Size:      {avg_rows:.1f} rows")
    print(f"Total Thefts Injected: {total_thefts}")
    print(f"Total Thefts Caught:   {total_caught}")
    print(f"Global Recall:         {recall:.2%}")
    print(f"Total False Alarms:    {total_false_alarms}")
    print(f"Avg False Alarms/Run:  {avg_false_alarms:.1f}")

if __name__ == "__main__":
    verify_multiple_runs(10)
