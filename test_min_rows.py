import pandas as pd
import datetime
import os
import sys

# Add root to python path to import config
sys.path.append(os.getcwd())
from config.fuel_config import MODEL_PATH, FEATURES
from py_fuel.utils.common import load_model
from py_fuel.preprocessing.features import preprocess_features

def test_min_rows():
    print("Loading model...")
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Train first.")
        return
        
    model = load_model(MODEL_PATH)
    
    # Scenario: Sudden Theft Drop
    # Row 1: 90% Fuel (State A)
    # Row 2: 70% Fuel (State B) -> 20% Drop in 10 mins -> Theft!
    
    v_id = "test_vehicle_min_rows"
    t0 = datetime.datetime(2024, 1, 1, 10, 0, 0)
    t1 = datetime.datetime(2024, 1, 1, 10, 10, 0) # 10 mins later
    
    row1 = {
        'vehicleId': v_id,
        'messageTimestamp': t0,
        'odometer': 10000,
        'fuelLevel': 90.0,
        'totalRuntime': 1000
    }
    
    row2 = {
        'vehicleId': v_id,
        'messageTimestamp': t1,
        'odometer': 10000, # Stopped (0 distance)
        'fuelLevel': 70.0, # 20% drop!
        'totalRuntime': 1000 # Engine Off (0 runtime)
    }
    
    print("\n--- Test 1: Passing ONLY the 'Current' row (1 Row) ---")
    df_1 = pd.DataFrame([row2])
    print(f"Input Shape: {df_1.shape}")
    
    # Preprocess (Calculates deltas)
    # With 1 row, time_delta is 0, so it gets filtered out by preprocess_features
    df_feat_1 = preprocess_features(df_1)
    
    if df_feat_1.empty:
        print("Result: DataFrame is EMPTY. (Expected: First row is dropped as it has no history)")
    else:
        fuel_delta_1 = df_feat_1.iloc[0]['fuel_delta']
        print(f"Calculated Fuel Delta: {fuel_delta_1}") 
        # Predict
        pred_1 = model.predict(df_feat_1[FEATURES].fillna(0))[0]
        result_1 = "Anomaly" if pred_1 == -1 else "Normal"
        print(f"Prediction: {result_1}")
    
    print("\n--- Test 2: Passing Previous + Current (2 Rows) ---")
    df_2 = pd.DataFrame([row1, row2])
    print(f"Input Shape: {df_2.shape}")
    
    # Preprocess
    df_feat_2 = preprocess_features(df_2)
    
    # Results: 2 inputs -> 1 output
    if df_feat_2.empty:
         print("Error: DataFrame is empty even with 2 rows!")
    else:
        # Check Deltas (Row 2 corresponds to result Row 1/Index 0)
        fuel_delta_2 = df_feat_2.iloc[0]['fuel_delta']
        print(f"Calculated Fuel Delta (Input Row 2): {fuel_delta_2} (Expected -20.0)")
        
        # Predict on the single resulting row
        pred_2 = model.predict(df_feat_2[FEATURES].fillna(0))[0]
        result_2 = "Anomaly" if pred_2 == -1 else "Normal"
        print(f"Prediction: {result_2}")

if __name__ == "__main__":
    test_min_rows()
