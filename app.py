import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from schemas import PredictionRequest, PredictionResponse
from py_fuel.utils.common import load_model
from py_fuel.preprocessing.features import preprocess_features
from config.fuel_config import MODEL_PATH, FEATURES, MIN_FUEL_DROP_THRESHOLD
import os

app = FastAPI(title="Fuel Theft Detection API")

# Load model (Global)
model = None
if os.path.exists(MODEL_PATH):
    print(f"Loading model from {MODEL_PATH}...")
    model = load_model(MODEL_PATH)
else:
    print(f"WARNING: Model not found at {MODEL_PATH}")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded on server. Please ensure model file exists.")

    # 1. Convert Input to DataFrame (2 rows: Previous, Current)
    # Inject dummy 'vehicleId' for preprocessing compatibility (it groups by vehicleId)
    DUMMY_ID = "inference_vid"
    
    data = [
        {
            "vehicleId": DUMMY_ID,
            "messageTimestamp": request.previous.messageTimestamp,
            "odometer": request.previous.odometer,
            "fuelLevel": request.previous.fuelLevel,
            "totalRuntime": request.previous.totalRuntime
        },
        {
            "vehicleId": DUMMY_ID,
            "messageTimestamp": request.current.messageTimestamp,
            "odometer": request.current.odometer,
            "fuelLevel": request.current.fuelLevel,
            "totalRuntime": request.current.totalRuntime
        }
    ]
    
    df = pd.DataFrame(data)
    
    # 2. Preprocess (Compute Deltas)
    # The preprocessing logic expects a dataframe with history to calculate diffs.
    try:
        df_feat = preprocess_features(df)
    except Exception as e:
         raise HTTPException(status_code=400, detail=f"Preprocessing error: {str(e)}")

    # 3. Handle Empty Result
    # preprocess_features filters out rows where time_delta <= 0 or (if enabled) fuel_delta > 0 (Refuels)
    if df_feat.empty:
        # This usually means it's a Refuel (Positive Delta) or a Duplicate Timestamp.
        # Both should be considered "Normal" for Theft Detection purposes.
        return PredictionResponse(
            is_anomaly=False,
            confidence=1.0, 
            features={},
            rule_triggered="Filtered (Refuel or Insufficient History)"
        )
        
    # 4. Predict
    # Only predict on the valid result row
    X = df_feat[FEATURES].fillna(0)
    
    # Decision Function gives a score (negative = anomaly, positive = normal) for base isolation forest
    # But sklearn implementation: 
    # decision_function: average anomaly score. 
    # predict: -1 (anomaly), 1 (normal)
    
    pred = model.predict(X)[0] # -1 or 1
    score = model.decision_function(X)[0] 
    
    is_anomaly = True if pred == -1 else False
    
    # 5. Apply Business Rule (Noise Filter)
    # MIN_FUEL_DROP_THRESHOLD from config
    rule_msg = None
    if is_anomaly:
        fuel_delta = df_feat.iloc[0]['fuel_delta']
        # Note: fuel_delta is negative for drops. 
        # If drop is -3, and threshold is 5. -3 > -5 is True.
        # So we Ignore.
        if fuel_delta > -MIN_FUEL_DROP_THRESHOLD:
            is_anomaly = False
            rule_msg = f"Suppressed: Drop {fuel_delta:.2f}% < Threshold {MIN_FUEL_DROP_THRESHOLD}%"
            
    # Prepare features to return for debug/logging
    feat_dict = X.iloc[0].to_dict()
    
    return PredictionResponse(
        is_anomaly=is_anomaly,
        confidence=float(score),
        features=feat_dict,
        rule_triggered=rule_msg
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
