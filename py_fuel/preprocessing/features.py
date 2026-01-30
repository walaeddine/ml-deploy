import pandas as pd
import numpy as np

def preprocess_features(df):
    """
    Calculates deltas between telemetry points to create features.
    Assumes df has columns: 'vehicleId', 'messageTimestamp', 'odometer', 'fuelLevel'.
    Returns DataFrame with features ready for model input.
    """
    # Sort just in case
    df = df.sort_values(by=['vehicleId', 'messageTimestamp'])
    
    # Calculate Deltas
    df['odo_delta'] = df.groupby('vehicleId')['odometer'].diff().fillna(0)
    df['fuel_delta'] = df.groupby('vehicleId')['fuelLevel'].diff().fillna(0)
    
    # Ensure datetime
    if not pd.api.types.is_datetime64_any_dtype(df['messageTimestamp']):
        df['messageTimestamp'] = pd.to_datetime(df['messageTimestamp'])
        
    df['time_delta'] = df.groupby('vehicleId')['messageTimestamp'].diff().dt.total_seconds().fillna(0)
    
    # Feature: Fuel Loss Rate (% per hour)
    # Negative fuel_delta means fuel loss. We want rate of loss.
    # time_delta is in seconds.
    # Avoid division by zero
    df['fuel_loss_rate_per_hr'] = -df['fuel_delta'] / (df['time_delta'] / 3600 + 1e-6)
    
    # Feature: Is Moving
    # User definition: > 20 meters (0.02 km) is moving, else stationary.
    df['is_moving'] = (df['odo_delta'] > 0.02).astype(int)
    
    # Feature: Is Engine On
    # 1 if runtime changed, 0 otherwise
    # Wait, strict preprocessing:
    runtime_delta = df.groupby('vehicleId')['totalRuntime'].diff().fillna(0)
    df['is_engine_on'] = (runtime_delta > 0).astype(int)
    
    # Feature: Is Idling
    # User definition: Not moving AND Engine On (runtime increasing)
    df['is_idling'] = ((df['is_moving'] == 0) & (df['is_engine_on'] == 1)).astype(int)
    
    # Feature: Fuel Drop When Engine Off (Theft while parked)
    # If engine is OFF (runtime_delta == 0) and fuel drops (fuel_delta < 0), capture the amount.
    # Otherwise 0.
    # This creates a feature that is 0 for all normal cases, and negative specific to this anomaly type.
    df['fuel_drop_engine_off'] = np.where((df['is_engine_on'] == 0) & (df['fuel_delta'] < 0), df['fuel_delta'], 0)
    
    # Feature: Hour of Day (0-23)

    # Helpful for overnight theft detection
    df['hour_of_day'] = df['messageTimestamp'].dt.hour
    
    # (Optional) consumption_per... removed as requested/replaced by better state features
    
    # Filter Logic for Training:

    # 1. We start after the first point (where deltas are valid, i.e. not checking the first 0s)
    #    Actually fillna(0) handles start, but 0 delta might be boring. 
    # 2. Focus on Potential Drops: 
    #    Refuels (positive fuel_delta) are NOT anomalies of interest here.
    #    We check specifically for drops.
    #    However, IsolationForest needs to see "Normal" data too.
    #    Normal data: Moving with normal consumption, or Idling with normal consumption.
    #    Anomalies: High fuel loss rate.
    
    # Let's keep all rows where we have valid history (time_delta > 0)
    mask = (df['time_delta'] > 0)
    
    # Optional: Filter out Refuels?
    # If we train on refuels, they might look like anomalies (huge positive delta).
    # Usually we want to detect THEFT (negative delta). 
    # Let's filter out Refuels for training to avoid confusing the "Normal" profile 
    # if we only care about drops.
    # Or keep them if we want to separate refuels vs drops.
    # For this specific "Fuel Drop Anomaly", let's focus on non-refuel events.
    
    mask = mask & (df['fuel_delta'] <= 0) 
    
    cleaned_df = df[mask].copy()
    return cleaned_df

def compute_single_row_features(odo_delta, fuel_delta, time_delta):
    """
    Computes features for a single inference point.
    """
     # Feature: Fuel Loss Rate (% per hour)
    fuel_loss_rate_per_hr = -fuel_delta / (time_delta / 3600 + 1e-6)
    
    return pd.DataFrame({
        'odo_delta': [odo_delta],
        'fuel_delta': [fuel_delta],
        'time_delta': [time_delta],
        'fuel_loss_rate_per_hr': [fuel_loss_rate_per_hr]
    })
