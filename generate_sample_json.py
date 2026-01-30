import sys
import os
import datetime
import uuid
import json

# Add root to python path to import config
sys.path.append(os.getcwd())

from py_fuel.datasets.generator import generate_vehicle_data

def create_sample_json():
    print("Generating sample JSON data with anomalies...")
    
    # 1. Generate 1 week of data
    start_date = datetime.datetime(2024, 1, 1)
    end_date = start_date + datetime.timedelta(days=7)
    v_id = "test_vehicle_json"
    
    # Generate data (this includes random thefts based on probability)
    # We want to force a theft to be sure.
    # But generate_vehicle_data is probabilistic.
    # Let's generate and then manually inject if needed, or just trust the generator + manual tweak.
    
    # Actually, simplest is to use the generator and then ensure we have an anomaly.
    df = generate_vehicle_data(v_id, start_date, end_date)
    
    # Inject a CLEAR theft at the end if none exists
    last_row = df.iloc[-1]
    last_fuel = last_row['fuelLevel']
    last_time = last_row['messageTimestamp']
    
    # Add a theft event: 20L drop in 10 mins while parked
    new_time = last_time + datetime.timedelta(minutes=10)
    theft_row = {
        'vehicleId': v_id,
        'messageTimestamp': new_time,
        'odometer': last_row['odometer'],
        'fuelLevel': last_fuel - 20, # 20L drop
        'totalRuntime': last_row['totalRuntime'], # Engine off
        'is_anomaly': 1
    }
    
    # Append
    df_rows = df.to_dict('records')
    df_rows.append(theft_row)
    
    # Convert dates to string for JSON serialization
    for row in df_rows:
        if isinstance(row['messageTimestamp'], (datetime.date, datetime.datetime)):
            row['messageTimestamp'] = row['messageTimestamp'].isoformat()
            
    # Save to JSON
    output_path = "sample_telemetry.json"
    with open(output_path, "w") as f:
        json.dump(df_rows, f, indent=2)
        
    print(f"Sample data saved to {output_path}")

if __name__ == "__main__":
    create_sample_json()
