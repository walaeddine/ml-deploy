import sys
import os

# Ensure we can import from py-fuel
sys.path.append(os.getcwd())

from py_fuel.datasets.generator import generate_fleet_data
from config.fuel_config import DATASET_PATH, DEFAULT_N_VEHICLES, DEFAULT_POINTS_PER_VEHICLE

if __name__ == "__main__":
    print(f"Generating data for {DEFAULT_N_VEHICLES} vehicles...")
    df = generate_fleet_data(n_vehicles=DEFAULT_N_VEHICLES, points_per_vehicle=DEFAULT_POINTS_PER_VEHICLE)
    
    # User requested to remove is_anomaly from the data
    if 'is_anomaly' in df.columns:
        df = df.drop(columns=['is_anomaly'])
        
    os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)

    df.to_csv(DATASET_PATH, index=False)
    print(f"Dataset saved to {DATASET_PATH}")
