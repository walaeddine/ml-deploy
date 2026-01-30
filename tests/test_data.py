import pytest
import sys
import os
import pandas as pd

# Update path to include root for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))

from py_fuel.datasets.generator import generate_vehicle_data, generate_fleet_data

def test_schema_columns():
    df = generate_vehicle_data("test-uuid")
    expected_cols = ['vehicleId', 'messageTimestamp', 'odometer', 'fuelLevel', 'totalRuntime', 'is_anomaly']
    for col in expected_cols:
        assert col in df.columns

def test_odometer_increases():
    df = generate_vehicle_data("test-uuid")
    # Odometer should be non-decreasing
    assert (df['odometer'].diff().dropna() >= 0).all()

def test_fleet_generation():
    df = generate_fleet_data(n_vehicles=2)
    assert df['vehicleId'].nunique() == 2
