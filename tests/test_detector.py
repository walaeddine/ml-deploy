import pytest
import sys
import os
import joblib

# Update path
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))

from train_detector import train
from detect_anomalies import detect
from config.fuel_config import MODEL_PATH, DATASET_PATH

TEST_MODEL_PATH = 'tests/test_model.joblib'
# Start from empty data file for test, or rely on build_dataset having run. 
# We can mock or just point to the generated one. 
# Let's generate a small one for testing.
from py_fuel.datasets.generator import generate_fleet_data

TEST_DATA_PATH = 'tests/test_data.csv'

@pytest.fixture(scope="module")
def setup_data_and_model():
    # 1. Generate Data
    df = generate_fleet_data(n_vehicles=5, points_per_vehicle=50) # Small
    df.to_csv(TEST_DATA_PATH, index=False)
    
    # 2. Train Model
    train(TEST_DATA_PATH, TEST_MODEL_PATH)
    
    yield TEST_MODEL_PATH
    
    # Cleanup
    if os.path.exists(TEST_MODEL_PATH):
        os.remove(TEST_MODEL_PATH)
    if os.path.exists(TEST_DATA_PATH):
        os.remove(TEST_DATA_PATH)

def test_model_artifact_created(setup_data_and_model):
    assert os.path.exists(setup_data_and_model)

def test_prediction_normal(setup_data_and_model):
    # Simulate normal driving
    # Delta fuel: -0.3L, Delta Time: 600s, Delta Odo: 1000m
    # Loss Rate per Hr = 0.3 / (600/3600) = 0.3 / 0.166 = 1.8 %/hr (High? Let's check logic)
    # 0.3L is 0.05% of 600L.
    # Logic in features.py: fuel_loss_rate_per_hr = -fuel_delta / ...
    
    # Let's use raw inputs
    # Normal: 10km, 10 min, 3L used (0.5%)
    pred, score = detect(setup_data_and_model,
        odo_current=20000, fuel_current=49.5, time_current=600,
        odo_prev=10000, fuel_prev=50.0, time_prev=0
    )
    assert pred == 0 # Normal

def test_prediction_anomaly(setup_data_and_model):
    # Simulate theft: 0km moved, 5% fuel lost in 10 mins
    # Loss Rate: 5% / (1/6 hrs) = 30%/hr -> Huge
    pred, score = detect(setup_data_and_model,
        odo_current=20000, fuel_current=45, time_current=600,
        odo_prev=20000, fuel_prev=50, time_prev=0
    )
    assert pred == 1 # Anomaly
