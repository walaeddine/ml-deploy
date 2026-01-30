import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
MODEL_PATH = os.path.join(OUTPUT_DIR, 'isolation_forest.joblib')
DATASET_PATH = os.path.join(DATA_DIR, 'fleet_telemetry.csv')

# Data Generation Constants
DEFAULT_N_VEHICLES = 50
DEFAULT_POINTS_PER_VEHICLE = 200
ANOMALY_RATE = 0.05
FUEL_CAPACITY = 600
MIN_FUEL_DROP_THRESHOLD = 5.0 # Ignore drops smaller than 5% (filters out normal driving noise)

# Feature Engineering
FEATURES = ['odo_delta', 'fuel_delta', 'time_delta', 'fuel_loss_rate_per_hr', 'is_moving', 'is_engine_on', 'hour_of_day', 'fuel_drop_engine_off', 'is_idling']



# Model Hyperparameters
ISOLATION_FOREST_CONTAMINATION = 0.05 # Reverted to 5% to prioritization Recall (100% detection)
ISOLATION_FOREST_ESTIMATORS = 100
ISOLATION_FOREST_RANDOM_STATE = 42
