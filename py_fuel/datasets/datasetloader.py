import pandas as pd
import os

def load_fleet_data(path):
    """Loads fleet data from CSV."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    
    return pd.read_csv(path)
