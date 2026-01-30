import numpy as np
import pandas as pd
import uuid
import datetime
import random

import numpy as np
import pandas as pd
import uuid
import datetime
import random

def generate_vehicle_data(vehicle_id, start_date, end_date):
    """
    Generates realistic telemetry for a 40-ton truck using 'Daily Operating Shifts'.
    """
    data = []
    
    # 1. Vehicle Config
    fuel_capacity = 600 # Liters
    fuel_level = random.uniform(30, 95)
    
    # Consumption Specs (Heavy Truck)
    # Driving: ~30-40 L/100km (0.3 - 0.4 L/km)
    # Idling: ~2-4 L/hour
    
    avg_highway_consumption_l_km = 0.33 
    avg_idling_consumption_l_hr = 3.0
    
    # Is this vehicle prone to theft? (50% chance)
    is_theft_prone = random.random() < 0.5
    # Theft target: ~3-4 times in 6 months (~180 days). Rate ~ 3.5/180 = 0.02 per day.
    theft_daily_prob = 0.02 if is_theft_prone else 0.0
    
    # Odometer/Runtime Init
    is_new = random.random() < 0.2
    if is_new:
        odometer = random.uniform(0, 5000)
        runtime = random.uniform(0, 200 * 3600)
    else:
        odometer = random.uniform(50000, 800000 * 1000)
        runtime = odometer / random.uniform(40, 70) * 3600 
        
    current_date = start_date
    
    while current_date < end_date:
        # 2. Daily Schedule
        # 60% chance of working today (Drivers possess days off)
        # Actually trucks work hard. 6 days a week.
        if current_date.weekday() == 6: # Sunday off
             current_date += datetime.timedelta(days=1)
             continue
             
        # Shift hours
        op_hours = random.uniform(7, 11)
        start_hour = random.uniform(5, 8)
        
        shift_start = current_date + datetime.timedelta(hours=start_hour)
        shift_end = shift_start + datetime.timedelta(hours=op_hours)
        
        # 3. Overnight Theft Logic (Occurs BEFORE shift start, i.e. discovered at start)
        # Check if theft happens 'last night'
        did_theft_occur = False
        if random.random() < theft_daily_prob:
             # Significant drop: 15% to 40% of tank
             drop_liters = random.uniform(80, 200) 
             if fuel_level - (drop_liters/fuel_capacity)*100 > 5:
                 # Apply theft
                 fuel_level -= (drop_liters/fuel_capacity)*100
                 did_theft_occur = True
                 # We mark the FIRST point of the day as anomaly to catch the 'overnight drop'
        
        # 4. Generate Shift Points
        current_time = shift_start
        first_point_of_day = True
        
        while current_time < shift_end:
            # Timestamp Generation
            # Normal: 7 mins (+- 3 mins)
            # Anomaly: Small lag (rarely large)
            
            is_time_lag = random.random() < 0.05
            if is_time_lag:
                 gap = random.uniform(600, 3600) # 10m to 1h delay
            else:
                 gap = np.random.normal(7*60, 2*60)
                 gap = max(60, gap)
            
            current_time += datetime.timedelta(seconds=gap)
            if current_time > shift_end: break
            
            # Activity State
            # 70% Driving, 20% Idling, 10% Short Stop (Engine Off? or Idling?)
            # Let's say 10% Stopped (Engine Off), 20% Idle (Engine On, 0 speed)
            
            activity_roll = random.random()
            
            dist_delta = 0
            runtime_delta = 0
            consumption_liters = 0
            
            if activity_roll < 0.7: # Driving
                # Speed 40-90 km/h
                speed_kmh = random.uniform(40, 90)
                dist_delta = (speed_kmh * 1000) * (gap / 3600)
                runtime_delta = gap
                
                # Consumption (with Topography noise)
                # Heavy load / Uphill -> +20%, Downhill -> -20%
                topo_factor = random.uniform(0.8, 1.3)
                consumption_liters = (dist_delta/1000) * avg_highway_consumption_l_km * topo_factor
                
            elif activity_roll < 0.9: # Idling
                # 0 distance, Engine On
                runtime_delta = gap
                consumption_liters = (gap/3600) * avg_idling_consumption_l_hr * random.uniform(0.9, 1.1)
                
            else: # Stopped (Break)
                # Engine Off
                pass
            
            # Apply Updates
            odometer += dist_delta
            runtime += runtime_delta
            
            fuel_drop_pct = (consumption_liters / fuel_capacity) * 100
            fuel_level -= fuel_drop_pct
            
            # 5. Refuel Logic
            # If low, chance to refuel. Or random refuel during day.
            if fuel_level < 15 or (random.random() < 0.02 and fuel_level < 60):
                # Refuel to full
                fuel_level = random.uniform(90, 100)
                # No consumption this step (or negligible)
            
            # 6. Anomaly Labeling
            label = 0
            # If we had overnight theft, flag the FIRST point where we see the lower fuel
            if first_point_of_day and did_theft_occur:
                label = 1
                first_point_of_day = False # Reset
            
            # Stationary Theft (Rare: 10% of thefts happen during the day break)
            # If stopped and Theft Prone -> small chance
            if activity_roll >= 0.9 and is_theft_prone and random.random() < 0.001:
                 steal_amount = random.uniform(30, 80) # Smaller theft during day
                 if fuel_level - (steal_amount/fuel_capacity)*100 > 0:
                     fuel_level -= (steal_amount/fuel_capacity)*100
                     label = 1
            
            # Clip
            fuel_level = max(0, min(100, fuel_level))
            
            data.append({
                'vehicleId': vehicle_id,
                'messageTimestamp': current_time,
                'odometer': round(odometer, 2),
                'fuelLevel': round(fuel_level, 2),
                'totalRuntime': round(runtime, 2),
                'is_anomaly': label
            })
            
            if first_point_of_day: first_point_of_day = False # Just in case
            
        current_date += datetime.timedelta(days=1)
        
    return pd.DataFrame(data)
            
    return pd.DataFrame(data)

def generate_fleet_data(n_vehicles=50, points_per_vehicle=None):
    start_date = datetime.datetime(2024, 1, 1)
    end_date = datetime.datetime(2025, 12, 31)
    
    print(f"Generating data from {start_date} to {end_date} for {n_vehicles} vehicles...")
    
    all_data = []
    for i in range(n_vehicles):
        v_id = str(uuid.uuid4())
        print(f"Generating vehicle {i+1}/{n_vehicles}...")
        df = generate_vehicle_data(v_id, start_date, end_date)
        all_data.append(df)
    
    return pd.concat(all_data, ignore_index=True)
