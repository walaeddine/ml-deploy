import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

# Add root to python path to import config
sys.path.append(os.getcwd())
from config.fuel_config import DATASET_PATH, MODEL_PATH, FEATURES, MIN_FUEL_DROP_THRESHOLD
from py_fuel.utils.common import load_model
from py_fuel.preprocessing.features import preprocess_features

st.set_page_config(page_title="Fuel Telemetry Dashboard", layout="wide")

@st.cache_resource
def load_trained_model():
    # Added print to force cache invalidation (Model was updated)
    print(f"Loading model from {MODEL_PATH}...")
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)
    return None

@st.cache_data
def load_data():
    if not os.path.exists(DATASET_PATH):
        st.error(f"Dataset not found at {DATASET_PATH}. Please run build_dataset.py.")
        return pd.DataFrame()
    return pd.read_csv(DATASET_PATH)

def predict_anomalies(df, model):
    if model is None:
        return df
    
    X = df[FEATURES].copy()
    X = X.fillna(0)
    
    preds = model.predict(X)
    
    df['model_pred'] = preds
    # Base Prediction
    df['is_predicted_anomaly'] = df['model_pred'].apply(lambda x: 1 if x == -1 else 0)
    
    # Apply Business Rule: Ignore anomalies if fuel drop is small (noise filtering)
    # We only care about anomalies where fuel_delta is significant NEGATIVE drop.
    # fuel_delta < -THRESHOLD
    mask_small_drop = df['fuel_delta'] > -MIN_FUEL_DROP_THRESHOLD
    df.loc[mask_small_drop, 'is_predicted_anomaly'] = 0
    
    return df

st.title("🚛 Fuel & Telemetry Analytics")

df_all = load_data()
model = load_trained_model()

if df_all.empty:
    st.stop()
    
if model is None:
    st.warning("Model not found. Please run train_detector.py to enable anomaly detection.")

def compute_deltas_and_features(df):
    df['messageTimestamp'] = pd.to_datetime(df['messageTimestamp'])
    df = df.sort_values(['vehicleId', 'messageTimestamp'])
    
    # Use groupby to calculate deltas independently for each vehicle
    df['odo_delta'] = df.groupby('vehicleId')['odometer'].diff().fillna(0)
    df['fuel_delta'] = df.groupby('vehicleId')['fuelLevel'].diff().fillna(0)
    df['time_delta'] = df.groupby('vehicleId')['messageTimestamp'].diff().dt.total_seconds().fillna(0)
    
    # Derived Feature for Model
    # fuel_loss_rate_per_hr = -fuel_delta / (time_delta_hours)
    # Avoid zero division
    df['fuel_loss_rate_per_hr'] = -df['fuel_delta'] / (df['time_delta'] / 3600 + 1e-6)
    
    df['is_moving'] = (df['odo_delta'] > 0.02).astype(int)
    
    runtime_delta = df.groupby('vehicleId')['totalRuntime'].diff().fillna(0)
    df['is_engine_on'] = (runtime_delta > 0).astype(int)
    
    df['is_idling'] = ((df['is_moving'] == 0) & (df['is_engine_on'] == 1)).astype(int)
    
    # Feature: Fuel Drop When Engine Off
    df['fuel_drop_engine_off'] = 0.0
    mask_off_drop = (df['is_engine_on'] == 0) & (df['fuel_delta'] < 0)
    df.loc[mask_off_drop, 'fuel_drop_engine_off'] = df.loc[mask_off_drop, 'fuel_delta']
    
    df['hour_of_day'] = df['messageTimestamp'].dt.hour

    
    # Just for visualization alias


    df['runtime_delta'] = df['time_delta'] 
    
    return df

def get_readable_score(raw_score):
    """
    Convert Isolation Forest score (approx -0.5 to 0.5) to a 0-100 Risk Score.
    Negative score = Anomaly = High Risk.
    """
    # Normalize: 0 -> 50, -0.2 -> 70, +0.2 -> 30
    risk = 50 - (raw_score * 100)
    return max(0, min(100, int(risk)))

def get_anomaly_reason(row):
    reasons = []
    if row['is_predicted_anomaly'] == 0:
        return "Normal"
    
    # Heuristics
    if row['fuel_drop_engine_off'] < -2:
        reasons.append("Fuel Drop while Parked (Possible Theft)")
    
    if row['fuel_loss_rate_per_hr'] > 15: # Threshold from experience
        reasons.append("Abnormal High Consumption")
        
    if not reasons:
        reasons.append("Statistical Outlier (Unusual Pattern)")
        
    return ", ".join(reasons)

def render_json_dashboard(model):
    st.header("📂 JSON Data Analysis")
    st.markdown("Upload a JSON file containing vehicle telemetry to detect anomalies.")
    
    uploaded_file = st.file_uploader("Upload JSON", type=['json'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_json(uploaded_file)
            st.success(f"Loaded {len(df)} records.")
            
            # Validation
            required_cols = ['vehicleId', 'messageTimestamp', 'odometer', 'fuelLevel', 'totalRuntime']
            if not all(col in df.columns for col in required_cols):
                st.error(f"Missing columns! Required: {required_cols}")
                return

            # Feature Engineering
            df = compute_deltas_and_features(df)
            
            # Predict
            df = predict_anomalies(df, model)
            
            # Scoring & Reasoning
            # Get raw scores
            X = df[FEATURES].fillna(0)
            df['raw_score'] = model.decision_function(X)
            df['risk_score'] = df['raw_score'].apply(get_readable_score)
            df['reason'] = df.apply(get_anomaly_reason, axis=1)
            
            # Display Anomalies
            anomalies = df[df['is_predicted_anomaly'] == 1].copy()
            
            st.subheader("🚨 Detected Anomalies")
            if not anomalies.empty:
                st.warning(f"Found {len(anomalies)} anomalies!")
                
                # Display table
                display_cols = ['messageTimestamp', 'fuelLevel', 'fuel_delta', 'fuel_loss_rate_per_hr', 'risk_score', 'reason']
                
                st.dataframe(
                    anomalies[display_cols],
                    column_config={
                        "risk_score": st.column_config.ProgressColumn(
                            "Risk Score",
                            help="Anomaly Confidence (0-100)",
                            format="%d",
                            min_value=0,
                            max_value=100,
                        ),
                        "fuel_loss_rate_per_hr": st.column_config.NumberColumn(
                            "Loss Rate (L/hr)",
                            format="%.2f m"
                        ),
                         "messageTimestamp": st.column_config.DatetimeColumn(
                            "Timestamp",
                            format="D MMM YYYY, h:mm a"
                        )
                    },
                    hide_index=True,
                    use_container_width=True
                )
                
            else:
                st.success("No anomalies detected. Data matches normal behavior.")
                
            # Visualization
            st.subheader("📊 Visualization")
            fig = px.line(df, x='messageTimestamp', y='fuelLevel', title='Fuel Level with Anomalies', markers=True)
            if not anomalies.empty:
                 fig.add_trace(go.Scatter(
                    x=anomalies['messageTimestamp'], y=anomalies['fuelLevel'],
                    mode='markers', name='Anomaly',
                    marker=dict(color='red', size=12, symbol='x')
                ))
            st.plotly_chart(fig, use_container_width=True)
            
            with st.expander("View Full Processed Data"):
                st.dataframe(df)
                
        except Exception as e:
            st.error(f"Error parsing JSON: {e}")

# Pre-compute deltas for entire fleet (vectorized, efficient)
# MODE SELECTOR
st.sidebar.title("Navigation")
mode = st.sidebar.radio("Mode", ["Fleet Dashboard", "JSON Analysis"])

if mode == "JSON Analysis":
    if model:
        render_json_dashboard(model)
    else:
        st.error("Model not loaded!")
    st.stop() # Stop execution here so we don't render the fleet dashboard

# --- FLEET DASHBOARD ---
df_all = compute_deltas_and_features(df_all)

# Selector
vehicle_ids = sorted(df_all['vehicleId'].unique())
selected_vehicle = st.selectbox("Select Vehicle", vehicle_ids, help="Type to search for a specific Vehicle ID")

# Filter Data
df_v = df_all[df_all['vehicleId'] == selected_vehicle].copy()
st.info(f"Analyzing Vehicle: {selected_vehicle}")

# Run Inference if model available
if model:
    df_v = predict_anomalies(df_v, model)
    num_anomalies = df_v['is_predicted_anomaly'].sum()
    st.metric("Detected Anomalies", f"{num_anomalies}", help="Points detected as anomalies by the Isolation Forest model")

# --- Time Series ---
st.subheader("Time Series Analysis")
st.markdown(f"**Vehicle:** `{selected_vehicle}` | **Data Points:** `{len(df_v)}`")

st.markdown("### Fuel Level")
fig = px.line(df_v, x='messageTimestamp', y='fuelLevel', color='vehicleId', title='Fuel Level (%)', height=400)
fig.update_traces(mode='lines+markers', connectgaps=True)

if model and 'is_predicted_anomaly' in df_v.columns:
    anomalies = df_v[df_v['is_predicted_anomaly'] == 1]
    if not anomalies.empty:
        fig.add_trace(go.Scatter(
            x=anomalies['messageTimestamp'],
            y=anomalies['fuelLevel'],
            mode='markers',
            name='Detected Anomaly',
            marker=dict(color='red', size=12, symbol='x-open', line=dict(width=2))
        ))

fig.update_layout(xaxis_title="Time", yaxis_title="Fuel (%)", xaxis_rangeslider_visible=True, showlegend=True)
st.plotly_chart(fig, use_container_width=True)

st.markdown("### Odometer")
fig = px.line(df_v, x='messageTimestamp', y='odometer', color='vehicleId', title='Odometer (km)', height=400)
fig.update_traces(mode='lines+markers', connectgaps=True)
fig.update_layout(xaxis_title="Time", yaxis_title="Odometer (km)", xaxis_rangeslider_visible=True, showlegend=True)
st.plotly_chart(fig, use_container_width=True)

st.markdown("### Total Runtime")
fig = px.line(df_v, x='messageTimestamp', y='totalRuntime', color='vehicleId', title='Runtime (s)', height=400)
fig.update_traces(mode='lines+markers', connectgaps=True)
fig.update_layout(xaxis_title="Time", yaxis_title="Runtime (s)", xaxis_rangeslider_visible=True, showlegend=True)
st.plotly_chart(fig, use_container_width=True)

# --- Deltas Over Time ---
st.markdown("---")
st.subheader("Deltas Over Time")

st.markdown("### Delta: Fuel Level")
fig = px.line(df_v, x='messageTimestamp', y='fuel_delta', color='vehicleId', title='Delta Fuel Level', height=400)
fig.update_traces(mode='lines+markers', connectgaps=True)

if model and 'is_predicted_anomaly' in df_v.columns:
    anomalies = df_v[df_v['is_predicted_anomaly'] == 1]
    if not anomalies.empty:
        fig.add_trace(go.Scatter(
            x=anomalies['messageTimestamp'],
            y=anomalies['fuel_delta'],
            mode='markers',
            name='Detected Anomaly',
            marker=dict(color='red', size=12, symbol='x-open', line=dict(width=2))
        ))

fig.update_layout(xaxis_rangeslider_visible=True, showlegend=True)
st.plotly_chart(fig, use_container_width=True)

st.markdown("### Delta: Odometer")
fig = px.line(df_v, x='messageTimestamp', y='odo_delta', color='vehicleId', title='Delta Odometer', height=400)
fig.update_traces(mode='lines+markers', connectgaps=True)
fig.update_layout(xaxis_rangeslider_visible=True, showlegend=True)
st.plotly_chart(fig, use_container_width=True)

st.markdown("### Delta: Runtime")
fig = px.line(df_v, x='messageTimestamp', y='runtime_delta', color='vehicleId', title='Delta Runtime', height=400)
fig.update_traces(mode='lines+markers', connectgaps=True)
fig.update_layout(xaxis_rangeslider_visible=True, showlegend=True)
st.plotly_chart(fig, use_container_width=True)

# --- Relationships ---
st.markdown("---")
st.subheader("Correlations & Relationships")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Fuel Delta vs Odometer Delta")
    # Convert anomaly to string for categorical coloring if used
    plot_df = df_v.copy()
    if 'is_predicted_anomaly' in plot_df.columns:
        plot_df['Anomaly Prediction'] = plot_df['is_predicted_anomaly'].map({0: 'Normal', 1: 'Anomaly'})
        color_col = 'Anomaly Prediction'
    else:
        color_col = 'vehicleId'
        
    st.plotly_chart(
        px.scatter(plot_df, x='odo_delta', y='fuel_delta', 
                   color=color_col,
                   title='Delta Fuel vs Delta Odometer',
                   hover_data=['messageTimestamp'], height=500,
                   color_discrete_map={'Normal': 'blue', 'Anomaly': 'red'}), 
        use_container_width=True
    )

    st.markdown("### Odometer vs Runtime (Trend)")
    st.plotly_chart(
        px.scatter(df_v, x='totalRuntime', y='odometer', 
                   color='vehicleId',
                   title='Odometer vs Total Runtime',
                   hover_data=['messageTimestamp'], height=500),
        use_container_width=True
    )

with col2:
    st.markdown("### Fuel Delta vs Runtime Delta")
    st.plotly_chart(
        px.scatter(df_v, x='runtime_delta', y='fuel_delta', 
                   color='vehicleId',
                   title='Delta Fuel vs Delta Runtime',
                   hover_data=['messageTimestamp'], height=500),
        use_container_width=True
    )
    
    st.markdown("### Fuel Loss Rate Distribution")
    # Fuel Loss Rate Distribution
    # Avoid div by zero
    df_v['loss_rate'] = -df_v['fuel_delta'] / (df_v['runtime_delta']/3600 + 1e-6)
    st.plotly_chart(
         px.histogram(df_v, x='loss_rate', color='vehicleId', title="Distribution of Fuel Loss Rate (%/hr)", nbins=50, height=500),
         use_container_width=True
    )
