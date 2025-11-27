import streamlit as st
import pandas as pd
import joblib
import xgboost as xgb
import os
import numpy as np

MODEL_PATH = "tire_model.pkl"
DATA_PATH = "synthetic_tire_data.csv"

# Load or train model
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    else:
        # Train from scratch if no model exists
        df = pd.read_csv(DATA_PATH)
        
        # CORRECTION: Use lowercase 'anomaly' to match your dataset
        # Add feature engineering similar to your TireMonitoringSystem
        df['pressure_change'] = df['pressure'].diff().fillna(0)
        df['expected_pressure'] = (2.5 + 0.01 * (df['temperature'] - 20) +
                                  0.0005 * (df['load'] - 500) + 0.001 * df['speed'])
        df['pressure_deviation'] = df['pressure'] - df['expected_pressure']
        
        feature_columns = ['pressure', 'temperature', 'speed', 'load', 'tread_depth',
                         'pressure_change', 'pressure_deviation']
        
        X = df[feature_columns]
        y = df['anomaly']  # CORRECTION: lowercase to match dataset
        
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            max_depth=5,
            learning_rate=0.1,
            n_estimators=200,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        model.fit(X, y)
        
        # Save both model and feature list
        save_data = {
            'model': model,
            'features': feature_columns
        }
        joblib.dump(save_data, MODEL_PATH)
        return save_data

# Load the model
model_data = load_model()
model = model_data['model']
features = model_data['features']

# App title
st.title("🚗 Tire Anomaly Detection System")
st.subheader("Monitor tire health with ML prediction")

# Input fields - use names matching your dataset
col1, col2 = st.columns(2)

with col1:
    pressure = st.number_input("Pressure (bar)", 1.0, 4.0, 2.5, 0.1)
    temperature = st.number_input("Temperature (°C)", 0.0, 60.0, 25.0, 1.0)
    speed = st.number_input("Speed (km/h)", 0.0, 150.0, 60.0, 5.0)

with col2:
    load = st.number_input("Load (kg)", 100.0, 1000.0, 500.0, 50.0)
    tread_depth = st.number_input("Tread Depth (mm)", 1.0, 10.0, 5.0, 0.1)
    
    # Store previous pressure in session state for pressure_change calculation
    if 'prev_pressure' not in st.session_state:
        st.session_state.prev_pressure = pressure

# Predict
if st.button("Check for Anomaly"):
    # Calculate derived features
    pressure_change = pressure - st.session_state.prev_pressure
    expected_pressure = (2.5 + 0.01 * (temperature - 20) +
                      0.0005 * (load - 500) + 0.001 * speed)
    pressure_deviation = pressure - expected_pressure
    
    # Update prev_pressure for next run
    st.session_state.prev_pressure = pressure
    
    # Create input data with all required features
    input_data = pd.DataFrame([[pressure, temperature, speed, load, tread_depth, 
                               pressure_change, pressure_deviation]],
                              columns=features)
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    # Display results
    st.subheader("Analysis Results:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if prediction == 1:
            st.error("⚠️ ANOMALY DETECTED! Check your tire immediately.")
            
            # Determine warning level
            if probability > 0.8:
                st.error("Warning Level: CRITICAL")
            elif probability > 0.6:
                st.warning("Warning Level: HIGH")
            elif probability > 0.4:
                st.warning("Warning Level: MEDIUM")
            else:
                st.info("Warning Level: LOW")
        else:
            st.success("✅ Tire Status: Normal")
    
    with col2:
        st.metric("Anomaly Probability", f"{probability:.2%}")
        st.metric("Expected Pressure", f"{expected_pressure:.2f} bar")
        st.metric("Pressure Deviation", f"{pressure_deviation:.2f} bar")
        
    if abs(pressure_deviation) > 0.3:
        st.warning("ALERT: Pressure deviation exceeds normal range!")
    
    # Additional information
    st.subheader("Input Parameters")
    st.json({
        "pressure": float(pressure),
        "temperature": float(temperature),
        "speed": float(speed),
        "load": float(load),
        "tread_depth": float(tread_depth),
        "pressure_change": float(pressure_change),
        "pressure_deviation": float(pressure_deviation)
    })