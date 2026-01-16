import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load trained model and feature names
model = joblib.load("cricket_score_predictor.pkl")
feature_columns = joblib.load("feature_columns.pkl")  # Ensure input features match training

st.title("🏏 Cricket Score Predictor")

# Define teams and venues (these should match training data)
teams = ["Team A", "Team B", "Team C"]
venues = ["Stadium 1", "Stadium 2", "Stadium 3"]

# User Inputs
batting_team = st.selectbox("Batting Team", teams)  
bowling_team = st.selectbox("Bowling Team", teams)  
venue = st.selectbox("Match Venue", venues)
overs = st.number_input("Overs Completed", min_value=0.0, max_value=50.0, step=0.1)
runs = st.number_input("Total Runs Scored", min_value=0)
wickets = st.number_input("Wickets Lost", min_value=0, max_value=10)
last_5_overs_runs = st.number_input("Runs in Last 5 Overs", min_value=0)

if st.button("Predict Score"):
    # Create input DataFrame
    input_data = pd.DataFrame([{
        "overs": overs,
        "total_runs": runs,
        "wickets": wickets,
        "last_5_overs_runs": last_5_overs_runs,
        "run_rate": runs / max(overs, 1),  # Avoid division by zero
        "wicket_impact": wickets / max(overs, 1)
    }])

    # One-Hot Encoding for teams and venue
    for team in teams:
        input_data[f"batting_team_{team}"] = 1 if batting_team == team else 0
        input_data[f"bowling_team_{team}"] = 1 if bowling_team == team else 0

    for v in venues:
        input_data[f"venue_{v}"] = 1 if venue == v else 0

    # Ensure input matches training features
    for col in feature_columns:
        if col not in input_data:
            input_data[col] = 0  # Add missing features
    input_data = input_data[feature_columns]  # Ensure correct order

    # Prediction
    prediction = model.predict(input_data)[0]
    st.success(f"🏆 Predicted Score: {int(prediction)}")
