# ----------------------------------------------------------
# STEP 1 : Import Libraries
# ----------------------------------------------------------

import streamlit as st

import joblib

# ----------------------------------------------------------
# STEP 2 : Load Model
# ----------------------------------------------------------

model = joblib.load("house_price_model.pkl")

# ----------------------------------------------------------
# STEP 3 : App Title
# ----------------------------------------------------------

st.title("🏠 House Price Prediction")

st.write("Enter House Details")

# ----------------------------------------------------------
# STEP 4 : User Inputs
# ----------------------------------------------------------

MedInc = st.number_input("Median Income")

HouseAge = st.number_input("House Age")

AveRooms = st.number_input("Average Rooms")

AveBedrms = st.number_input("Average Bedrooms")

Population = st.number_input("Population")

AveOccup = st.number_input("Average Occupancy")

Latitude = st.number_input("Latitude")

Longitude = st.number_input("Longitude")

# ----------------------------------------------------------
# STEP 5 : Prediction Button
# ----------------------------------------------------------

if st.button("Predict House Price"):

    new_house = [[

        MedInc,

        HouseAge,

        AveRooms,

        AveBedrms,

        Population,

        AveOccup,

        Latitude,

        Longitude

    ]]

    prediction = model.predict(new_house)

    st.success(

        f"Predicted House Price : {prediction[0]:.2f}"

    )