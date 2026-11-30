import streamlit as st 
import pandas as pd 
import numpy as np 
import joblib 

decision_tree_regressor = joblib.load("decision_tree.pkl")
random_forest_regressor = joblib.load("random_forest.pkl")
gradient_boosting_regressor = joblib.load("gradient_boosting.pkl")
extra_trees_regressor = joblib.load("extra_trees.pkl")
scaler = joblib.load("scaler.pkl")

st.header("\U0001F333 SG Urban Greenery Predictor")
st.subheader("SINGAPORE URBAN ENVIRONMENTAL PREDICTION SYSTEM")
st.caption("Predict the estimated greenery coverage of a Singapore geographical area using a trained machine learning model.")

st.write("**01 - Environmental Input Features** ")
building_density = st.number_input("**Building Density (%)**")
population_density = st.number_input("**Population Density (people/km²)**")
distance_nearest_park = st.number_input("**Distance to Nearest Park (km)**")
num_of_parks = st.number_input("**Number of Parks**", value = 0)
nearby_park_area = st.number_input("**Nearby Park Area (km²)**")
road_density = st.number_input("**Road Density (km/km²)**")

st.write("**02 - Machine Learning Model** ")
model = st.radio("**Choose ONE model**", ["Decision Tree Regressor", 
                                          "Random Forest Regressor", 
                                          "Gradient Boosting Regressor", 
                                          "Extra Trees Regressor"])

submitted = st.button("**Predict Greenery Coverage**")

if submitted: 
    input_data = pd.DataFrame({"building_density_pct": [building_density], 
                               "population_density_per_km2": [population_density], 
                               "distance_nearest_park_km": [distance_nearest_park], 
                               "number_of_parks": [num_of_parks], 
                               "nearby_park_area_km2": [nearby_park_area], 
                               "road_density_km_per_km2": [road_density]})
    
    input_data_scaled = scaler.transform(input_data)
    
    if model == "Decision Tree Regressor":
        predicted_greenery_coverage = decision_tree_regressor.predict(input_data_scaled)
    elif model == "Random Forest Regressor":
        predicted_greenery_coverage = random_forest_regressor.predict(input_data_scaled)
    elif model == "Gradient Boosting Regressor":
        predicted_greenery_coverage = gradient_boosting_regressor.predict(input_data_scaled)
    elif model == "Extra Trees Regressor":
        predicted_greenery_coverage = extra_trees_regressor.predict(input_data_scaled)
        
    st.write("**03 - Prediction Result**")
    st.metric(label = "PREDICTED GREENERY COVERAGE", value = "{:.2f}%".format(float(predicted_greenery_coverage[0])))
