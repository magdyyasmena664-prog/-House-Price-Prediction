
import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="California Housing AI Predictor",
    page_icon="🏠",
    layout="wide"
)
locations = {
    "Los Angeles": (34.05, -118.24),
    "San Francisco": (37.77, -122.42),
    "San Diego": (32.72, -117.16),
    "Sacramento": (38.58, -121.49),
    "San Jose": (37.33, -121.89),
    "Fresno": (36.74, -119.78),
    "Oakland": (37.80, -122.27),
    "Bakersfield": (35.37, -119.02)
}
# Custom design
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
h1 {
    color: #17365d;
}
.stButton button {
    background-color: #17365d;
    color: white;
    border-radius: 10px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)




# Load models and imputers
@st.cache_resource
def load_files():
    reg_model = joblib.load("best_regression.pkl")
    class_model = joblib.load("best_classification.pkl")
    reg_imputer = joblib.load("reg_imputer.pkl")
    class_imputer = joblib.load("class_imputer.pkl")

    return reg_model, class_model, reg_imputer, class_imputer


reg_model, class_model, reg_imputer, class_imputer = load_files()

# App title
st.title("🏠 California Housing AI Predictor")
st.write("Enter house information to predict its price and category.")

st.divider()

# Input features
st.subheader("🏡 Enter House Details")

with st.form("house_form"):

    col1, col2 = st.columns(2)

    with col1:
        med_inc = st.number_input(
            "Median Income",
            min_value=0.0,
            value=3.0,
            step=0.5

        )

        house_age = st.number_input(
            "House Age",
            min_value=0.0,
            value=20.0,
            step=1.0

        )

        ave_rooms = st.number_input(
            "Average Rooms",
            min_value=0.0,
            value=5.0,
             step=1.0

        )

        ave_bedrms = st.number_input(
            "Average Bedrooms",
            min_value=0.0,
            value=1.0,
            step=1.0

        )

    with col2:
        population = st.selectbox(
            "Population (People in Area)",
            [500, 1000, 1500, 2000, 2500, 3000, 4000, 5000]
        )

        ave_occup = st.selectbox(
            "Average Occupancy (People per Household)",
            [1, 2, 3, 4, 5, 6, 7, 8]
        )
        location = st.selectbox(
            "Choose Area",
            list(locations.keys())
        )

        latitude, longitude = locations[location]


    submit = st.form_submit_button("Predict House Price")

# Prediction
if submit:

    features = pd.DataFrame([[
        med_inc,
        house_age,
        ave_rooms,
        ave_bedrms,
        population,
        ave_occup,
        latitude,
        longitude
    ]], columns=[
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude"
    ])

    # Apply separate imputers
    reg_data = reg_imputer.transform(features)
    class_data = class_imputer.transform(features)

    # Make predictions
    predicted_price = reg_model.predict(reg_data)[0]
    predicted_category = class_model.predict(class_data)[0]

    # Convert price to dollars
    price_in_dollars = predicted_price * 100000

    st.divider()
    st.subheader("📊 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted House Price",
            f"${price_in_dollars:,.2f}"
        )

    with col2:
        st.metric(
            "Price Category",
            str(predicted_category)
        )

    st.success("Prediction completed successfully!")
