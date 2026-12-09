
import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="California Housing AI Predictor",
    page_icon="🏠",
    layout="wide"
)
cities = {
    "Los Angeles": {
        "Downtown": (34.0407, -118.2468),
        "Hollywood": (34.0928, -118.3287),
        "Santa Monica": (34.0195, -118.4912)
    },

    "San Francisco": {
        "Downtown": (37.7890, -122.4010),
        "Richmond": (37.7800, -122.4660),
        "Sunset": (37.7530, -122.4940)
    },

    "San Diego": {
        "Downtown": (32.7157, -117.1611),
        "La Jolla": (32.8328, -117.2713),
        "North Park": (32.7473, -117.1300)
    },

    "Sacramento": {
        "Downtown": (38.5816, -121.4944),
        "Midtown": (38.5730, -121.4870),
        "Natomas": (38.6350, -121.5080)
    },

    "San Jose": {
        "Downtown": (37.3382, -121.8863),
        "Willow Glen": (37.3000, -121.9000),
        "Almaden": (37.2310, -121.8840)
    }
}
# Custom design
st.markdown("""
<style>
.stApp {
    background-color: #000000;
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.stTextInput input {
    background-color: #222222 !important;
    color: white !important;
    border: 1px solid #555555;
}

.stButton > button,
.stButton > button:focus,
.stButton > button:active {
    background: #2563eb !important;
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: 2px solid #2563eb !important;
    opacity: 1 !important;
}

.stButton > button p {
    color: #ffffff !important;
}

.stButton > button:hover {
    background: #1d4ed8 !important;
    color: #ffffff !important;
    border-color: #1d4ed8 !important;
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
city = st.selectbox(
    "Choose City",
    list(cities.keys())
)

neighborhood = st.selectbox(
    "Choose Neighborhood",
    list(cities[city].keys())
)

latitude, longitude = cities[city][neighborhood]
with st.form("house_form"):

    col1, col2 = st.columns(2)

    with col1:
        med_inc_input = st.text_input(
         "Median Income ($)",
          value="10k",
          placeholder="Example: 30k"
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
        
    submit = st.form_submit_button("Predict House Price")

# Prediction
if submit:
    income_value = med_inc_input.lower().replace("k", "").strip()
    med_inc = float(income_value) / 10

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

