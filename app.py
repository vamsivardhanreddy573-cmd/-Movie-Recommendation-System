
import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# -----------------------------------
# LOAD MACHINE LEARNING MODEL
# -----------------------------------

MODEL_PATH = "models/best_house_price_model.pkl"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


model = load_model()

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}

h1 {
    color: #1f4e79;
}

h2 {
    color: #2874a6;
}

.stButton>button {
    background-color: #2874a6;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------

st.sidebar.title("🏠 House Price Prediction")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction", "Dashboard", "About"]
)

# -----------------------------------
# HOME PAGE
# -----------------------------------

if page == "Home":

    st.title("🏠 House Price Prediction System")

    st.subheader(
        "Predict house prices using Machine Learning"
    )

    st.write("""
    Welcome to the House Price Prediction application.

    This project uses machine learning algorithms
    to estimate house prices based on property features.
    """)

    st.image(
        "https://images.unsplash.com/photo-1564013799919-ab600027ffc6",
        use_container_width=True
    )

    st.markdown("### Project Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("📊 Data Analysis")

    with col2:
        st.info("🤖 Machine Learning")

    with col3:
        st.info("💰 Price Prediction")

# -----------------------------------
# PREDICTION PAGE
# -----------------------------------

elif page == "Prediction":

    st.title("🏡 Predict Your House Price")

    st.write(
        "Enter the house details below to estimate its price."
    )

    if model is None:

        st.error(
            "Model file not found! Please run day9.py first "
            "to generate models/best_house_price_model.pkl."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            overall_qual = st.slider(
                "Overall Quality",
                1, 10, 5
            )

            living_area = st.number_input(
                "Living Area (sq ft)",
                min_value=100,
                max_value=10000,
                value=1500
            )

            garage_cars = st.number_input(
                "Garage Capacity (Cars)",
                min_value=0,
                max_value=5,
                value=2
            )

            basement_area = st.number_input(
                "Basement Area (sq ft)",
                min_value=0,
                max_value=5000,
                value=800
            )