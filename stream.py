import requests
import streamlit as st
import os


st.title("House Price Prediction")
st.write("Enter house details and click Predict.")

area = st.number_input("Area", min_value=100.0, value=1200.0, step=50.0)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)
age = st.number_input("Age", min_value=0, max_value=150, value=10, step=1)
location = st.selectbox("Location", ["City Center", "Suburb", "Rural"])
property_type = st.selectbox("Property Type", ["Apartment", "House", "Villa"])

if st.button("Predict"):
    payload = {
        "Area": area,
        "Bedrooms": int(bedrooms),
        "Bathrooms": int(bathrooms),
        "Age": int(age),
        "Location": location,
        "Property_Type": property_type,
    }

    try:
        api_url = os.getenv("API_URL", "http://127.0.0.1:8000")
        response = requests.post(f"{api_url}/predict", json=payload, timeout=10)
        if response.status_code == 200:
            predicted_price = response.json().get("predicted_price")
            st.success(f"Predicted price: {predicted_price:,.2f}")
        else:
            st.error(f"API error ({response.status_code}): {response.text}")
    except requests.RequestException as exc:
        st.error(f"Could not connect to FastAPI server: {exc}")