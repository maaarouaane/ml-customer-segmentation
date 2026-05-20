import streamlit as st
import numpy as np
import joblib

# Load model
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("🧠 Customer Segmentation App")

# Inputs
age = st.number_input("Age")
income = st.number_input("Income")
spending = st.number_input("Total Spending")
web_purchases = st.number_input("Web Purchases")
store_purchases = st.number_input("Store Purchases")
web_visits = st.number_input("Num Web Visits Month")  # ✅ MISSING BEFORE
recency = st.number_input("Recency")

# Predict button
if st.button("Predict Segment"):

    # IMPORTANT: must match training order EXACTLY
    features = np.array([[
        age,
        income,
        spending,
        web_purchases,
        store_purchases,
        web_visits,
        recency
    ]])

    features_scaled = scaler.transform(features)
    cluster = kmeans.predict(features_scaled)[0]

    st.success(f"Customer belongs to Cluster: {cluster}")

    # Interpretation
    if cluster == 1:
        st.write("💎 VIP Customer")
    elif cluster == 0:
        st.write("💰 Low-value active customer")
    elif cluster == 2:
        st.write("😴 At-risk customer")
    else:
        st.write("🔁 Loyal customer")