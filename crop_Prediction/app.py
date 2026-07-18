import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os
import requests
import joblib

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="Predictive Modeling for Agriculture",
    page_icon="🌾",
    layout="wide"
)

# -------------------------
# Load CSS
# -------------------------
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

local_css("style.css")

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv("Crop_recommendation.csv")

# -------------------------
# Load Model
# -------------------------
model = joblib.load("crop_model.pkl")
encoder = joblib.load("label_encoder.pkl")

# -------------------------
# Sidebar
# -------------------------
st.sidebar.title("🌾 Agriculture Prediction")

menu = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📂 Dataset",
        "📊 Visualizations",
        "🌱 Prediction",
        "📈 Model Accuracy",
        "ℹ️ About Project",
        "🌍 Weather"
    ]
)

if menu == "🏠 Home":

    st.title("🌾 Predictive Modeling for Agriculture")
    st.markdown("---")

    st.header("📌 Project Overview")

    st.write("""
Predictive Modeling for Agriculture is a Machine Learning application that recommends
the most suitable crop based on soil nutrients and weather conditions.

The system analyzes agricultural parameters and predicts the best crop to cultivate,
helping farmers make informed decisions and improve agricultural productivity.
""")

    st.markdown("---")

    st.header("🎯 Project Objective")

    st.write("""
• Predict the most suitable crop based on soil and weather conditions.

• Improve crop productivity using Machine Learning.

• Assist farmers in selecting the right crop.

• Support data-driven agricultural decision making.
""")

    st.markdown("---")

    st.header("📂 Dataset Information")

    st.write("""
**Dataset Name:** Crop Recommendation Dataset

**Total Records:** 2200

**Features Used:**
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- pH
- Rainfall

**Target Variable:** Crop Name
""")

    st.markdown("---")

    st.header("🤖 Machine Learning Algorithm")

    st.write("""
**Algorithm Used:** Random Forest Classifier

**Model Accuracy:** 99.32%
""")

    st.markdown("---")

    st.header("✨ Application Features")

    st.write("""
✅ Crop Prediction

✅ Dataset Preview

✅ Data Visualizations

✅ Model Accuracy

✅ Weather Information

✅ About Project
""")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset", "2200 Records")

    with col2:
        st.metric("Accuracy", "99.32%")

    with col3:
        st.metric("Algorithm", "Random Forest")

    st.markdown("---")

    st.success("🌱 Welcome to the Predictive Modeling for Agriculture System!")
# =====================================================
# DATASET PAGE
# =====================================================

elif menu == "📂 Dataset":

    st.title("📂 Dataset")

    st.markdown("### Upload Crop Recommendation Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        # Read Dataset
        df = pd.read_csv(uploaded_file)

        st.success("✅ Dataset Uploaded Successfully!")

        st.markdown("---")

        # Preview
        st.subheader("📄 Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("---")

        # Shape
        st.subheader("📏 Dataset Shape")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Rows", df.shape[0])

        with col2:
            st.metric("Columns", df.shape[1])

        st.markdown("---")

        # Columns
        st.subheader("📋 Column Names")
        st.write(df.columns.tolist())

        st.markdown("---")

        # Data Types
        st.subheader("📝 Dataset Information")

        info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str),
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(info, use_container_width=True)

        st.markdown("---")

        # Statistics
        st.subheader("📊 Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)

        st.markdown("---")

        # Missing Values
        st.subheader("❓ Missing Values")
        st.write(df.isnull().sum())

        st.markdown("---")

        # Duplicate Rows
        st.subheader("📑 Duplicate Records")
        st.write(df.duplicated().sum())

    else:

        st.info("⬆️ Please upload the Crop Recommendation CSV dataset to continue.")
# =====================================================
# VISUALIZATIONS PAGE
# =====================================================

elif menu == "📊 Visualizations":

    st.title("📊 Data Visualizations")

    st.markdown("---")

    # Crop Distribution
    st.subheader("🌱 Crop Distribution")

    fig, ax = plt.subplots(figsize=(10,8))
    sns.countplot(y="label", data=df, palette="viridis", ax=ax)
    ax.set_title("Crop Distribution")
    st.pyplot(fig)

    st.markdown("---")

    # Correlation Heatmap
    st.subheader("🔥 Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(8,6))

    sns.heatmap(
        df.drop("label", axis=1).corr(),
        annot=True,
        cmap="YlGnBu",
        linewidths=0.5,
        ax=ax
    )

    st.pyplot(fig)

    st.markdown("---")

    # Histogram
    st.subheader("📈 Histogram")

    feature = st.selectbox(
        "Select Feature",
        ["N","P","K","temperature","humidity","ph","rainfall"]
    )

    fig, ax = plt.subplots(figsize=(8,5))

    ax.hist(df[feature], bins=20, color="green", edgecolor="black")

    ax.set_xlabel(feature)
    ax.set_ylabel("Frequency")

    st.pyplot(fig)

    st.markdown("---")

    # Box Plot
    st.subheader("📦 Box Plot")

    feature_box = st.selectbox(
        "Choose Feature for Box Plot",
        ["N","P","K","temperature","humidity","ph","rainfall"],
        key="box"
    )

    fig, ax = plt.subplots(figsize=(8,5))

    sns.boxplot(
        y=df[feature_box],
        color="skyblue",
        ax=ax
    )

    st.pyplot(fig)

    st.markdown("---")

    # Scatter Plot
    st.subheader("📉 Scatter Plot")

    x = st.selectbox(
        "Select X-axis",
        ["N","P","K","temperature","humidity","ph","rainfall"],
        key="x"
    )

    y = st.selectbox(
        "Select Y-axis",
        ["N","P","K","temperature","humidity","ph","rainfall"],
        key="y"
    )

    fig, ax = plt.subplots(figsize=(8,6))

    sns.scatterplot(
        data=df,
        x=x,
        y=y,
        hue="label",
        ax=ax
    )

    st.pyplot(fig)

    st.markdown("---")

    # Pie Chart
    st.subheader("🥧 Crop Percentage")

    crop_counts = df["label"].value_counts()

    fig, ax = plt.subplots(figsize=(8,8))

    ax.pie(
        crop_counts,
        labels=crop_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.axis("equal")

    st.pyplot(fig)

    st.markdown("---")

    # Bar Chart
    st.subheader("📊 Average Rainfall by Crop")

    rainfall = df.groupby("label")["rainfall"].mean()

    fig, ax = plt.subplots(figsize=(12,6))

    rainfall.plot(kind="bar", ax=ax)

    ax.set_ylabel("Average Rainfall")

    st.pyplot(fig)

# =====================================================
# PREDICTION PAGE
# =====================================================

elif menu == "🌱 Prediction":

    st.title("🌱 Crop Recommendation System")

    st.markdown("### Enter Soil and Weather Details")

    col1, col2 = st.columns(2)

    with col1:
        N = st.number_input("Nitrogen (N)", min_value=0, max_value=150, value=90)
        P = st.number_input("Phosphorus (P)", min_value=0, max_value=150, value=42)
        K = st.number_input("Potassium (K)", min_value=0, max_value=150, value=43)
        temperature = st.number_input("Temperature (°C)", value=20.8)

    with col2:
        humidity = st.number_input("Humidity (%)", value=82.0)
        ph = st.number_input("pH Value", value=6.5)
        rainfall = st.number_input("Rainfall (mm)", value=202.9)

    st.markdown("---")

    if st.button("🌾 Predict Crop"):

        # Create input array
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        # Predict
        prediction = model.predict(input_data)

        # Convert encoded label to crop name
        crop = encoder.inverse_transform(prediction)[0]

        st.success(f"✅ Recommended Crop: {crop}")

        # -----------------------------
        # Display Crop Image
        # -----------------------------
        image_path = f"images/{crop.lower()}.jpg"

        if os.path.exists(image_path):
            st.image(image_path, caption=crop, width=350)
        else:
            st.warning("Crop image not available.")

        # -----------------------------
        # Crop Information
        # -----------------------------
        crop_info = {
            "rice": "Rice grows well in warm and humid climates with high rainfall.",
            "maize": "Maize requires fertile soil and moderate rainfall.",
            "banana": "Banana needs tropical weather and nutrient-rich soil.",
            "apple": "Apple grows best in cool climates.",
            "cotton": "Cotton requires black soil and warm temperatures.",
            "coffee": "Coffee grows well in tropical highlands.",
            "mango": "Mango thrives in warm climates with well-drained soil.",
            "orange": "Orange prefers subtropical climates.",
            "grapes": "Grapes require sunny weather and well-drained soil.",
            "papaya": "Papaya grows well in tropical climates.",
            "watermelon": "Watermelon requires warm temperatures and sandy soil."
        }

        if crop.lower() in crop_info:
            st.info(crop_info[crop.lower()])


#_____________________________________________________________________________
# =====================================================
# MODEL ACCURACY PAGE
# =====================================================

elif menu == "📈 Model Accuracy":

    st.title("📈 Model Performance")

    st.markdown("---")

    st.metric(
        label="Random Forest Accuracy",
        value="99.32%"
    )

    st.markdown("---")

    st.subheader("Performance Metrics")

    metrics = ["Accuracy","Precision","Recall","F1-Score"]

    values = [99.32,99.00,99.00,99.00]

    fig, ax = plt.subplots(figsize=(7,4))

    ax.bar(metrics, values, color=["green","blue","orange","red"])

    ax.set_ylim(95,100)

    ax.set_ylabel("Percentage (%)")

    ax.set_title("Model Performance")

    st.pyplot(fig)

    st.markdown("---")

    st.subheader("Classification Report")

    report = """
                 precision    recall    f1-score

Accuracy           99.32%

Macro Avg          99%

Weighted Avg       99%
"""

    st.text(report)

    st.markdown("---")

    st.success("Random Forest achieved an accuracy of 99.32% on the test dataset.")
    st.markdown("---")

    st.subheader("Performance Metrics")

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

    values = [99.32, 99.00, 99.00, 99.00]

    fig, ax = plt.subplots(figsize=(7,4))

    ax.bar(metrics, values)

    ax.set_ylim(90,100)

    ax.set_ylabel("Percentage")

    st.pyplot(fig)
#________________________________
# =====================================================
# ABOUT PROJECT PAGE
# =====================================================

elif menu == "ℹ️ About Project":

    st.title("ℹ️ About the Project")

    st.markdown("---")

    st.header("🌾 Project Title")

    st.write("**Predictive Modeling for Agriculture Using Machine Learning**")

    st.markdown("---")

    st.header("🎯 Objective")

    st.write("""
The main objective of this project is to recommend the most suitable crop
based on soil nutrients and weather conditions using Machine Learning.
This helps farmers improve crop productivity and make better farming decisions.
""")

    st.markdown("---")

    st.header("📂 Dataset Information")

    st.write("""
• Dataset Name : Crop Recommendation Dataset

• Total Records : 2200

• Total Features : 7

Features Used:

✔ Nitrogen (N)

✔ Phosphorus (P)

✔ Potassium (K)

✔ Temperature

✔ Humidity

✔ pH

✔ Rainfall

Target Variable:

✔ Crop Name
""")

    st.markdown("---")

    st.header("🤖 Machine Learning Algorithm")

    st.write("""
Random Forest Classifier

Why Random Forest?

✔ High Accuracy

✔ Handles Large Dataset

✔ Prevents Overfitting

✔ Fast Prediction
""")

    st.markdown("---")

    st.header("🛠 Technologies Used")

    st.write("""
• Python

• Streamlit

• Pandas

• NumPy

• Matplotlib

• Seaborn

• Scikit-Learn

• Joblib

• Jupyter Notebook / Google Colab
""")

    st.markdown("---")

    st.header("✅ Advantages")

    st.write("""
✔ Helps farmers choose suitable crops

✔ Improves crop productivity

✔ Saves time

✔ Easy to use

✔ High prediction accuracy
""")

    st.markdown("---")

    st.header("🚀 Future Scope")

    st.write("""
• Live Weather API Integration

• Fertilizer Recommendation

• Soil Image Analysis

• Disease Detection

• Mobile Application

• Multi-language Support
""")

    st.markdown("---")

    st.header("👩‍💻 Developer")

    st.write("""
Project Developed By:

**Divya Bharathi**

Department of Data Science
""")

    st.markdown("---")

    st.success("Thank you for exploring the Predictive Modeling for Agriculture project!")
# =====================================================
# WEATHER PAGE (No API Key Required)
# =====================================================

elif menu == "🌍 Weather":

    st.title("🌍 Live Weather Information")

    city = st.text_input("Enter City Name")

    if st.button("Get Weather"):

        if city.strip() == "":
            st.warning("Please enter a city name.")

        else:

            # Step 1: Get Latitude & Longitude
            geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"

            geo_response = requests.get(geo_url).json()

            if "results" not in geo_response:
                st.error("City not found.")

            else:

                latitude = geo_response["results"][0]["latitude"]
                longitude = geo_response["results"][0]["longitude"]

                # Step 2: Get Weather
                weather_url = (
                    f"https://api.open-meteo.com/v1/forecast?"
                    f"latitude={latitude}&longitude={longitude}"
                    f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
                )

                weather_response = requests.get(weather_url).json()

                current = weather_response["current"]

                st.success(f"Current Weather in {city.title()}")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("🌡 Temperature", f"{current['temperature_2m']} °C")

                with col2:
                    st.metric("💧 Humidity", f"{current['relative_humidity_2m']} %")

                with col3:
                    st.metric("🌬 Wind Speed", f"{current['wind_speed_10m']} km/h")
