import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv('Interstate Traffic Dataset.csv')

# -------------------------------
# Preprocessing (Same as your project)
# -------------------------------
df['holiday'] = df['holiday'].fillna('No Holiday')
df['date_time'] = pd.to_datetime(df['date_time'], dayfirst=True)

df['hour'] = df['date_time'].dt.hour
df['day'] = df['date_time'].dt.day
df['month'] = df['date_time'].dt.month
df['weekday'] = df['date_time'].dt.day_name()

df = df.drop(['date_time', 'weather_description'], axis=1)

# Encoding
df = pd.get_dummies(df, drop_first=True)

# -------------------------------
# Model Training
# -------------------------------
X = df.drop('traffic_volume', axis=1)
y = df['traffic_volume']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🚦 Traffic Prediction Dashboard")
st.write("Predict traffic volume based on input conditions")

# -------------------------------
# User Inputs
# -------------------------------
hour = st.slider("Hour of Day", 0, 23, 12)
day = st.slider("Day of Month", 1, 31, 15)
month = st.slider("Month", 1, 12, 6)

temp = st.number_input("Temperature", value=280.0)
rain = st.number_input("Rain (last 1 hour)", value=0.0)
snow = st.number_input("Snow (last 1 hour)", value=0.0)
clouds = st.slider("Cloud Percentage", 0, 100, 50)

holiday = st.selectbox("Holiday", ["No Holiday", "Holiday"])
weather = st.selectbox("Weather", ["Clear", "Clouds", "Rain", "Snow", "Mist"])

# -------------------------------
# Convert Input to Model Format
# -------------------------------
input_dict = {
    'temp': temp,
    'rain_1h': rain,
    'snow_1h': snow,
    'clouds_all': clouds,
    'hour': hour,
    'day': day,
    'month': month
}

# Add dummy columns (initialize all to 0)
for col in X.columns:
    if col not in input_dict:
        input_dict[col] = 0

# Handle categorical inputs
if holiday != "No Holiday":
    col_name = f"holiday_{holiday}"
    if col_name in input_dict:
        input_dict[col_name] = 1

weather_col = f"weather_main_{weather}"
if weather_col in input_dict:
    input_dict[weather_col] = 1

# Convert to DataFrame
input_df = pd.DataFrame([input_dict])

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Traffic"):
    prediction = model.predict(input_df)[0]
    st.success(f"🚗 Predicted Traffic Volume: {int(prediction)}")