import math
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


@st.cache_resource
def load_models():
    root = Path(__file__).resolve().parent
    path = root / "model" / "models.joblib"
    if not path.exists():  # fresh cloud copy: train once, then reuse
        subprocess.run([sys.executable, "train_model.py"], cwd=root, check=True)
    return joblib.load(path)


m = load_models()
st.title("Bike demand and shortage alert")
st.write(f"For bicycle rental operators planning one hour ahead. An alert means demand may "
         f"reach the available capacity of {m['cutoff']} bicycles (rentals per hour).")

DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
WEATHER = {1: "Clear or partly cloudy", 2: "Mist or cloudy",
           3: "Light rain or snow", 4: "Heavy rain, ice or fog"}

with st.form("inputs"):
    hr = st.text_input("Hour of day (whole number, 0 to 23)")
    weekday = st.selectbox("Day of week", range(7), index=None, format_func=DAYS.__getitem__)
    holiday = st.selectbox("Public holiday", [0, 1], index=None,
                           format_func=["No", "Yes"].__getitem__)
    mnth = st.selectbox("Month (1 to 12)", range(1, 13), index=None)
    weather = st.selectbox("Forecast weather", list(WEATHER), index=None,
                           format_func=WEATHER.get)
    temp = st.text_input("Forecast temperature (°C, 1 to 41)")
    hum = st.text_input("Forecast humidity (%, 1 to 100)")
    submitted = st.form_submit_button("Predict")

if submitted:
    errors, values = [], {}
    for key, label, text, low, high, whole in [
        ("hr", "Hour of day", hr, 0, 23, True),
        ("temp_c", "Temperature", temp, 1, 41, False),
        ("hum_pct", "Humidity", hum, 1, 100, False),
    ]:
        try:
            x = float(text)
            if not (math.isfinite(x) and low <= x <= high) or (whole and x != int(x)):
                raise ValueError
            values[key] = int(x) if whole else x
        except ValueError:
            kind = "a whole number" if whole else "a number"
            errors.append(f"{label}: enter {kind} from {low} to {high}.")
    for key, label, x in [("weekday", "Day of week", weekday), ("holiday", "Public holiday", holiday),
                          ("mnth", "Month", mnth), ("weathersit", "Forecast weather", weather)]:
        if x is None:
            errors.append(f"{label}: choose an option.")
        values[key] = x

    if errors:
        for e in errors:
            st.error(e)
    else:
        row = pd.DataFrame([values])[m["features"]]
        estimate = float(m["regressor"].predict(row)[0])
        alert = int(m["classifier"].predict(row)[0])
        st.metric("Estimated demand (Linear Regression)",
                  f"{max(estimate, 0):.0f} {m['units']}")
        (st.warning if alert else st.success)(f"{m['labels'][alert]} ({m['classifier_name']})")
        if estimate < 0:
            st.caption("The linear model gave a negative value, shown here as 0.")
        if (estimate >= m["cutoff"]) != bool(alert):
            st.info("The estimate and alert disagree because the models learned different "
                    "objectives. Check the latest forecast, local events and current stock.")
        st.caption("Limitation: trained on Washington, D.C. data from 2011 to 2012. "
                   "Verify against your own recent demand before acting.")
