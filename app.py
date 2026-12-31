from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# Load model XGBoost (fail .pkl ialah dictionary: 'model' dan 'features')
bundle = joblib.load("xgb_pump_model.pkl")
model = bundle["model"]
FEATURES = bundle["features"]


# Pastikan nama field sama dengan JSON yang dihantar oleh ESP32
class SensorData(BaseModel):
    soil_raw: float
    soil_moisture: float
    temperature: float
    humidity: float
    rain_raw: float
    hour: int
    day_of_week: int
    rain_status: Literal["HUJAN(SENSOR)", "KERING", "RAMALAN_HUJAN"]


@app.get("/")
def home():
    return {"status": "Smart Farming API (XGBoost) is running!"}


@app.post("/predict")
def predict(data: SensorData):
    row = {
        "Soil_Raw": data.soil_raw,
        "Soil (%)": data.soil_moisture,
        "Temp (°C)": data.temperature,
        "Humidity (%)": data.humidity,
        "Rain_Raw": data.rain_raw,
        "Hour": data.hour,
        "DayOfWeek": data.day_of_week,
    }
    for status in ("HUJAN(SENSOR)", "KERING", "RAMALAN_HUJAN"):
        row[f"Rain_Status_{status}"] = int(data.rain_status == status)

    prediction = int(model.predict(pd.DataFrame([row], columns=FEATURES))[0])

    return {
        "model": "XGBoost",
        "prediction": prediction,
        "pump": "ON" if prediction == 1 else "OFF",
    }
