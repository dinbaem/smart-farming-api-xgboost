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
    Soil_Raw: float
    Soil_Pct: float
    Temp_C: float
    Humidity_Pct: float
    Rain_Raw: float
    Hour: int
    DayOfWeek: int
    Rain_Status: Literal["HUJAN(SENSOR)", "KERING", "RAMALAN_HUJAN"]


@app.get("/")
def home():
    return {"status": "Smart Farming API (XGBoost) is running!"}


@app.post("/predict")
def predict(data: SensorData):
    row = {
        "Soil_Raw": data.Soil_Raw,
        "Soil (%)": data.Soil_Pct,
        "Temp (°C)": data.Temp_C,
        "Humidity (%)": data.Humidity_Pct,
        "Rain_Raw": data.Rain_Raw,
        "Hour": data.Hour,
        "DayOfWeek": data.DayOfWeek,
    }
    for status in ("HUJAN(SENSOR)", "KERING", "RAMALAN_HUJAN"):
        row[f"Rain_Status_{status}"] = int(data.Rain_Status == status)

    X = pd.DataFrame([row], columns=FEATURES)
    prediction = int(model.predict(X)[0])

    return {
        "model": "XGBoost",
        "prediction": prediction,
        "pump_status": "ON" if prediction == 1 else "OFF",
        "probability_on": float(model.predict_proba(X)[0][1]),
    }
