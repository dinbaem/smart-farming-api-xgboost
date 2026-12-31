Python 3.12.1 (tags/v3.12.1:2305ca5, Dec  7 2023, 22:03:25) [MSC v.1937 64 bit (AMD64)] on win32
Type "help", "copyright", "credits" or "license()" for more information.
>>> from fastapi import FastAPI
... from pydantic import BaseModel
... import joblib
... import numpy as np
... import xgboost
... 
... app = FastAPI()
... 
... # Load model XGBoost
... model = joblib.load("xgb_irrigation_model.pkl")
... 
... # Pastikan nama field sama dengan JSON yang dihantar oleh ESP32
... class SensorData(BaseModel):
...     soil_moisture: float
...     temperature: float
...     humidity: float
...     rain: int
...     hour: int
...     day_of_week: int
... 
... @app.get("/")
... def home():
...     return {"status": "Smart Farming API (XGBoost) is running!"}
... 
... @app.post("/predict")
... def predict(data: SensorData):
...     features = np.array([[
...         data.soil_moisture,
...         data.temperature,
...         data.humidity,
...         data.rain,
...         data.hour,
...         data.day_of_week
...     ]])
...     
...     prediction = int(model.predict(features)[0])
...     
    return {
        "model": "XGBoost",
        "prediction": prediction,
        "pump": "ON" if prediction == 1 else "OFF"
