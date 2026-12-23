import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
saved = joblib.load("pokemon_model.joblib")
model = saved["model"]
threshold = saved["threshold"]


class Stats(BaseModel):
    hp: int
    attack: int
    defense: int
    special_attack: int
    special_defense: int
    speed: int
    height: int
    weight: int

@app.post("/predict")
def predict(stats: Stats):
    X = pd.DataFrame([stats.model_dump()])
    probability = float(model.predict_proba(X)[:, 1][0])
    return {"legendary": bool(probability >= threshold), "probability": probability}