from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

bundle = joblib.load(Path(__file__).with_name("model.joblib"))
app = FastAPI(title="Bank Marketing API")


class Client(BaseModel):
    age: int = 56
    job: str = "housemaid"
    marital: str = "married"
    education: str = "basic.4y"
    default: str = "no"
    housing: str = "no"
    loan: str = "no"
    contact: str = "telephone"
    month: str = "may"
    day_of_week: str = "mon"
    campaign: int = 1
    pdays: int = 999
    previous: int = 0
    poutcome: str = "nonexistent"
    emp_var_rate: float = 1.1
    cons_price_idx: float = 93.994
    cons_conf_idx: float = -36.4
    euribor3m: float = 4.857
    nr_employed: float = 5191.0


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(client: Client):
    X = pd.get_dummies(pd.DataFrame([client.model_dump()]))
    X = X.reindex(columns=bundle["columns"], fill_value=0)
    prob = float(bundle["model"].predict_proba(X)[0, 1])
    return {
        "subscribe": "yes" if prob >= bundle["threshold"] else "no",
        "probability": round(prob, 4),
    }
