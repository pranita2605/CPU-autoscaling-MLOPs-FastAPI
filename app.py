# FastAPI service that serves the live model. Run: uvicorn app:app --port 8000
import mlflow
from mlflow import MlflowClient
from fastapi import FastAPI
from pydantic import BaseModel
from config import MODEL_NAME, PROD_ALIAS, SCALE_UP_AT_CPU

app = FastAPI()
live = {"model": None, "version": None}


def load_production_model():
    live["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{PROD_ALIAS}")
    live["version"] = MlflowClient().get_model_version_by_alias(MODEL_NAME, PROD_ALIAS).version


load_production_model()


class TrafficRequest(BaseModel):
    requests_per_second: float


@app.get("/health")
def health():
    return {"status": "ok", "model_version": live["version"]}


@app.post("/predict")
def predict(data: TrafficRequest):
    cpu_guess = live["model"].predict([[data.requests_per_second]])[0]
    return {"predicted_cpu": round(float(cpu_guess), 1),
            "scale_up": bool(cpu_guess > SCALE_UP_AT_CPU),
            "model_version": live["version"]}


@app.post("/reload")
def reload():
    load_production_model()
    return {"reloaded": True, "model_version": live["version"]}
