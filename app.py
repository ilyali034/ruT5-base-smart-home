import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from inference import SmartHomeModel

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("smart-home-api")

MODEL_ID = os.getenv("MODEL_ID", "ilyali034/ruT5-base-smart-home")
DEVICE = os.getenv("DEVICE", "auto").lower()
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "160"))

model_instance: SmartHomeModel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_instance
    logger.info("Loading model %s on device=%s", MODEL_ID, DEVICE)
    try:
        device = None if DEVICE == "auto" else DEVICE
        model_instance = SmartHomeModel(MODEL_ID, device=device)
        logger.info("Model loaded successfully on %s", model_instance.device)
    except Exception:
        logger.exception("Could not load the model")
        raise
    yield
    model_instance = None


app = FastAPI(
    title="ruT5 Smart Home API",
    description="REST API for converting Russian smart-home commands into structured function calls.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, examples=["включи свет на кухне"])


@app.get("/")
def root():
    return {
        "name": "ruT5-base-smart-home",
        "model": MODEL_ID,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    if model_instance is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    return {
        "status": "ok",
        "model": MODEL_ID,
        "device": str(model_instance.device),
    }


@app.post("/predict")
def predict(request: PredictRequest):
    if model_instance is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    try:
        return model_instance.predict(
            request.query,
            max_new_tokens=MAX_NEW_TOKENS,
        )
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from exc
