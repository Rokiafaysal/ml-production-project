from functools import lru_cache

from fastapi import FastAPI, HTTPException, Response
from sklearn.pipeline import Pipeline

from production_app.config import get_settings
from production_app.logging_config import get_logger, setup_logging
from production_app.model_service import load_pipeline, predict_one
from production_app.schemas import HealthResponse, PatientFeatures, PredictionResponse

setup_logging()
logger = get_logger(__name__)

app = FastAPI()


@lru_cache()
def get_pipeline() -> Pipeline:
    return load_pipeline(get_settings().model_path)


def get_pipline_or_none() -> Pipeline | None:
    try:
        return get_pipeline()
    except Exception as e:
        logger.error("model coild not be loaded : %s", e)
        return None


@app.get("/health", response_model=HealthResponse)
def health(response: Response) -> HealthResponse:
    if get_pipline_or_none() is None:
        response.status_code = 503
        return HealthResponse(status="unavailable", model_loaded=False)
    return HealthResponse(status="ok", model_loaded=True)


@app.post("/predict", response_model=PredictionResponse)
@app.post("/predict", response_model=PredictionResponse)
def predict(features: PatientFeatures) -> PredictionResponse:
    pipeline = get_pipline_or_none()
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not available.")

    result = predict_one(pipeline, features.model_dump(by_alias=True))
    return PredictionResponse(**result)
