import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


CLASS_NAMES = {0: "malignant", 1: "benign"}


def save_pipeline(pipeline: Pipeline, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    logger.info("Pipeline saved to %s", model_path)


def load_pipeline(model_path: Path) -> Pipeline:
    if not model_path.exists():
        logger.error("Model file not found: %s", model_path)
        raise FileNotFoundError(f"Model file not found: {model_path}. Run training first.")
    pipeline = joblib.load(model_path)
    logger.info("Pipeline loaded from %s", model_path)
    return pipeline


def save_feature_names(feature_names: list[str], features_path: Path) -> None:
    features_path.parent.mkdir(parents=True, exist_ok=True)
    features_path.write_text(json.dumps(feature_names, indent=2))
    logger.info("Saved %d feature names to %s", len(feature_names), features_path)


def load_feature_names(features_path: Path) -> list[str]:
    if not features_path.exists():
        logger.error("Feature list not found: %s", features_path)
        raise FileNotFoundError(f"Feature list not found: {features_path}. Run training first ")
    return json.loads(features_path.read_text())


def predict(pipeline: Pipeline, features: pd.DataFrame) -> list[str]:
    expected_columns = list(pipeline.feature_names_in_)
    missing_columns = set(expected_columns) - set(features.columns)
    if missing_columns:
        logger.error("Invalid input: %d feature columns are missing", len(missing_columns))
        raise ValueError(f"Input is missing required columns: {sorted(missing_columns)}")

    predictions = pipeline.predict(features[expected_columns])
    labels = [CLASS_NAMES[int(p)] for p in predictions]
    logger.info("Predicted %d samples: %s", len(labels), labels)
    return labels


def predict_one(pipeline: Pipeline, features: dict[str, float]) -> dict:
    row = pd.DataFrame([features])[list(pipeline.feature_names_in_)]
    predicted_class = int(pipeline.predict(row)[0])
    probabilities = pipeline.predict_proba(row)[0]

    class_probabilities = {
        CLASS_NAMES[int(c)]: round(float(p), 4) for c, p in zip(pipeline.classes_, probabilities)
    }

    result = {
        "predicted_class": predicted_class,
        "label": CLASS_NAMES[predicted_class],
        "probabilities": class_probabilities,
    }

    logger.info("Predicted one sample: %s", result["label"])
    return result
