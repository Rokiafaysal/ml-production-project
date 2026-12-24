import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


def evaluate_pipeline(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, name: str = "model"
) -> dict[str, float]:
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    for metric, value in metrics.items():
        logger.info("[%s] %s: %.4f", name, metric, value)
    logger.info("[%s] Confusion matrix:\n%s", name, confusion_matrix(y_test, y_pred))

    return metrics


def compare_metrics(baseline: dict[str, float], selected: dict[str, float]) -> None:
    logger.info("Comparison: baseline vs selected features")
    for metric in baseline:
        diff = selected[metric] - baseline[metric]
        logger.info(
            "%s: baseline=%.4f selected=%.4f difference=%+.4f",
            metric,
            baseline[metric],
            selected[metric],
            diff,
        )
