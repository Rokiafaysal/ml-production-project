import logging

import pandas as pd
import pytest

from production_app.evaluation import compare_metrics, evaluate_pipeline


class FakePipeline:
    def __init__(self, predictions: list[int]) -> None:
        self.predictions = predictions

    def predict(self, X: pd.DataFrame) -> list[int]:
        return self.predictions


X_TEST = pd.DataFrame({"feature": [1, 2, 3, 4]})
Y_TEST = pd.Series([1, 1, 0, 0])


def test_returns_all_four_metrics() -> None:
    metrics = evaluate_pipeline(FakePipeline([1, 1, 0, 0]), X_TEST, Y_TEST)

    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}


def test_perfect_predictions_give_perfect_scores() -> None:
    metrics = evaluate_pipeline(FakePipeline([1, 1, 0, 0]), X_TEST, Y_TEST)

    assert all(value == 1.0 for value in metrics.values())


def test_metrics_match_hand_calculation() -> None:
    metrics = evaluate_pipeline(FakePipeline([1, 0, 0, 0]), X_TEST, Y_TEST)

    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == pytest.approx(0.6667, abs=0.0001)


def test_compare_metrics_logs_the_difference(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)

    compare_metrics({"accuracy": 0.90}, {"accuracy": 0.95})

    assert "accuracy: baseline=0.9000 selected=0.9500 difference=+0.0500" in caplog.text
