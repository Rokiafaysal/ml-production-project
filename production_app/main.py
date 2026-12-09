
from production_app.config import get_settings
from production_app.data import load_data, split_data
from production_app.evaluation import evaluate_pipeline
from production_app.logging_config import get_logger
from production_app.model_service import load_pipeline, predict, save_pipeline
from production_app.training import build_pipeline, train_pipeline

logger = get_logger(__name__)


def run_training() -> None:
    logger.info("Training workflow started")
    settings = get_settings()

    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(
        X, y, settings.test_size, settings.random_state
    )

    pipeline = build_pipeline(settings.max_iter, settings.random_state)
    train_pipeline(pipeline, X_train, y_train)
    evaluate_pipeline(pipeline, X_test, y_test)
    save_pipeline(pipeline, settings.model_path)
    logger.info("Training workflow finished")


def run_prediction(n_samples: int = 5) -> list[str]:
    logger.info("Prediction workflow started")
    settings = get_settings()

    pipeline = load_pipeline(settings.model_path)

    X, y = load_data()
    _, X_test, _, _ = split_data(X, y, settings.test_size, settings.random_state)

    return predict(pipeline, X_test.head(n_samples))