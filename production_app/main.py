from production_app.config import get_settings
from production_app.data import load_data, split_data
from production_app.evaluation import compare_metrics, evaluate_pipeline
from production_app.feature_selection import select_features
from production_app.logging_config import get_logger
from production_app.model_service import load_pipeline, predict, save_feature_names, save_pipeline
from production_app.training import build_pipeline, train_pipeline

logger = get_logger(__name__)


def run_training() -> None:
    logger.info("Training workflow started")
    settings = get_settings()

    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, settings.test_size, settings.random_state)

    baseline = build_pipeline(settings.max_iter, settings.random_state)
    train_pipeline(baseline, X_train, y_train)
    baseline_metrics = evaluate_pipeline(baseline, X_test, y_test, name="baseline")

    selected_features = select_features(
        X_train, y_train, settings.n_features, settings.max_iter, settings.random_state
    )

    pipeline = build_pipeline(settings.max_iter, settings.random_state)
    train_pipeline(pipeline, X_train[selected_features], y_train)
    selected_metrics = evaluate_pipeline(
        pipeline, X_test[selected_features], y_test, name="selected"
    )

    logger.info(
        "Features: %d before selection, %d after selection",
        X_train.shape[1],
        len(selected_features),
    )
    compare_metrics(baseline_metrics, selected_metrics)

    save_pipeline(pipeline, settings.model_path)
    save_feature_names(selected_features, settings.features_path)
    logger.info("Training workflow finished")


def run_prediction(n_samples: int = 5) -> list[str]:
    logger.info("Prediction workflow started")
    settings = get_settings()

    pipeline = load_pipeline(settings.model_path)

    X, y = load_data()
    _, X_test, _, _ = split_data(X, y, settings.test_size, settings.random_state)

    return predict(pipeline, X_test.head(n_samples))
