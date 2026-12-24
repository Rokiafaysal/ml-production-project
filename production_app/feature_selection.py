import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger
from production_app.preprocessing import build_preprocessor

logger = get_logger(__name__)


def select_features(
    X_train: pd.DataFrame, y_train: pd.Series, n_features: int, max_iter: int, random_state: int
) -> list[str]:
    logger.info("Feature selection started: %d features available", X_train.shape[1])
    estimator = LogisticRegression(max_iter=max_iter, random_state=random_state)
    selector = Pipeline(
        steps=[
            ("scaler", build_preprocessor()),
            ("rfe", RFE(estimator=estimator, n_features_to_select=n_features)),
        ]
    )
    selector.fit(X_train, y_train)

    mask = selector.named_steps["rfe"].get_support()
    selected_features = X_train.columns[mask].to_list()
    logger.info("Selected %d features: %s", len(selected_features), selected_features)
    return selected_features
