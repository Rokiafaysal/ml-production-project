
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.logging_config import get_logger

logger = get_logger(__name__)


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target
    logger.info("Dataset loaded: %d samples, %d features", X.shape[0], X.shape[1])
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into stratified train and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info("Data split: %d train samples, %d test samples", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test

