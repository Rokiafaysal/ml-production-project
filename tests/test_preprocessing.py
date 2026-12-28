import numpy as np

from production_app.data import load_data, split_data
from production_app.preprocessing import build_preprocessor
from production_app.training import build_pipeline, train_pipeline


def test_load_data_returns_expected_shape() -> None:
    X, y = load_data()

    assert X.shape == (569, 30)
    assert len(y) == 569
    assert set(y.unique()) == {0, 1}
    assert not X.isna().any().any()


def test_split_keeps_sizes_and_class_ratio() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)

    assert len(X_train) == 455
    assert len(X_test) == 114
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_split_has_no_shared_rows() -> None:
    X, y = load_data()
    X_train, X_test, _, _ = split_data(X, y, test_size=0.2, random_state=42)

    assert set(X_train.index).isdisjoint(X_test.index)


def test_split_is_reproducible() -> None:
    X, y = load_data()
    first_train, _, _, _ = split_data(X, y, test_size=0.2, random_state=42)
    second_train, _, _, _ = split_data(X, y, test_size=0.2, random_state=42)

    assert list(first_train.index) == list(second_train.index)


def test_scaler_gives_mean_zero_and_std_one() -> None:
    X, _ = load_data()
    scaled = build_preprocessor().fit_transform(X)

    assert np.allclose(scaled.mean(axis=0), 0)
    assert np.allclose(scaled.std(axis=0), 1)


def test_scaler_is_fitted_on_training_data_only() -> None:
    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline(max_iter=1000, random_state=42)
    train_pipeline(pipeline, X_train, y_train)
    scaler = pipeline.named_steps["scaler"]

    assert np.allclose(scaler.mean_, X_train.mean())
    assert not np.allclose(scaler.mean_, X.mean())
