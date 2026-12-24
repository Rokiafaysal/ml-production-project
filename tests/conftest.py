import pytest

from production_app.main import run_training


@pytest.fixture(scope="session", autouse=True)
def trained_model() -> None:
    run_training()
