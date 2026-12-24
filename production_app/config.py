import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    app_env: str
    log_level: str
    model_path: Path
    features_path: Path  # new
    n_features: int  # new
    test_size: float
    random_state: int
    max_iter: int


def validate_settings(settings: Settings) -> None:
    if not 0 < settings.test_size < 1:
        raise ValueError(f"TEST_SIZE must be between 0 and 1, got {settings.test_size}")
    if settings.max_iter <= 0:
        raise ValueError(f"MAX_ITER must be a positive integer, got {settings.max_iter}")
    if settings.n_features <= 0:
        raise ValueError(f"N_feautres must be a positive integer , got{settings.n_features}")


def get_settings() -> Settings:
    settings = Settings(
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        model_path=PROJECT_ROOT / os.getenv("MODEL_PATH", "models/breast_cancer_pipeline.joblib"),
        features_path=PROJECT_ROOT / os.getenv("FEATURES_PATH", "models/selected_features.json"),
        test_size=float(os.getenv("TEST_SIZE", "0.2")),
        random_state=int(os.getenv("RANDOM_STATE", "42")),
        max_iter=int(os.getenv("MAX_ITER", "1000")),
        n_features=int(os.getenv("N_FEATURES", "10")),
    )
    validate_settings(settings)
    return settings
