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
    test_size: float
    random_state: int
    max_iter: int


def get_settings() -> Settings:
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        model_path=PROJECT_ROOT / os.getenv("MODEL_PATH", "models/breast_cancer_pipeline.joblib"),
        test_size=float(os.getenv("TEST_SIZE", "0.2")),
        random_state=int(os.getenv("RANDOM_STATE", "42")),
        max_iter=int(os.getenv("MAX_ITER", "1000")),
    )
