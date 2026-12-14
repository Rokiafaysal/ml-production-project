import sys

from production_app.logging_config import get_logger, setup_logging
from production_app.main import run_prediction, run_training

logger = get_logger(__name__)


def main() -> None:
    try:
        setup_logging()

        if len(sys.argv) != 2 or sys.argv[1] not in ("train", "predict"):
            logger.error("Usage: uv run python run.py [train|predict]")
            sys.exit(1)

        if sys.argv[1] == "train":
            run_training()
        else:
            run_prediction()
    except FileNotFoundError:
        logger.error("No trained model found. Run: uv run python run.py train")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"Invalid configuration or input : {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
