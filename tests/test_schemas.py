import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from production_app.schemas import PatientFeatures

EXAMPLE_PATH = Path(__file__).parent.parent / "examples" / "predict_request.json"
VALID_INPUT = json.loads(EXAMPLE_PATH.read_text())


def test_valid_input_is_accepted() -> None:
    features = PatientFeatures(**VALID_INPUT)

    assert features.model_dump(by_alias=True) == VALID_INPUT


def test_zero_is_accepted() -> None:
    data = dict(VALID_INPUT)
    data["worst area"] = 0

    features = PatientFeatures(**data)

    assert features.worst_area == 0


def test_negative_value_is_rejected() -> None:
    data = dict(VALID_INPUT)
    data["worst area"] = -50

    with pytest.raises(ValidationError):
        PatientFeatures(**data)


def test_missing_feature_is_rejected() -> None:
    data = dict(VALID_INPUT)
    del data["worst area"]

    with pytest.raises(ValidationError):
        PatientFeatures(**data)


def test_extra_feature_is_rejected() -> None:
    data = dict(VALID_INPUT)
    data["mean radius"] = 17.99

    with pytest.raises(ValidationError):
        PatientFeatures(**data)


def test_wrong_type_is_rejected() -> None:
    data = dict(VALID_INPUT)
    data["worst area"] = "abc"

    with pytest.raises(ValidationError):
        PatientFeatures(**data)
