from production_app.config import get_settings
from production_app.data import load_data
from production_app.model_service import load_feature_names, load_pipeline
from production_app.schemas import PatientFeatures


def test_saved_model_predicts_with_selected_features() -> None:
    settings = get_settings()
    pipeline = load_pipeline(settings.model_path)
    features = load_feature_names(settings.features_path)

    assert len(features) == settings.n_features
    assert list(pipeline.feature_names_in_) == features

    X, _ = load_data()
    predictions = pipeline.predict(X[features].head(5))

    assert len(predictions) == 5
    assert set(predictions) <= {0, 1}


def test_api_schema_matches_saved_features() -> None:
    features = load_feature_names(get_settings().features_path)
    schema_names = [field.alias for field in PatientFeatures.model_fields.values()]

    assert schema_names == features
