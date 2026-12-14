from pydantic import BaseModel, ConfigDict, Field


class PatientFeatures(BaseModel):

    model_config = ConfigDict(extra="forbid")
    mean_radius: float = Field(alias="mean radius", ge=0)
    mean_texture: float = Field(alias="mean texture", ge=0)
    mean_perimeter: float = Field(alias="mean perimeter", ge=0)
    mean_area: float = Field(alias="mean area", ge=0)
    mean_smoothness: float = Field(alias="mean smoothness", ge=0)
    mean_compactness: float = Field(alias="mean compactness", ge=0)
    mean_concavity: float = Field(alias="mean concavity", ge=0)
    mean_concave_points: float = Field(alias="mean concave points", ge=0)
    mean_symmetry: float = Field(alias="mean symmetry", ge=0)
    mean_fractal_dimension: float = Field(alias="mean fractal dimension", ge=0)
    radius_error: float = Field(alias="radius error", ge=0)
    texture_error: float = Field(alias="texture error", ge=0)
    perimeter_error: float = Field(alias="perimeter error", ge=0)
    area_error: float = Field(alias="area error", ge=0)
    smoothness_error: float = Field(alias="smoothness error", ge=0)
    compactness_error: float = Field(alias="compactness error", ge=0)
    concavity_error: float = Field(alias="concavity error", ge=0)
    concave_points_error: float = Field(alias="concave points error", ge=0)
    symmetry_error: float = Field(alias="symmetry error", ge=0)
    fractal_dimension_error: float = Field(alias="fractal dimension error", ge=0)
    worst_radius: float = Field(alias="worst radius", ge=0)
    worst_texture: float = Field(alias="worst texture", ge=0)
    worst_perimeter: float = Field(alias="worst perimeter", ge=0)
    worst_area: float = Field(alias="worst area", ge=0)
    worst_smoothness: float = Field(alias="worst smoothness", ge=0)
    worst_compactness: float = Field(alias="worst compactness", ge=0)
    worst_concavity: float = Field(alias="worst concavity", ge=0)
    worst_concave_points: float = Field(alias="worst concave points", ge=0)
    worst_symmetry: float = Field(alias="worst symmetry", ge=0)
    worst_fractal_dimension: float = Field(alias="worst fractal dimension", ge=0)


class PredictionResponse(BaseModel):

    predicted_class: int
    label: str
    probabilities: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
