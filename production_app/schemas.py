from pydantic import BaseModel, ConfigDict, Field


class PatientFeatures(BaseModel):

    model_config = ConfigDict(extra="forbid")

    mean_area: float = Field(alias="mean area", ge=0)
    radius_error: float = Field(alias="radius error", ge=0)
    area_error: float = Field(alias="area error", ge=0)
    worst_radius: float = Field(alias="worst radius", ge=0)
    worst_texture: float = Field(alias="worst texture", ge=0)
    worst_perimeter: float = Field(alias="worst perimeter", ge=0)
    worst_area: float = Field(alias="worst area", ge=0)
    worst_smoothness: float = Field(alias="worst smoothness", ge=0)
    worst_concavity: float = Field(alias="worst concavity", ge=0)
    worst_concave_points: float = Field(alias="worst concave points", ge=0)


class PredictionResponse(BaseModel):

    predicted_class: int
    label: str
    probabilities: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
