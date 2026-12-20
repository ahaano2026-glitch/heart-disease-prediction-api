
from pydantic import BaseModel, Field


class HeartDiseaseInput(BaseModel):

    age: int = Field(ge=1, le=120)
    sex: int = Field(ge=0, le=1)
    cp: int = Field(ge=0, le=3)

    trestbps: int = Field(ge=1)
    chol: int = Field(ge=0)

    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)

    thalach: int = Field(ge=1)
    exang: int = Field(ge=0, le=1)

    oldpeak: float = Field(ge=0)

    slope: int = Field(ge=0, le=2)
    ca: int = Field(ge=0, le=4)
    thal: int = Field(ge=0, le=3)


class PredictionResponse(BaseModel):

    heart_disease: bool
    probability: float


class HealthResponse(BaseModel):

    status: str
    model_loaded: bool
