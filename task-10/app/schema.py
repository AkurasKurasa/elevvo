from typing import Literal

from pydantic import BaseModel, Field


class SensorReading(BaseModel):
    """One machine's sensor snapshot. Pydantic rejects wrong types (e.g. a string
    where a float is expected) before this ever reaches the model."""

    air_temperature_k: float = Field(..., gt=250, lt=350, description="Air temperature in Kelvin")
    process_temperature_k: float = Field(..., gt=250, lt=350, description="Process temperature in Kelvin")
    rotational_speed_rpm: float = Field(..., gt=0, lt=5000, description="Rotational speed in rpm")
    torque_nm: float = Field(..., gt=0, lt=200, description="Torque in Nm")
    tool_wear_min: float = Field(..., ge=0, le=300, description="Tool wear in minutes")
    product_type: Literal["L", "M", "H"] = Field(..., description="Product quality variant: L, M, or H")

    model_config = {
        "json_schema_extra": {
            "example": {
                "air_temperature_k": 298.1,
                "process_temperature_k": 308.6,
                "rotational_speed_rpm": 1551,
                "torque_nm": 42.8,
                "tool_wear_min": 0,
                "product_type": "M",
            }
        }
    }


class PredictionResponse(BaseModel):
    failure_type: str
    confidence: float
    probabilities: dict[str, float]
