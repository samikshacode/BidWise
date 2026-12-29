from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class PredictionRequest(BaseModel):

    features: dict[str, str | int | float | None]


class BidRequest(BaseModel):

    model_config = ConfigDict(allow_inf_nan=False)

    predicted_ctr: float = Field(ge=0, le=1)

    value_per_click: float = Field(default=10, ge=0)

    max_bid: float = Field(default=5, ge=0)

    remaining_budget: float = Field(default=5000, ge=0)

    pacing_multiplier: float = Field(default=1, ge=0, le=3)

    fixed_bid: float = Field(default=1, ge=0)

    strategy: Literal[
        "fixed", "random", "optimized"
    ] = "optimized"


class SimulationRequest(BaseModel):

    model_config = ConfigDict(allow_inf_nan=False)

    total_budget: float = Field(default=5000, gt=0)

    campaign_duration: float = Field(default=24, gt=0)

    value_per_click: float = Field(default=10, ge=0)

    max_bid: float = Field(default=5, ge=0)

    fixed_bid: float = Field(default=1, ge=0)

    total_impressions: int = Field(
        default=10000,
        ge=100,
        le=10000
    )

    random_seed: int = Field(default=42, ge=0)