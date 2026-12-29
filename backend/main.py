import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException

from backend.schemas import (
    PredictionRequest,
    BidRequest,
    SimulationRequest
)

from src.models.predictor import CTRPredictor
from src.bidding.bid_optimizer import BidOptimizer
from src.simulation.auction_simulator import AuctionSimulator
from src.simulation.metrics import calculate_campaign_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"

MODELS_DIR = PROJECT_ROOT / "models"


app = FastAPI(
    title="BidWise API",
    description=(
        "Ad CTR prediction, bid optimization, "
        "budget pacing and offline auction simulation."
    ),
    version="1.0.0"
)


@lru_cache(maxsize=1)
def get_predictor():

    return CTRPredictor()


def clean_dataframe(df):

    return json.loads(
        df.to_json(orient="records")
    )


@app.get("/")
def home():

    return {
        "project": "BidWise",
        "status": "Running",
        "version": "1.0.0",
        "documentation": "/docs"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_available": (
            MODELS_DIR / "final_ctr_model.joblib"
        ).exists(),
        "auction_data_available": (
            RESULTS_DIR / "auction_input_data.csv"
        ).exists()
    }


@app.get("/model-info")
def model_info():

    path = MODELS_DIR / "model_metadata.json"

    if not path.exists():

        raise HTTPException(
            status_code=404,
            detail="Model metadata not found"
        )

    with open(path, "r") as file:

        return json.load(file)


@app.post("/predict")
def predict_ctr(request: PredictionRequest):

    try:

        predictor = get_predictor()

        ctr = predictor.predict_single(
            request.features
        )

        return {
            "predicted_ctr": ctr,
            "predicted_ctr_percentage": ctr * 100
        }

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


@app.post("/bid")
def calculate_bid(request: BidRequest):

    optimizer = BidOptimizer(
        value_per_click=request.value_per_click,
        max_bid=request.max_bid,
        fixed_bid=request.fixed_bid
    )

    return optimizer.calculate_bid(
        predicted_ctr=request.predicted_ctr,
        remaining_budget=request.remaining_budget,
        pacing_multiplier=request.pacing_multiplier,
        strategy=request.strategy
    )


@app.get("/results")
def get_saved_results():

    path = RESULTS_DIR / "strategy_comparison.csv"

    if not path.exists():

        raise HTTPException(
            status_code=404,
            detail="Simulation results not found"
        )

    df = pd.read_csv(path, index_col=0)

    df.index.name = "Strategy"

    return clean_dataframe(df.reset_index())


@app.post("/simulate")
def run_simulation(request: SimulationRequest):

    data_path = RESULTS_DIR / "auction_input_data.csv"

    if not data_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Auction input data not found"
        )

    data = pd.read_csv(data_path)

    n = min(request.total_impressions, len(data))

    data = data.sample(
        n=n,
        random_state=request.random_seed
    ).reset_index(drop=True)

    data["elapsed_time"] = np.linspace(
        0,
        request.campaign_duration,
        n,
        endpoint=False
    )

    simulator = AuctionSimulator(
        total_budget=request.total_budget,
        campaign_duration=request.campaign_duration,
        value_per_click=request.value_per_click,
        max_bid=request.max_bid,
        fixed_bid=request.fixed_bid,
        random_seed=request.random_seed
    )

    strategies = {
        "Fixed Bidding": ("fixed", False),
        "Random Bidding": ("random", False),
        "CTR Optimized": ("optimized", False),
        "CTR Optimized + Pacing": ("optimized", True)
    }

    comparison = []

    spending_records = []

    for name, (strategy, pacing) in strategies.items():

        results = simulator.run(
            data,
            strategy=strategy,
            use_pacing=pacing
        )

        metrics = calculate_campaign_metrics(
            results,
            request.total_budget
        )

        comparison.append({
            "Strategy": name,
            **metrics
        })

        chart_data = results[[
            "elapsed_time",
            "cumulative_spend",
            "target_spend",
            "click"
        ]].copy()

        chart_data["cumulative_clicks"] = (
            chart_data["click"].cumsum()
        )

        chart_data["Strategy"] = name

        spending_records.append(chart_data)

    comparison_df = pd.DataFrame(comparison)

    spending_df = pd.concat(
        spending_records,
        ignore_index=True
    )

    return {
        "status": "completed",
        "configuration": request.model_dump(),
        "comparison": clean_dataframe(comparison_df),
        "spending": clean_dataframe(spending_df)
    }