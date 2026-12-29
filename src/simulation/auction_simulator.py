import pandas as pd
import numpy as np

from src.bidding.bid_optimizer import BidOptimizer
from src.pacing.budget_pacer import BudgetPacer


class AuctionSimulator:

    def __init__(
        self,
        total_budget=1000.0,
        campaign_duration=24.0,
        value_per_click=10.0,
        max_bid=5.0,
        fixed_bid=1.0,
        random_seed=42
    ):

        self.total_budget = total_budget
        self.campaign_duration = campaign_duration
        self.value_per_click = value_per_click
        self.max_bid = max_bid
        self.fixed_bid = fixed_bid
        self.random_seed = random_seed

    def run(self, data, strategy="optimized", use_pacing=False):

        required_columns = [
            "elapsed_time",
            "predicted_ctr",
            "actual_click",
            "market_price"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        if data.empty:
            raise ValueError("Auction dataset is empty")

        data = data.copy()

        for col in required_columns:
            data[col] = pd.to_numeric(
                data[col], errors="raise"
            )

        if not np.isfinite(
            data[required_columns].to_numpy()
        ).all():
            raise ValueError("Invalid auction data")

        if not data["predicted_ctr"].between(0, 1).all():
            raise ValueError("Invalid CTR probabilities")

        if not data["actual_click"].isin([0, 1]).all():
            raise ValueError("Invalid click labels")

        if (data["market_price"] <= 0).any():
            raise ValueError("Market prices must be positive")

        if (data["elapsed_time"] < 0).any():
            raise ValueError("Invalid elapsed time")

        if strategy not in ["fixed", "random", "optimized"]:
            raise ValueError("Unknown bidding strategy")

        if use_pacing and strategy != "optimized":
            raise ValueError(
                "Pacing is supported for optimized bidding"
            )

        data = data.sort_values(
            "elapsed_time",
            kind="stable"
        ).reset_index(drop=True)

        pacer = BudgetPacer(
            total_budget=self.total_budget,
            campaign_duration=self.campaign_duration
        )

        optimizer = BidOptimizer(
            value_per_click=self.value_per_click,
            max_bid=self.max_bid,
            fixed_bid=self.fixed_bid,
            random_seed=self.random_seed
        )

        records = []

        for impression_id, row in enumerate(
            data.itertuples(index=False)
        ):

            elapsed_time = float(row.elapsed_time)
            predicted_ctr = float(row.predicted_ctr)
            market_price = float(row.market_price)

            campaign_active = (
                elapsed_time < self.campaign_duration
                and pacer.remaining_budget > 0
            )

            multiplier = (
                pacer.calculate_multiplier(elapsed_time)
                if use_pacing else 1.0
            )

            if campaign_active:

                bid_result = optimizer.calculate_bid(
                    predicted_ctr=predicted_ctr,
                    remaining_budget=pacer.remaining_budget,
                    pacing_multiplier=multiplier,
                    strategy=strategy
                )

                final_bid = bid_result["final_bid"]

            else:

                final_bid = 0.0
                multiplier = 0.0

            won = (
                campaign_active
                and final_bid > 0
                and final_bid >= market_price
                and pacer.can_afford(market_price)
            )

            cost = 0.0
            click = 0

            if won:

                cost = market_price

                pacer.record_spend(cost)

                click = int(row.actual_click)

            click_value = click * self.value_per_click

            records.append({
                "impression_id": impression_id,
                "strategy": strategy,
                "use_pacing": use_pacing,
                "elapsed_time": elapsed_time,
                "predicted_ctr": predicted_ctr,
                "market_price": market_price,
                "bid": final_bid,
                "won": won,
                "click": click,
                "cost": cost,
                "click_value": click_value,
                "net_value": click_value - cost,
                "cumulative_spend": pacer.actual_spend,
                "target_spend": pacer.calculate_target_spend(
                    elapsed_time
                ),
                "remaining_budget": pacer.remaining_budget,
                "pacing_multiplier": multiplier
            })

        return pd.DataFrame(records)