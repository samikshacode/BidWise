import math
import random


class BidOptimizer:

    def __init__(
        self,
        value_per_click=10.0,
        max_bid=5.0,
        fixed_bid=1.0,
        random_seed=42
    ):

        self.value_per_click = value_per_click
        self.max_bid = max_bid
        self.fixed_bid = fixed_bid

        self.rng = random.Random(random_seed)

        for value in [
            value_per_click,
            max_bid,
            fixed_bid
        ]:
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Campaign values must be finite and non-negative"
                )

    def calculate_bid(
        self,
        predicted_ctr,
        remaining_budget,
        pacing_multiplier=1.0,
        strategy="optimized"
    ):

        if not math.isfinite(predicted_ctr) or not (
            0 <= predicted_ctr <= 1
        ):
            raise ValueError(
                "Predicted CTR must be between 0 and 1"
            )

        if not math.isfinite(remaining_budget) or remaining_budget < 0:
            raise ValueError("Invalid remaining budget")

        if not math.isfinite(pacing_multiplier) or pacing_multiplier < 0:
            raise ValueError("Invalid pacing multiplier")

        if strategy == "optimized":

            raw_bid = (
                predicted_ctr *
                self.value_per_click *
                pacing_multiplier
            )

        elif strategy == "fixed":

            raw_bid = self.fixed_bid

        elif strategy == "random":

            raw_bid = self.rng.uniform(
                0,
                self.max_bid
            )

        else:
            raise ValueError(
                f"Unknown bidding strategy: {strategy}"
            )

        final_bid = min(
            raw_bid,
            self.max_bid,
            remaining_budget
        )

        return {
            "strategy": strategy,
            "predicted_ctr": predicted_ctr,
            "value_per_click": self.value_per_click,
            "pacing_multiplier": pacing_multiplier,
            "raw_bid": raw_bid,
            "final_bid": final_bid,
            "remaining_budget": remaining_budget,
            "bid_allowed": final_bid > 0
        }