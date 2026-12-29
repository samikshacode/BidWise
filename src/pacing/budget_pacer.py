import math


class BudgetPacer:

    def __init__(
        self,
        total_budget,
        campaign_duration=24.0,
        min_multiplier=0.5,
        max_multiplier=1.5
    ):

        if not math.isfinite(total_budget) or total_budget <= 0:
            raise ValueError("Budget must be positive and finite")

        if not math.isfinite(campaign_duration) or campaign_duration <= 0:
            raise ValueError("Campaign duration must be positive")

        if not (
            math.isfinite(min_multiplier)
            and math.isfinite(max_multiplier)
            and 0 <= min_multiplier <= 1 <= max_multiplier
        ):
            raise ValueError("Invalid multiplier limits")

        self.total_budget = float(total_budget)
        self.campaign_duration = float(campaign_duration)

        self.min_multiplier = min_multiplier
        self.max_multiplier = max_multiplier

        self.actual_spend = 0.0

    @property
    def remaining_budget(self):

        return max(
            0.0,
            self.total_budget - self.actual_spend
        )

    def validate_elapsed_time(self, elapsed_time):

        if not math.isfinite(elapsed_time) or elapsed_time < 0:
            raise ValueError("Invalid elapsed time")

    def calculate_target_spend(self, elapsed_time):

        self.validate_elapsed_time(elapsed_time)

        progress = min(
            elapsed_time / self.campaign_duration,
            1.0
        )

        return self.total_budget * progress

    def calculate_multiplier(self, elapsed_time):

        target_spend = self.calculate_target_spend(
            elapsed_time
        )

        if self.remaining_budget <= 0:
            return 0.0

        if elapsed_time >= self.campaign_duration:
            return 0.0

        if target_spend == 0:

            if self.actual_spend == 0:
                return 1.0

            return self.min_multiplier

        if self.actual_spend == 0:
            return self.max_multiplier

        ratio = target_spend / self.actual_spend

        multiplier = max(
            self.min_multiplier,
            min(self.max_multiplier, ratio)
        )

        return multiplier

    def can_afford(self, cost):

        if not math.isfinite(cost) or cost < 0:
            return False

        return cost <= self.remaining_budget

    def record_spend(self, cost):

        if not self.can_afford(cost):
            raise ValueError(
                "Invalid cost or insufficient campaign budget"
            )

        self.actual_spend += cost

        return self.remaining_budget

    def get_status(self, elapsed_time):

        target_spend = self.calculate_target_spend(
            elapsed_time
        )

        multiplier = self.calculate_multiplier(
            elapsed_time
        )

        if self.remaining_budget <= 0:
            status = "Budget Exhausted"

        elif elapsed_time >= self.campaign_duration:
            status = "Campaign Completed"

        elif math.isclose(
            self.actual_spend,
            target_spend,
            abs_tol=0.01
        ):
            status = "On Track"

        elif self.actual_spend < target_spend:
            status = "Underspending"

        else:
            status = "Overspending"

        return {
            "total_budget": self.total_budget,
            "elapsed_time": elapsed_time,
            "target_spend": target_spend,
            "actual_spend": self.actual_spend,
            "remaining_budget": self.remaining_budget,
            "budget_utilization": (
                self.actual_spend / self.total_budget
            ) * 100,
            "pacing_multiplier": multiplier,
            "status": status
        }

    def reset(self):

        self.actual_spend = 0.0