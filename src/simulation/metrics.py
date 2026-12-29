import numpy as np


def calculate_campaign_metrics(results, total_budget):

    total_impressions = len(results)

    total_bids = int(
        (results["bid"] > 0).sum()
    )

    total_wins = int(results["won"].sum())

    total_clicks = int(results["click"].sum())

    total_spend = float(results["cost"].sum())

    total_value = float(
        results["click_value"].sum()
    )

    net_value = total_value - total_spend

    pacing_error = np.mean(
        np.abs(
            results["cumulative_spend"]
            - results["target_spend"]
        )
    )

    return {
        "Total Impressions": total_impressions,

        "Total Bids": total_bids,

        "Won Impressions": total_wins,

        "Total Clicks": total_clicks,

        "Total Spend": total_spend,

        "Remaining Budget": max(
            0, total_budget - total_spend
        ),

        "Win Rate (%)": (
            total_wins / total_bids * 100
            if total_bids > 0 else 0
        ),

        "Impression Win Share (%)": (
            total_wins / total_impressions * 100
            if total_impressions > 0 else 0
        ),

        "CTR (%)": (
            total_clicks / total_wins * 100
            if total_wins > 0 else 0
        ),

        "CPC": (
            total_spend / total_clicks
            if total_clicks > 0 else np.nan
        ),

        "CPM": (
            total_spend / total_wins * 1000
            if total_wins > 0 else np.nan
        ),

        "Budget Utilization (%)": (
            total_spend / total_budget * 100
        ),

        "Estimated Click Value": total_value,

        "Estimated Net Value": net_value,

        "Estimated ROI (%)": (
            net_value / total_spend * 100
            if total_spend > 0 else np.nan
        ),

        "Mean Absolute Pacing Error": pacing_error
    }