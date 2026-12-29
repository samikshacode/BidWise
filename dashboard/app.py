
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests


import os

try:
    API_URL = st.secrets.get(
        "API_URL",
        os.getenv(
            "API_URL",
            "http://127.0.0.1:8000"
        )
    )
except FileNotFoundError:
    API_URL = os.getenv(
        "API_URL",
        "http://127.0.0.1:8000"
    )

API_URL = API_URL.rstrip("/")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"


st.set_page_config(
    page_title="BidWise",
    page_icon="📊",
    layout="wide"
)


st.markdown("""
<style>
    .stApp {
        font-family: Arial, sans-serif;
    }

    div[data-testid="stMetric"] {
        border: 1px solid #64748b55;
        padding: 18px;
        border-radius: 12px;
    }

    .block-container {
        padding-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)
def make_json_serializable(obj):
    """Convert NumPy and Pandas values into JSON-safe Python values."""

    if isinstance(obj, dict):
        return {
            str(key): make_json_serializable(value)
            for key, value in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]

    if isinstance(obj, np.ndarray):
        return make_json_serializable(obj.tolist())

    if isinstance(obj, np.generic):
        return make_json_serializable(obj.item())

    if obj is None or obj is pd.NA or obj is pd.NaT:
        return None

    if isinstance(obj, float) and not np.isfinite(obj):
        return None

    return obj


def api_request(endpoint, method="GET", payload=None):
    """Send JSON-safe requests to the FastAPI backend."""

    # Support existing dashboard calls
    if isinstance(method, dict):
        original_payload = method

        method = payload if isinstance(payload, str) else "POST"
        payload = original_payload

    if method is None:
        method = "POST" if payload is not None else "GET"

    url = f"{API_URL}/{endpoint.lstrip('/')}"

    try:
        if method.upper() == "GET":
            response = requests.get(
                url,
                timeout=120
            )

        elif method.upper() == "POST":
            safe_payload = make_json_serializable(payload)

            response = requests.post(
                url,
                json=safe_payload,
                timeout=120
            )

        else:
            st.error(f"Unsupported HTTP method: {method}")
            return None

        response.raise_for_status()

        return response.json()

    except requests.exceptions.ConnectionError:
        st.error(
            "Unable to connect to FastAPI. "
            "Please make sure the backend is running."
        )

    except requests.exceptions.Timeout:
        st.error("API request timed out.")

    except requests.exceptions.HTTPError as error:
        st.error(f"API Error: {error}")

        if error.response is not None:
            st.error(error.response.text)

    except (TypeError, ValueError) as error:
        st.error(f"Data conversion error: {error}")

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")

    return None



def display_comparison(df):

    st.subheader("Bidding Strategy Comparison")

    st.dataframe(
        df.round(4),
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            df,
            x="Strategy",
            y="Total Clicks",
            color="Strategy",
            title="Total Clicks by Strategy",
            text_auto=True
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            df,
            x="Strategy",
            y="CPC",
            color="Strategy",
            title="Cost Per Click (INR)",
            text_auto=".2f"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:

        fig = px.bar(
            df,
            x="Strategy",
            y="CTR (%)",
            color="Strategy",
            title="Click-Through Rate"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    with col4:

        fig = px.bar(
            df,
            x="Strategy",
            y="Budget Utilization (%)",
            color="Strategy",
            title="Budget Utilization"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        label="Download Performance Report",
        data=df.to_csv(index=False),
        file_name="bidwise_performance.csv",
        mime="text/csv"
    )


# Sidebar

st.sidebar.title("📊 BidWise")

st.sidebar.caption(
    "AI-Powered Advertising Optimization"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Campaign Simulator",
        "Bid Calculator",
        "CTR Prediction",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Offline simulation using synthetic auction prices."
)


# Page 1: Overview

if page == "Overview":

    st.title("BidWise — Campaign Overview")

    st.caption(
        "Machine learning powered CTR prediction, "
        "bid optimization and budget pacing."
    )

    data = api_request("/results")

    if data:

        df = pd.DataFrame(data)

        paced = df.loc[
            df["Strategy"] == "CTR Optimized + Pacing"
        ].iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Clicks",
            f"{paced['Total Clicks']:,.0f}"
        )

        c2.metric(
            "CTR",
            f"{paced['CTR (%)']:.2f}%"
        )

        c3.metric(
            "Cost Per Click",
            f"₹{paced['CPC']:.2f}"
        )

        c4.metric(
            "Budget Utilization",
            f"{paced['Budget Utilization (%)']:.4f}%"
        )

        st.divider()

        display_comparison(df)

        st.subheader("Campaign Spending Performance")

        files = {
            "Fixed Bidding": "fixed_bidding_results.csv",
            "Random Bidding": "random_bidding_results.csv",
            "CTR Optimized": "optimized_bidding_results.csv",
            "CTR Optimized + Pacing": "paced_bidding_results.csv"
        }

        fig = go.Figure()

        target = None

        for name, filename in files.items():

            path = RESULTS_DIR / filename

            if path.exists():

                results = pd.read_csv(path)

                fig.add_trace(go.Scatter(
                    x=results["elapsed_time"],
                    y=results["cumulative_spend"],
                    mode="lines",
                    name=name
                ))

                target = results

        if target is not None:

            fig.add_trace(go.Scatter(
                x=target["elapsed_time"],
                y=target["target_spend"],
                mode="lines",
                name="Target Spend",
                line=dict(dash="dash")
            ))

        fig.update_layout(
            xaxis_title="Campaign Hour",
            yaxis_title="Cumulative Spend (INR)",
            height=500
        )

        st.plotly_chart(fig, use_container_width=True)


# Page 2: Campaign Simulator

elif page == "Campaign Simulator":

    st.title("Campaign Simulator")

    st.write(
        "Configure an advertising campaign and "
        "compare four bidding strategies."
    )

    with st.form("campaign_configuration"):

        col1, col2, col3 = st.columns(3)

        with col1:

            budget = st.number_input(
                "Campaign Budget (INR)",
                min_value=100.0,
                value=5000.0,
                step=100.0
            )

            duration = st.number_input(
                "Campaign Duration (Hours)",
                min_value=1,
                value=24
            )

        with col2:

            value_per_click = st.number_input(
                "Value Per Click (INR)",
                min_value=0.0,
                value=10.0
            )

            max_bid = st.number_input(
                "Maximum Bid (INR)",
                min_value=0.0,
                value=5.0
            )

        with col3:

            fixed_bid = st.number_input(
                "Fixed Bid (INR)",
                min_value=0.0,
                value=1.0
            )

            impressions = st.slider(
                "Auction Impressions",
                min_value=100,
                max_value=10000,
                value=10000,
                step=100
            )

        submitted = st.form_submit_button(
            "Run Auction Simulation",
            type="primary"
        )

    if submitted:

        payload = {
            "total_budget": budget,
            "campaign_duration": duration,
            "value_per_click": value_per_click,
            "max_bid": max_bid,
            "fixed_bid": fixed_bid,
            "total_impressions": impressions,
            "random_seed": 42
        }

        with st.spinner("Running auction simulation..."):

            result = api_request(
                "/simulate",
                payload
            )

        if result:

            st.session_state["simulation_result"] = result

    if "simulation_result" in st.session_state:

        result = st.session_state["simulation_result"]

        st.success("Auction simulation completed!")

        st.caption(
            f"Displayed results use a campaign budget of "
            f"₹{result['configuration']['total_budget']:,.2f}."
        )

        comparison = pd.DataFrame(
            result["comparison"]
        )

        spending = pd.DataFrame(
            result["spending"]
        )

        display_comparison(comparison)

        fig = px.line(
            spending,
            x="elapsed_time",
            y="cumulative_spend",
            color="Strategy",
            title="Campaign Budget Spending"
        )

        config = result["configuration"]

        fig.add_trace(go.Scatter(
            x=[0, config["campaign_duration"]],
            y=[0, config["total_budget"]],
            name="Target Spend",
            mode="lines",
            line=dict(dash="dash")
        ))

        st.plotly_chart(fig, use_container_width=True)

        fig = px.line(
            spending,
            x="elapsed_time",
            y="cumulative_clicks",
            color="Strategy",
            title="Cumulative Click Performance"
        )

        st.plotly_chart(fig, use_container_width=True)


# Page 3: Bid Calculator

elif page == "Bid Calculator":

    st.title("Real-Time Bid Calculator")

    col1, col2 = st.columns(2)

    with col1:

        ctr = st.slider(
            "Predicted CTR (%)",
            0.0, 100.0, 25.0
        )

        value = st.number_input(
            "Value Per Click (INR)",
            min_value=0.0,
            value=10.0
        )

        multiplier = st.slider(
            "Pacing Multiplier",
            0.0, 1.5, 1.0
        )

    with col2:

        max_bid = st.number_input(
            "Maximum Bid (INR)",
            min_value=0.0,
            value=5.0
        )

        remaining = st.number_input(
            "Remaining Budget (INR)",
            min_value=0.0,
            value=5000.0
        )

        strategy = st.selectbox(
            "Bidding Strategy",
            ["optimized", "fixed", "random"]
        )

        fixed_bid = st.number_input(
            "Fixed Bid (INR)",
            min_value=0.0,
            value=1.0
        )

    if st.button("Calculate Bid", type="primary"):

        payload = {
            "predicted_ctr": ctr / 100,
            "value_per_click": value,
            "max_bid": max_bid,
            "remaining_budget": remaining,
            "pacing_multiplier": multiplier,
            "strategy": strategy,
            "fixed_bid": fixed_bid
        }

        result = api_request("/bid", payload)

        if result:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Raw Bid",
                f"₹{result['raw_bid']:.4f}"
            )

            c2.metric(
                "Final Bid",
                f"₹{result['final_bid']:.4f}"
            )

            c3.metric(
                "Bid Status",
                "Allowed" if result["bid_allowed"]
                else "Rejected"
            )

            st.json(result)


# Page 4: CTR Prediction

elif page == "CTR Prediction":

    st.title("Advertisement CTR Prediction")

    st.write(
        "Select a sample impression to predict "
        "its probability of receiving a click."
    )

    @st.cache_data
    def load_samples():

        return pd.read_csv(
            PROJECT_ROOT / "data" / "sample" / "demo_impressions.csv",
            nrows=1000
        )

    try:

        samples = load_samples()

        index = st.number_input(
            "Select Impression Index",
            min_value=0,
            max_value=len(samples) - 1,
            value=0
        )

        sample = samples.iloc[int(index)]

        features = sample.drop(
            labels=["target"]
        )

        st.dataframe(
            features.to_frame("Feature Value"),
            use_container_width=True
        )

        if st.button("Predict CTR", type="primary"):

            feature_dict = {
                key: None if pd.isna(value) else value
                for key, value in features.items()
            }

            result = api_request(
                "/predict",
                {"features": feature_dict}
            )

            if result:

                probability = result["predicted_ctr"]

                st.metric(
                    "Predicted Click Probability",
                    f"{probability * 100:.2f}%"
                )

                st.progress(probability)

                st.write(
                    "Historical click label:",
                    int(sample["target"])
                )

                st.caption(
                    "This is a functional demonstration, "
                    "not independent model evaluation."
                )

    except FileNotFoundError:

        st.error("Advertising dataset not found.")


# Page 5: Model Performance

elif page == "Model Performance":

    st.title("CTR Model Performance")

    metadata = api_request("/model-info")

    if metadata:

        st.subheader("Model Information")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Model",
            metadata.get("model_name", "XGBoost")
        )

        c2.metric(
            "Calibration",
            metadata.get("calibration_method", "Sigmoid")
        )

        c3.metric(
            "Input Features",
            metadata.get("number_of_features", 39)
        )

        metrics = metadata.get("test_metrics", {})

        st.subheader("Held-Out Test Metrics")

        if metrics:

            columns = st.columns(len(metrics))

            for column, (name, value) in zip(
                columns, metrics.items()
            ):

                column.metric(
                    name,
                    f"{float(value):.4f}"
                )

        comparison_path = (
            RESULTS_DIR / "final_model_comparison.csv"
        )

        if comparison_path.exists():

            st.subheader("Model Comparison")

            comparison = pd.read_csv(
                comparison_path,
                index_col=0
            )

            st.dataframe(
                comparison.round(6),
                use_container_width=True
            )

        with st.expander("Complete Model Metadata"):

            st.json(metadata)


st.divider()

st.caption(
    "BidWise v1.0 | AI-Powered Advertising Optimization | "
    "Offline Research and Simulation Platform"
)
