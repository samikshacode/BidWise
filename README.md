# BidWise — Intelligent Ad Bidding and CTR Prediction Platform

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-orange)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-green)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Functional-brightgreen)

## Project Overview

BidWise is an AI-powered advertising decision-support platform designed to predict advertisement click-through rates (CTR), optimize bidding decisions, and manage campaign budgets through intelligent budget pacing.

The platform combines machine learning, probability calibration, bid optimization, offline auction simulation, REST APIs, and interactive data visualization to demonstrate a data-driven approach to digital advertising.

Developed as an AI & ML internship project, BidWise provides an end-to-end implementation of an advertising optimization workflow.

## Live Demo

- **Live Application:** Deployment pending
- **GitHub Repository:** https://github.com/samikshacode/BidWise

## Key Features

- Machine learning-based click-through rate prediction.
- Logistic Regression and XGBoost model comparison.
- Sigmoid probability calibration.
- Memory-efficient sparse feature engineering.
- CTR-based dynamic bid optimization.
- Intelligent campaign budget pacing.
- Budget constraints and maximum bid enforcement.
- Offline auction simulation.
- Comparison of four bidding strategies.
- Interactive campaign performance dashboard.
- REST API integration using FastAPI.
- Downloadable campaign performance reports.

## Problem Statement

Digital advertising platforms must make bidding decisions while balancing advertisement relevance, click probability, campaign costs, and budget constraints.

Traditional fixed bidding strategies may fail to utilize campaign budgets effectively or allocate spending toward impressions with higher predicted click probabilities.

BidWise addresses these challenges by combining calibrated CTR predictions with dynamic bidding and budget pacing to improve campaign performance under simulated auction conditions.

## Project Objectives

- Predict the probability of an advertisement receiving a click.
- Calculate bids based on predicted CTR and advertiser-defined click value.
- Control campaign spending through budget pacing.
- Prevent campaign budget overspending.
- Evaluate bidding strategies using offline auction simulation.
- Provide an interactive interface for campaign configuration and analysis.

## Technology Stack

| Category | Technologies |
|---|--- |
| Programming Language | Python 3.12 |
| Data Processing | Pandas, NumPy, SciPy |
| Machine Learning | Scikit-learn, XGBoost |
| Feature Engineering | One-Hot Encoding, Feature Hashing |
| Probability Calibration | Sigmoid Calibration |
| Model Serialization | Joblib |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Data Visualization | Plotly, Matplotlib |
| Version Control | Git, GitHub |
| Deployment | Render (planned) |

## System Architecture

The system consists of six major components:

1. Data collection and preprocessing.
2. Feature engineering and CTR model training.
3. Probability calibration and model evaluation.
4. Bid optimization and budget pacing.
5. Offline auction simulation and campaign evaluation.
6. FastAPI backend and Streamlit dashboard.

### Application Workflow

```mermaid
flowchart TD
    A[Criteo Advertising Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Model Training]
    D --> E[Probability Calibration]
    E --> F[Saved CTR Model]
    F --> G[CTR Predictor]
    F --> H[Offline Replay Data Preparation]
    H --> I[Saved Auction Input]
    J[Streamlit Dashboard] <--> K[FastAPI Backend]
    K <--> G
    K <--> L[Bid Optimizer]
    K <--> M[Offline Auction Simulator]
    I --> M
    M <--> L
    M <--> N[Budget Pacer]
    M --> O[Campaign Metrics]
    O --> K
```

## Dataset

The project uses the Criteo advertising click-through rate prediction dataset.

| Attribute | Description |
|---|---|
| Dataset Records | 1,000,000 |
| Total Columns | 40 |
| Numerical Features | 13 |
| Categorical Features | 26 |
| Target Variable | Binary Click Label |
| Overall Click Rate | 25.49% |
| Model Development Sample | 200,000 records |
| Offline Evaluation Sample | 10,000 impressions |

### Data Preprocessing

- Missing value handling.
- Median imputation for numerical features.
- Numerical feature scaling.
- One-hot encoding for low-cardinality categorical features.
- Feature hashing for high-cardinality categorical features.
- Sparse feature representation.
- Stratified training, validation, and test splitting.

The original raw dataset is excluded from the GitHub repository due to its size. A lightweight sample dataset supports application demonstrations.

## Machine Learning Models

Two machine learning models were evaluated:

- Logistic Regression as a baseline model.
- XGBoost as the primary predictive model.

XGBoost was selected because of its stronger validation performance. Sigmoid calibration was applied to improve predicted probability reliability.

### Model Performance

| Evaluation Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| Validation ROC-AUC | 0.7332 | 0.7610 |
| Average Precision | 0.4844 | 0.5407 |
| Log Loss | 0.5209 | 0.4796 |
| Brier Score | 0.1691 | 0.1562 |

### Calibrated Model Performance

| Metric | Value |
|---|---:|
| ROC-AUC | 0.7657 |
| Average Precision | 0.5491 |
| Log Loss | 0.4755 |
| Brier Score | 0.1547 |

The calibrated metrics were measured on the calibration evaluation subset and are not presented as final held-out test results.

## Bid Optimization

The bidding engine calculates an impression-level bid using predicted click probability, advertiser-defined click value, and a budget pacing multiplier.

```text
Raw Bid = Predicted CTR × Value Per Click

Adjusted Bid = Raw Bid × Pacing Multiplier

Final Bid = Minimum of Adjusted Bid,
            Maximum Allowed Bid,
            Remaining Campaign Budget
```

The bidding engine supports fixed, random, and CTR-optimized bidding strategies.

## Budget Pacing

The budget pacing module monitors actual campaign spending against expected spending throughout the campaign duration.

It adjusts the bidding multiplier to reduce excessive early spending and improve campaign budget distribution.

Key functions include:

- Target spending calculation.
- Actual spending tracking.
- Remaining budget monitoring.
- Dynamic pacing multiplier calculation.
- Budget overspending prevention.

## Offline Auction Simulation

Four bidding strategies are evaluated under identical simulated auction conditions:

1. Fixed Bidding.
2. Random Bidding.
3. CTR Optimized Bidding.
4. CTR Optimized Bidding with Budget Pacing.

### Simulation Configuration

| Parameter | Value |
|---|---:|
| Total Impressions | 10,000 |
| Campaign Budget | INR 5,000 |
| Campaign Duration | 24 hours |
| Value Per Click | INR 10 |
| Maximum Bid | INR 5 |
| Fixed Bid | INR 1 |

### Strategy Comparison

| Metric | Fixed | Random | CTR Optimized | CTR + Pacing |
|---|---:|---:|---:|---:|
| Won Impressions | 2,534 | 3,527 | 3,589 | 3,886 |
| Total Clicks | 641 | 925 | 1,225 | 1,425 |
| CTR (%) | 25.30 | 26.23 | 34.13 | 36.67 |
| CPC (INR) | 2.84 | 5.41 | 4.08 | 3.51 |
| Total Spend (INR) | 1,822.95 | 4,999.93 | 4,999.85 | 4,999.94 |
| Budget Utilization (%) | 36.46 | 100.00 | 100.00 | 100.00 |
| Estimated Net Value (INR) | 4,587.05 | 4,250.07 | 7,250.15 | 9,250.06 |
| Estimated ROI (%) | 251.63 | 85.00 | 145.01 | 185.00 |

### Key Results

Compared with CTR-optimized bidding without pacing, the paced strategy achieved:

- **16.33% more clicks.**
- **14.03% lower cost per click.**
- **43.24% lower mean absolute pacing error.**
- **99.9988% campaign budget utilization.**
- **Zero budget overspending in the evaluated simulation.**

Fixed bidding achieved the lowest CPC and highest estimated ROI but utilized substantially less of the available budget.

All financial and campaign performance results represent offline simulation estimates rather than actual advertising revenue.

## Interactive Dashboard

The Streamlit dashboard provides five major sections:

### 1. Overview

Displays campaign performance indicators, bidding strategy comparisons, and spending trends.

### 2. Campaign Simulator

Allows users to configure campaign budgets, duration, click value, bid limits, and impression counts.

### 3. Bid Calculator

Calculates bids based on predicted CTR, pacing multiplier, remaining budget, and bidding strategy.

### 4. CTR Prediction

Generates advertisement click probabilities using the trained and calibrated machine learning model.

### 5. Model Performance

Displays model evaluation information and model comparison results.

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Service health and artifact availability |
| GET | `/model-info` | Model metadata |
| POST | `/predict` | Predict click probability |
| POST | `/bid` | Calculate an optimized bid |
| POST | `/simulate` | Execute campaign simulation |
| GET | `/results` | Retrieve saved simulation results |

Interactive Swagger API documentation is available at `/docs` when the backend is running.

## Project Structure

```text
BidWise/
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── sample/
│       └── demo_impressions.csv
│
├── models/
│   ├── final_ctr_model.joblib
│   └── model_metadata.json
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_ctr_model_training.ipynb
│   ├── 04_model_evaluation.ipynb
│   ├── 05_bid_optimization.ipynb
│   ├── 06_budget_pacing.ipynb
│   └── 07_auction_simulation.ipynb
│
├── src/
│   ├── features/
│   ├── models/
│   ├── bidding/
│   ├── pacing/
│   └── simulation/
│
├── results/
├── docs/
│   └── screenshots/
│
├── create_demo_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.12
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/samikshacode/BidWise.git
cd BidWise
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI Backend

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Backend URL:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs

### 5. Start the Streamlit Dashboard

Open a second terminal, activate the virtual environment, and run:

```bash
python -m streamlit run dashboard/app.py
```

Dashboard URL:

http://localhost:8501

Keep both terminals running while using the application.

## Deployment

The application is designed to support cloud deployment using Render.

The backend and frontend can be deployed as separate web services.

### Backend Build Command

```bash
pip install -r requirements.txt
```

### Backend Start Command

```bash
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

### Frontend Build Command

```bash
pip install -r requirements.txt
```

### Frontend Start Command

```bash
streamlit run dashboard/app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true
```

Configure the frontend environment variable `API_URL` with the deployed backend URL.

## Testing and Validation

The offline simulation includes validation checks for:

- Campaign budget constraints.
- Maximum bid limits.
- Auction win conditions.
- Non-negative campaign costs.
- Historical click accounting.
- Cumulative spending consistency.
- Budget overspending prevention.

Automated API regression testing and cloud deployment validation are planned.

## Limitations

- Auction market prices and campaign timestamps are synthetically generated.
- The platform performs offline auction simulation rather than live advertising exchange integration.
- Estimated ROI depends on the configured value per click.
- Budget pacing reduces early spending but does not guarantee spending will be distributed across the entire campaign duration.
- Results may vary with campaign configuration and simulation assumptions.

## Future Enhancements

- Adaptive budget pacing algorithms.
- Real advertising auction data integration.
- Reinforcement learning-based bid optimization.
- Uncertainty-aware bidding.
- Multi-campaign budget allocation.
- Real-time campaign monitoring.
- Database integration.
- User authentication.
- Expanded experimental evaluation for research publication.

## Author

**Samiksha Herwade**

B.Tech — Computer Engineering (Artificial Intelligence & Machine Learning)

AI & ML Internship Project

GitHub: https://github.com/samikshacode

## Acknowledgements

- Criteo for the advertising click-through rate dataset.
- Scikit-learn and XGBoost for machine learning frameworks.
- FastAPI for backend API development.
- Streamlit and Plotly for interactive visualization.

---

BidWise demonstrates the practical application of machine learning, probability calibration, intelligent bidding, budget management, and campaign analytics in digital advertising.