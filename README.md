# QueueWise — Contact Center Workforce Management & Queue Simulation

<div align="center">

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Registry-0194E2.svg?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests: Pytest](https://img.shields.io/badge/tests-pytest-blue.svg?logo=pytest&logoColor=white)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

> **Closed-loop contact center operations platform combining LightGBM arrival forecasting, Erlang-C staffing calculus for 80/30 SLAs with shrinkage, and a pure Python discrete-event simulator modeling caller impatience and abandonment.**

---

## 📖 Executive Summary & Value Proposition

**`queuewise`** is a production-grade, end-to-end machine learning system built with strict engineering discipline, reproducible pipelines, and enterprise MLOps best practices. It bridges the gap between theoretical statistical rigor and high-availability operational microservices.

## 📞 Core Methodologies & Queueing Theory

### 1. Call Arrival Forecasting
- LightGBM forecaster modeling intraday diurnal curves, day-of-week seasonality, and marketing campaign spikes, evaluated against naive seasonal profiles.

### 2. Erlang-C Staffing Calculus
- Solves for minimum required agents $c$ to hit target service levels (e.g. 80% answered within 30 seconds):
$$P(	ext{Wait} > 0) = rac{rac{A^c}{c!} rac{c}{c - A}}{\sum_{k=0}^{c-1} rac{A^k}{k!} + rac{A^c}{c!} rac{c}{c - A}}$$
- Automatically incorporates agent shrinkage factor (breaks, PTO, training).

### 3. Discrete-Event Simulator (DES) with Abandonment
- Pure Python $M/M/c$ discrete-event event loop (~90 LOC, zero external simulation dependencies) modeling finite caller patience hazard distributions.
- Demonstrates where theoretical Erlang-C flatters lean schedules, alerting planners when abandonment exceeds 5%.

## 📊 Architecture & Pipeline

```mermaid
flowchart LR
    Hist[Call Volume Telemetry] --> Fore[LightGBM Arrival Forecaster]
    Fore --> Erlang[Erlang-C Staffing Engine<br/>80/30 Target + Shrinkage]
    Erlang --> DES[Discrete-Event Simulator<br/>M/M/c + Abandonment]
    DES --> Valid[SLA & Abandonment Risk Validator]
    Valid --> API[FastAPI :8190] --> UI[Streamlit Heatmap & What-If :8691]
```

## 🛠️ Tech Stack & Engineering Standards
- **Core Engine:** Python 3.12, NumPy, SciPy, Pandas, LightGBM
- **Serving & UI:** FastAPI, Streamlit, MLflow
- **Testing:** Pytest verification of Erlang-C asymptotic agreement with DES as patience $	o \infty$


---

## 🚀 Quickstart & Setup Guide

### 1. Prerequisites & Environment Setup
Using **[uv](https://docs.astral.sh/uv/)** for lightning-fast, reproducible dependency resolution:

```bash
# Clone the repository
git clone https://github.com/jackson-marcus/queuewise.git
cd queuewise

# Install dependencies and pre-commit hooks
uv sync --group dev
```

### 2. Run Test Suite & Code Quality Checks
```bash
# Run unit & integration tests with coverage
uv run pytest --cov

# Run ruff linter and formatting checks
uv run ruff check .
uv run ruff format --check .
```

### 3. Launch Services Locally
```bash
# Start FastAPI REST API (listening on port :8190)
make api
# Or: uv run uvicorn queuewise.api.main:app --reload --port 8190

# Start interactive Streamlit dashboard (listening on port :8691)
make ui

# Launch local MLflow Experiment Tracking UI (listening on port :5020)
make mlflow
```

### 4. Run with Docker Compose
```bash
# Spin up the complete microservice stack
docker compose up --build
```

---

## 📂 Repository Layout

```
queuewise/
├── .github/workflows/ci.yml       # GitHub Actions CI pipeline (lint, test, build)
├── configs/                      # Configuration files and hyperparameters
├── data/                         # Data directory (raw, interim, processed)
├── scripts/                      # Data generators and operational scripts
├── src/queuewise/               # Core Python package
│   ├── api/                      # FastAPI routes, schemas, and endpoints
│   ├── models/                   # Statistical models, ML algorithms, and estimators
│   ├── ui/                       # Streamlit interactive application
│   └── settings.py               # Centralized configuration & environment loader
├── tests/                        # Comprehensive Pytest suite
├── docker-compose.yml            # Multi-service container orchestration
├── Dockerfile                    # Container definition for API service
├── Makefile                      # Standardized project tasks
└── pyproject.toml                # Pinned dependencies and tool configs
```

---

## 👤 Author & Contact

**Jackson Marcus**
- **Email:** [jackson.marcus.work@gmail.com](mailto:jackson.marcus.work@gmail.com)
- **Upwork:** [Jackson Marcus on Upwork](https://www.upwork.com/freelancers/~012235717501ad9c7b)
- **GitHub:** [@jackson-marcus](https://github.com/jackson-marcus)

*Available for machine learning engineering, MLOps, data science, and AI system architecture consulting and contract engagements.*

