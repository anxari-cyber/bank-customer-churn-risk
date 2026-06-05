# Bank Customer Churn Risk (LightGBM)

LightGBM-based bank customer churn risk prediction

## Overview

This project demonstrates a simple LightGBM model to predict whether bank customers are likely to stay or leave. It includes synthetic data generation, model training and evaluation, feature importance output, and a small `assess_risk()` utility to score individual customer profiles.

## Quick start

1. Create a Python environment (recommended):

```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS / Linux
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the example:

```bash
python main.py
```

## Files

- `main.py` — data generation, model training, evaluation, and risk scoring examples
- `requirements.txt` — Python package dependencies

## Usage

Modify the `test_cases` in `main.py` or call `assess_risk(...)` to score custom profiles. Integrate the model into a service or persist the trained model with `joblib` for production use.

## License

This project is provided under the MIT License. See `LICENSE`.
