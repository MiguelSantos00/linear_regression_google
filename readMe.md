# Linear Regression Machine Learning Project

This project is based on Google's Machine Learning course, focusing on implementing linear regression models to predict taxi fares based on trip data.

## Overview

The project demonstrates:
- Building simple and multi-feature linear regression models using Keras
- Training models with different hyperparameters
- Comparing model performance using RMSE (Root Mean Squared Error)
- Visualizing training metrics and predictions

## Requirements

**Python Version:** 3.10

## Setup

1. Create a virtual environment:
```bash
py -3.10 -m venv .venv
```

2. Activate the virtual environment:
```bash
.venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install google-ml-edu==0.1.3 keras~=3.8.0 matplotlib~=3.10.0 numpy~=2.0.0 pandas~=2.2.0 tensorflow~=2.18.0 plotly
```

## Project Structure

- `import_dataset.py` - Loads and prepares the taxi fare dataset
- `model.py` - Defines and trains linear regression models
- `results.py` (in ml_edu package) - Visualization utilities for comparing experiments

## Models

### Experiment 1: Single Feature Model
- **Input:** `TRIP_MILES`
- **Output:** Predicted fare
- **Hyperparameters:**
  - Learning rate: 0.001
  - Epochs: 20
  - Batch size: 50

### Experiment 3: Multi-Feature Model
- **Inputs:** `TRIP_MILES`, `TRIP_MINUTES`
- **Output:** Predicted fare
- **Hyperparameters:** Same as Experiment 1

## Running the Project

```bash
python model.py

python validate.py
```

This will:
1. Train both models
2. Display training metrics (RMSE over epochs)
3. Show prediction plots comparing actual vs predicted fares
4. Compare both experiments side-by-side
5. Print model weights and bias

## Key Concepts

- **Linear Regression:** Predicting continuous values using weighted features
- **RMSE:** Metric measuring prediction accuracy (lower is better)
- **Hyperparameters:** Learning rate, batch size, and number of epochs
- **Multi-feature learning:** Using multiple input features to improve predictions
