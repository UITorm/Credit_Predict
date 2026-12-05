# Credit Default Prediction

[English](README.md) | [中文](README.zh.md)

A machine learning project for loan default risk prediction. Built on ~800,000 real credit records, covering the complete data science pipeline from raw data cleaning to a deployable model.

---

## Overview

Credit default is one of the core risks faced by financial institutions. This project builds a machine learning model that predicts the default probability of loan applicants at the approval stage, providing data-driven decision support for pre-loan risk control.

---

## Data

| Item | Description |
|------|-------------|
| Source | Alibaba Tianchi Credit Default Dataset |
| Raw size | 800,000 rows × 47 columns (46 features + 1 target `isDefault`) |
| Cleaned size | 766,086 rows × 61 columns |
| Target | `isDefault` (0 = non-default, 1 = default) |
| Default rate | ~19.91% |
| Feature groups | Loan information, credit assessment, user profile, behavioral features, anonymous features (n0-n14) |

---

## Environment

### Option 1: pip

```bash
pip install -r dashboard/requirements.txt
```

### Option 2: conda

```bash
conda create -n credit python=3.12
conda activate credit
pip install -r dashboard/requirements.txt
```

---

## Usage

### Interactive Dashboard

Live demo: https://zh-lee-credit-predict.streamlit.app/ (Streamlit Community Cloud)

Note: the Strategy Simulation page may take a while to load on first visit (it computes predictions on the full test set).

The dashboard is available in English (default) and Chinese; switch languages with the toggle at the top of the sidebar.

#### Pages

| Page | Function |
|------|----------|
| **Strategy Simulation** | Adjust the threshold slider to observe real-time Recall / Precision changes and expected loss estimation |
| **Model Overview** | Key metric cards, feature importance, optimization history, confusion matrix |
| **Single Prediction** | Manually enter loan details for instant default probability and decision recommendation |
| **Batch Analysis** | Upload a CSV file to batch predict and download results |

### Load the model for inference

```python
import joblib
import pandas as pd

model_dict = joblib.load('dashboard/models/final_xgb.pkl')
xgb = model_dict['xgb']
threshold = model_dict.get('threshold', 0.558)

# X: DataFrame with the 21 model features
proba = xgb.predict_proba(X)[:, 1]
prediction = (proba >= threshold).astype(int)
```
