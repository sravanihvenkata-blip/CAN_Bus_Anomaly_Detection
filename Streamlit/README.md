# CAN Bus Anomaly Detection Dashboard

This Streamlit application visualizes the Hybrid Anomaly Detection System developed for the project.

## Features
1.  **Data Overview:** Explore the training and testing datasets.
2.  **Feature Visualization:** View statistical distributions of key features (Frequency, Volatility, New IDs) across attack types.
3.  **Model Inference:** Run a live training and detection pipeline using Isolation Forest, LOF, and Heuristic Logic.

## How to Run
From the project root directory:

```bash
streamlit run Streamlit/run.py
```

## Requirements
- Python 3.8+
- streamlit
- pandas
- scikit-learn
- seaborn
- matplotlib
