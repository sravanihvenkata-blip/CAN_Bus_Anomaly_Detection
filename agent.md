# Agent Implementation Instructions

## Objective

Your task is to implement the CAN bus anomaly detection project as outlined in the `README.md` file. You will use the provided datasets, implement the two modeling approaches, and evaluate their performance.

## Instructions

1.  **Environment Setup:**
    *   Create a Python virtual environment.
    *   Install the dependencies listed in the `README.md` file.

2.  **Data Acquisition and Preprocessing:**
    *   Download the OTIDS and can-train-and-test datasets.
    *   Implement the parsing, merging, and synchronization steps as described in the `README.md`.
    *   Create a Jupyter Notebook to document and execute this process.

3.  **Approach 1: Supervised Classification:**
    *   Implement the feature engineering steps in a new Jupyter Notebook.
    *   Train a Random Forest or XGBoost classifier.
    *   Evaluate the model using the specified metrics.
    *   Save the trained model.

4.  **Approach 2: Unsupervised Deep Learning:**
    *   Implement the LSTM Autoencoder in a new Jupyter Notebook.
    *   Train the model on normal traffic.
    *   Implement the anomaly detection logic using reconstruction error.
    *   Evaluate the model and save it.

5.  **Performance Analysis:**
    *   Create a final Jupyter Notebook to compare the performance of the two models.
    *   Generate visualizations and a summary of the results.

6.  **Code and Documentation:**
    *   Ensure all code is well-commented and follows best practices.
    *   Make sure the Jupyter Notebooks are clean and easy to follow.
