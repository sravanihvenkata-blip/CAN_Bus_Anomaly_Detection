# CAN Bus Anomaly Detection

## Project Vision and Objective

**Vision:** To develop a robust and reliable anomaly detection system for Controller Area Network (CAN) bus traffic, capable of identifying malicious and unexpected message patterns in real-time.

**Objective:** The primary objective is to implement and evaluate two distinct approaches for CAN bus anomaly detection:
1.  A **supervised classification model** that leverages expert-driven feature engineering to identify known attack types.
2.  An **unsupervised deep learning model (LSTM Autoencoder)** that learns the characteristics of normal CAN traffic to detect zero-day anomalies.

This project aims to compare the performance of these two approaches, highlighting the trade-offs between knowledge-based feature engineering and end-to-end deep learning for intrusion detection in automotive networks.

## Dataset Acquisition and Preprocessing

The project will utilize two publicly available datasets:

1.  **OTIDS (Offensive-Defensive-Oriented Tiny Intrusion Dataset):** Contains a mix of normal and attack traffic.
    https://ocslab.hksecurity.net/Dataset/CAN-intrusion-dataset
2.  **can-train-and-test:** A dataset specifically created for training and testing CAN intrusion detection systems.
    https://data.dtu.dk/articles/dataset/can-train-and-test/24805533?file=43632393

**Steps:**

1.  **Download Datasets:** Acquire the datasets from their respective sources.
2.  **Parsing:** Develop parsers to read the raw CAN message data from the log files. Each message will be parsed to extract the following fields:
    *   Timestamp
    *   CAN ID
    *   Data Payload
3.  **Merging and Synchronization:**
    *   Merge the datasets into a unified format.
    *   Synchronize the timestamps to ensure a consistent time series of CAN messages.
4.  **Labeling:** Label the data based on the provided attack information. This will be crucial for the supervised learning approach.

## Feature Engineering (Approach 1)

This approach focuses on creating meaningful features from the raw CAN data.

**Steps:**

1.  **Inter-message Arrival Times (IAT):**
    *   Calculate the time difference between consecutive messages for each CAN ID.
    *   Compute statistical features (mean, std, min, max) of IAT within a sliding window.
2.  **CAN ID Sequence Modeling:**
    *   Model the sequence of CAN IDs to capture the expected order of messages.
    *   Use n-grams to represent the sequence of CAN IDs within a sliding window.
3.  **Sliding Window Aggregation:**
    *   Create a sliding window of a fixed size (e.g., 100 messages).
    *   For each window, compute aggregated features, such as:
        *   Frequency of each CAN ID.
        *   Statistical properties of the data payload.
        *   IAT features.

## Modeling Strategy (Approach 1 - Supervised Classification)

**Model:** Random Forest or XGBoost classifier.

**Steps:**

1.  **Training:**
    *   Train the classifier on the pre-processed and feature-engineered training data.
    *   The classifier will learn the relationship between the engineered features and the labeled attack types.
2.  **Evaluation:**
    *   Evaluate the model on the predefined test splits.
    *   The focus will be on the model's ability to generalize to unseen data.

## Modeling Strategy (Approach 2 - Unsupervised Deep Learning)

**Model:** LSTM Autoencoder.

**Steps:**

1.  **Training:**
    *   Train the LSTM Autoencoder exclusively on normal CAN traffic.
    *   The model will learn to reconstruct the normal sequence of CAN messages.
2.  **Anomaly Detection:**
    *   For a new sequence of CAN messages, calculate the reconstruction error.
    *   A high reconstruction error indicates a deviation from the learned normal behavior, and thus, an anomaly.
    *   A threshold will be determined to classify a sequence as an anomaly.

## Evaluation Metrics

The performance of both models will be evaluated using a comprehensive set of metrics:

*   **Precision:** The ratio of correctly predicted positive observations to the total predicted positive observations.
*   **Recall (Sensitivity):** The ratio of correctly predicted positive observations to all observations in the actual class.
*   **F1-Score:** The weighted average of Precision and Recall.
*   **AUC-ROC:** The Area Under the Receiver Operating Characteristic Curve, which provides an aggregate measure of performance across all possible classification thresholds.
*   **Confusion Matrix:** A table used to describe the performance of a classification model on a set of test data for which the true values are known.

These metrics will be calculated for each of the different test splits to assess the models' performance in various scenarios.

## Dependencies

**Python Libraries:**

*   `pandas`: For data manipulation and analysis.
*   `numpy`: For numerical operations.
*   `scikit-learn`: For machine learning algorithms (Random Forest, XGBoost) and evaluation metrics.
*   `tensorflow` or `pytorch`: For implementing the LSTM Autoencoder.
*   `matplotlib` and `seaborn`: For data visualization.

## Deliverables

1.  **Jupyter Notebooks:**
    *   A notebook for data preprocessing and feature engineering.
    *   A notebook for the supervised classification approach.
    *   A notebook for the unsupervised deep learning approach.
2.  **Performance Analysis Report:**
    *   A detailed report comparing the performance of the two models.
    *   The report will include the evaluation metrics, confusion matrices, and a discussion of the results.
3.  **Saved Model Files:**
    *   The trained supervised classifier model.
    *   The trained LSTM Autoencoder model.


## References

1. * CAN data format: https://www.csselectronics.com/cdn/shop/files/raw-can-bus-data-j1939-asammdf-canedge.png
   * https://www.csselectronics.com/pages/can-bus-simple-intro-tutorial


#### Above mentioned approaches and evaluation metrics are still the initial idea, the end approaches might vary as the implementation evolve and also how the model responds on the data