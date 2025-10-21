# CAN Bus Anomaly Detection

## Project Vision and Objective

**Vision:** To develop a robust and reliable anomaly detection system for Controller Area Network (CAN) bus traffic, capable of identifying malicious and unexpected message patterns in real-time.

**Objective:** The primary objective is to implement and evaluate two distinct approaches for CAN bus anomaly detection:
1.  A **supervised classification model** that leverages expert-driven feature engineering to identify known attack types.
2.  An **unsupervised deep learning model (LSTM Autoencoder)** that learns the characteristics of normal CAN traffic to detect zero-day anomalies.

This project aims to compare the performance of these two approaches, highlighting the trade-offs between knowledge-based feature engineering and end-to-end deep learning for intrusion detection in automotive networks.

## Project Strategy and Rationale

### Two-Dataset Approach

This project utilizes a robust, two-dataset strategy to rigorously train and evaluate the different modeling techniques. This is a deliberate choice designed to simulate real-world scenarios and test the generalization capabilities of our models.

1.  **OTIDS Dataset (for Supervised Learning):** The OTIDS dataset is pre-labeled with specific, known attack types (DoS, Fuzzy, Impersonation). This makes it perfectly suited for training a **supervised model**, which acts like a signature-based system designed to recognize the exact patterns of attacks it has been trained on.

2.  **can-train-and-test Dataset (for Unsupervised Learning):** An unsupervised model must be trained exclusively on normal traffic to learn a baseline of correct behavior. The `can-train-and-test` dataset is structured for this purpose, providing a clean training set of normal data. This allows our unsupervised model to function as an **anomaly-based system**, whose strength is in detecting novel, zero-day attacks by identifying deviations from the established norm.

### Importance of the Strategy

This dual-dataset approach is critical for a comprehensive evaluation. It allows for **cross-dataset validation**, where a model trained on one dataset is tested against a completely different one. This is the ultimate test of a model's ability to generalize and perform in real-world conditions beyond the specific data it was trained on. By comparing the performance of both models across both datasets, we can draw meaningful conclusions about the trade-offs between supervised (signature-based) and unsupervised (anomaly-based) intrusion detection.

## Exploratory Data Analysis (EDA) and Key Findings

EDA was performed on the OTIDS dataset to identify statistical differences between normal and attack traffic. These findings are crucial for validating our feature engineering strategy.

### Feature Insight: Shannon Entropy

To help our models detect certain attacks, we engineer features that summarize the characteristics of the CAN message payloads. One of the most powerful features is **Shannon Entropy**.

*   **What it is:** Shannon Entropy is a measure of the uncertainty or randomness in data. A predictable, repetitive message payload (e.g., `00 01 00 01 00 01`) has very low entropy, while a random-looking payload (e.g., `d4 a6 e3 a9 23 aa`) has high entropy.
*   **The Formula:** It is calculated as: `H(X) = - Σ [ P(xᵢ) * log₂(P(xᵢ)) ]`, where `P(xᵢ)` is the probability of each unique byte appearing in the payload.
*   **Why it's important:** Normal CAN messages are often highly structured and have low entropy. In contrast, **Fuzzy Attacks**, which inject random garbage data, produce high-entropy payloads. This makes Shannon Entropy a highly effective feature for detecting this specific and common attack vector.

### Key EDA Findings

The visualizations generated in the `run_eda.py` notebook revealed several clear indicators of attack traffic:

1.  **CAN ID Frequency:** DoS (Denial of Service) attacks were clearly visible as a massive spike in the frequency of a single CAN ID, overwhelming the bus. In contrast, normal traffic showed a balanced and distributed frequency of IDs.

2.  **Inter-Arrival Time (IAT):** During a DoS attack, the time between messages for the targeted ID drops to near-zero. Our boxplots showed that the IAT for attacked IDs was significantly lower and less varied than for normal, periodic messages.

3.  **Payload Entropy:** The violin plots demonstrated that Fuzzy attacks had a significantly higher and more varied entropy distribution compared to the consistently low entropy of Normal, DoS, and Impersonation payloads. This confirms that entropy is a key feature for identifying fuzzing.

4.  **CAN ID Sequence:** The heatmap of normal traffic showed clear, strong patterns, indicating that certain messages predictably follow others. Attack traffic disrupts these patterns, and this disruption can be used as another feature for detection.

## Conclusion and Next Steps

The exploratory data analysis has successfully validated our initial hypothesis: there are clear, statistically significant differences between normal and malicious CAN bus traffic. The features identified during EDA, particularly Inter-Arrival Time and Shannon Entropy, are confirmed to be strong predictors of specific attack types.

This provides a solid foundation for the next phases of the project:

1.  **Complete Feature Engineering:** Implement the feature creation logic outlined.
2.  **Model Training:** Train and evaluate the supervised and unsupervised models as described in the project objectives.
