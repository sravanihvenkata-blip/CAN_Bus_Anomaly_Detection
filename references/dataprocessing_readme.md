The project uses two main datasets: OTIDS and can-train-and-test. The notebook handles each one separately to bring them into a consistent format. For performance, the notebook is
currently configured to process only a 10% subset of the data from each source file.

## OTIDS Dataset Processing

1. **Load Data**: It reads the raw data from `data/OTIDS/Attack_free_dataset.txt`.
2. **Parse**: The script processes the text file line by line, splitting each line into columns. It ensures each message has the correct number of data fields, padding or truncating as necessary.
3. **Structure**: It creates a Pandas DataFrame with columns for `timestamp`, `can_id`, `dlc` (Data Length Code), and the 8 data bytes (`data0` to `data7`).
4. **Label**: A `label` column is added with the value `attack_free` to identify these messages as normal traffic.
5. **Save**: The resulting DataFrame is saved in Parquet format to `data/attack_free.parquet`.

## can-train-and-test Dataset Processing

1. **Load Data**: It reads data from a CSV file, `data/can-train-and-test/.../attack-free-1.csv`.
2. **Structure**: It renames the `arbitration_id` column to `can_id` for consistency.
3. **Parse**: The `data_field` column, which contains the raw data payload as a single string, is split into eight separate `data` columns (`data0` to `data7`).
4. **Label**: A `label` column is added to identify the data's origin.
5. **Save**: The processed DataFrame is saved to `data/can_train_and_test.parquet`.

Currently, the notebook only processes "attack-free" data from both sources. The numerous other .parquet files in the data/ directory, which contain various attacks, were likely processed using a similar but more extensive script that handles all the different attack types.

---

## Raw Dataset Structures

Here is a more detailed breakdown of the structure of the two raw datasets before they are processed.

### OTIDS Dataset (`.txt` files)

The OTIDS dataset is provided in a space-separated text file format. Each line represents a single CAN message, with the data bytes already split into separate columns.

| Column Name (Assigned) | Example             | Description                                                              |
| :--------------------- | :------------------ | :----------------------------------------------------------------------- |
| `timestamp`            | `1500000000.000000` | The time at which the message was recorded, typically a Unix timestamp.  |
| `can_id`               | `02A0`              | The CAN Arbitration ID, which identifies the message type.               |
| `dlc`                  | `8`                 | Data Length Code: The number of data bytes in the payload (from 0 to 8). |
| `data0`                | `05`                | The first byte of the data payload.                                      |
| `data1`                | `21`                | The second byte of the data payload.                                     |
| `data2`                | `00`                | The third byte of the data payload.                                      |
| `data3`                | `00`                | The fourth byte of the data payload.                                     |
| `data4`                | `21`                | The fifth byte of the data payload.                                      |
| `data5`                | `00`                | The sixth byte of the data payload.                                      |
| `data6`                | `00`                | The seventh byte of the data payload.                                    |
| `data7`                | `00`                | The eighth byte of the data payload.                                     |

*Note: The preprocessing script ensures that each row has the correct number of columns, padding with `NaN` if any data bytes are missing.*

### can-train-and-test Dataset (`.csv` files)

The `can-train-and-test` dataset is provided in a CSV format. Unlike the OTIDS dataset, the data payload is contained within a single field as a concatenated string.

| Column Name (in CSV) | Example                | Description                                                              |
| :------------------- | :--------------------- | :----------------------------------------------------------------------- |
| `timestamp`          | `1.672531e+09`         | The time at which the message was recorded.                              |
| `arbitration_id`     | `043F`                 | The CAN Arbitration ID. This is renamed to `can_id` during preprocessing.|
| `data_field`         | `0000C80000270000`     | A single string containing all 8 data bytes concatenated together.     |
| `attack`             | `0` or `1`             | The label for the message. `0` for normal, `1` for attack.               |

*Note: The preprocessing script parses the `data_field` string into eight separate columns (`data0` through `data7`) to align its structure with the processed OTIDS data.*

---

## In-Depth: `can-train-and-test` Dataset Structure

This dataset is expertly structured to train and rigorously evaluate machine learning models for CAN bus anomaly detection. Its primary purpose is to test how well a model can generalize to **new vehicles** and **new types of attacks** that it wasn't exposed to during training.

### Directory Structure

The data is organized in a hierarchical structure:

```
can-train-and-test/
├── set_01/
├── set_02/
├── set_03/
└── set_04/
```

-   There are **four main sets**. Each set uses different car models as the "known" (training) vehicle and "unknown" (testing) vehicle.
    -   **Set 01**: Known = Impala, Unknown = Silverado
    -   **Set 02**: Known = Traverse, Unknown = Forester
    -   **Set 03**: Known = Silverado, Unknown = Forester
    -   **Set 04**: Known = Forester, Unknown = Traverse

### Training and Testing Scenarios

Inside each `set`, there are five sub-directories representing specific evaluation scenarios:

1.  `train_01/`
    -   **Purpose**: To train your machine learning model.
    -   **Contains**: A mix of normal (`attack-free-*.csv`) and various attack files (e.g., `DoS-1.csv`, `rpm-1.csv`) for the "known" vehicle.

2.  `test_01_known_vehicle_known_attack/`
    -   **Purpose**: To test the model's baseline performance on data that is very similar to the training data.

3.  `test_02_unknown_vehicle_known_attack/`
    -   **Purpose**: To test if the model can detect known attack types when they occur in a **different vehicle**.

4.  `test_03_known_vehicle_unknown_attack/`
    -   **Purpose**: To test if the model can detect **new, unseen attack types** when they occur in the original vehicle. The attack files in this directory (e.g., `fuzzing-3.csv`, `interval-3.csv`) are different from the attack types in the `train_01` directory.

5.  `test_04_unknown_vehicle_unknown_attack/`
    -   **Purpose**: This is the most challenging scenario. It tests if the model can detect new attack types occurring in a new vehicle.

### Data Format

-   All data is in **CSV format**.
-   The filenames themselves indicate the type of data (e.g., `attack-free`, `DoS`, `fuzzing`).
-   As noted in the `README`, the data is pre-labeled: attack frames are marked with a `1` and normal frames with a `0`.

---

## CAN Message Data Explained

Each row in the CSV files represents a single message (a "frame") captured from the vehicle's CAN bus. Here is a breakdown of the columns:

| Column | Example | Explanation |
| :--- | :--- | :--- |
| **`timestamp`** | `1.672531e+09` | This is a Unix timestamp, representing the exact moment the message was captured. It's the number of seconds since January 1, 1970. | 
| **`arbitration_id`** | `0C1` | Also known as the **CAN ID**, this is a hexadecimal value that serves as the message's identifier. It dictates the message's priority and what kind of information it contains. |
| **`data_field`** | `3000000430000004` | This is the **data payload** of the message. It's a string of hexadecimal characters representing up to 8 bytes of data. This is the actual information being communicated. |
| **`attack`** | `0` | This is the **label** for the message. A value of `0` means it is a **normal**, legitimate message. If it were an attack, this column would have a value of `1`. |