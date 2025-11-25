"""
Applying Decision Tree supervised ML on the Anomaly Attack
data.
"""
import sys
from typing import Any
from pathlib import Path
import multiprocessing as mp
from pydantic import BaseModel
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
import joblib


try:
    from ..utils import logger
    from ..utils import config_loader
    from decision_tree_schema import \
        Metrics, Evaluation, Features, Model, InputData, MainColumns, OutPuts
    from can_data import CANDataCatalog, classify_from_path
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.utils import config_loader
    from src.models.decision_tree_schema import \
        Metrics, Evaluation, Features, Model, InputData, MainColumns, OutPuts
    from src.models.can_data import CANDataCatalog, classify_from_path


BASE_DIR: Path = Path(__file__).resolve().parents[2]


class Cfg(BaseModel):
    """Configuration of the model"""
    data: InputData
    model: Model
    features: Features
    out_paths: OutPuts
    main_columns: MainColumns
    evaluation: Evaluation


class CanBusDTree:
    """Apply Decision tree on the data"""
    def __init__(self, cfg: Cfg, log: logger.logging.Logger
                 ) -> None:
        self.cfg = cfg
        self.log = log

    def model_decision_tree(self) -> None:
        """Call all"""
        train_file_df, test_file_df = self.get_data_info()
        train_df: pd.DataFrame = self.prepare_datasets(train_file_df)
        dt_model = self.fit_decision_tree(train_df)
        test_df: pd.DataFrame = self.prepare_datasets(test_file_df)
        self.evaluate_decision_tree(test_df, dt_model)

    def evaluate_decision_tree(self, test_df: pd.DataFrame, model) -> None:
        """Evaluate the model"""
        x_test = test_df.drop(columns=['attack'])
        y_test = test_df['attack']

        y_pred = model.predict(x_test)
        report = classification_report(y_test, y_pred)
        msg: str = f"Metrics from Decision Tree ML model:\n{report}"
        self.log.info(msg)

    def fit_decision_tree(self, train_df: pd.DataFrame) -> Any:
        """Train the decision tree model"""

        x_train: pd.DataFrame = train_df.drop(columns=['attack'])
        y_train: pd.Series = train_df['attack']

        weights = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y_train),
            y=y_train
            )

        dt_model = DecisionTreeClassifier(
            criterion=self.cfg.model.criterion,
            max_depth=self.cfg.model.max_depth,
            min_samples_split=self.cfg.model.min_samples_split,
            min_samples_leaf=self.cfg.model.min_samples_leaf,
            random_state=self.cfg.model.random_state,
            class_weight={0: weights[0], 1: weights[1]}
            )

        self.log.info("Training Decision Tree model...")
        dt_model.fit(x_train, y_train)
        self.log.info("Training completed.")

        model_path = BASE_DIR / self.cfg.out_paths.model_save_path
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dt_model, model_path)
        self.log.info(f"Model saved to {model_path}")

        return dt_model

    def get_data_info(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Use can_data module to retrieve train/test file lists."""
        catalog = CANDataCatalog(self.cfg.data, BASE_DIR)

        train_files = catalog.get_train_files()
        test_files = catalog.get_test_files()

        self.log.info(f"Found {len(train_files)} train files.")
        self.log.info(f"Found {len(test_files)} test files.")
        train_file_df: pd.DataFrame = classify_from_path(train_files, self.log)
        test_file_df: pd.DataFrame = classify_from_path(test_files, self.log)

        return train_file_df, test_file_df

    def prepare_datasets(self, all_file_df: pd.DataFrame) -> pd.DataFrame:
        """combine all the train data sets"""
        dfs: list[pd.DataFrame] = []
        features: list[str] = list(self.cfg.features.features)
        for _, row in all_file_df.iterrows():
            df = pd.read_parquet(row['path'])
            df = df.rename(columns={'arbitration_id': 'can_id'})
            df['delta_t'] = df['timestamp'] - df['timestamp'].iloc[0]
            df['time'] = df['timestamp'].diff()
            df = self.split_payload_parallel(df)

            df = self.get_prev_canid(df)
            df["set"] = row.set
            df["scenario_category"] = row.category
            df["vehicle_type"] = row.vehicle
            df["attack_scenario"] = row.attack_scenario
            df["data_label"] = row.data_label
            df["file_attack"] = row.attack
            df = df[features]
            df = df.dropna(axis=1, how='all')
            df = df.dropna(axis=0, ignore_index=True)
            dfs.append(df)

        return pd.concat(dfs)

    def split_payload_chunk(self, df_i: pd.DataFrame) -> pd.DataFrame:
        """
        Fast vectorized split of data_field into data0..data7,
        slicing from the RIGHT, with DLC calculation.
        """

        df = df_i.copy()

        df["data_field"] = df["data_field"].astype(str)

        data_cols = [f"data{i}" for i in range(8)]

        for i in reversed(range(8)):
            start = -2 * (i + 1)
            end = -2 * i if i != 0 else None
            df[f"data{i}"] = df["data_field"].str.slice(start, end)

        df["dlc"] = df['data_field'].astype(str).str.strip().str.len() // 2

        for col in data_cols:
            df[col] = df[col].apply(
                lambda x: int(x, 16)
                if isinstance(x, str) and len(x) == 2 else np.nan
            )
            df[col] = df[col].astype('Int64')

        df[data_cols] = df[data_cols].replace(r'^\s*$', np.nan, regex=True)
        df[data_cols] = df[data_cols].fillna(0)

        df = df.drop(columns=["data_field"])

        return df

    def split_payload_parallel(
            self, df: pd.DataFrame, n_jobs: int | None = None) -> pd.DataFrame:
        """Split payload in parallel across CPU cores."""
        if n_jobs is None:
            n_jobs = mp.cpu_count()

        chunk_size = len(df) // n_jobs + 1
        chunks = [df.iloc[i:i + chunk_size]
                  for i in range(0, len(df), chunk_size)]

        with mp.Pool(n_jobs) as pool:
            results = pool.map(self.split_payload_chunk, chunks)

        return pd.concat(results, ignore_index=True)

    def get_prev_canid(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute can_id_prev1, prev2, prev3 per file (must be
        done before concatenation)."""

        df = df.sort_values("time")
        df["can_id"] = df["can_id"].apply(lambda x: int(str(x), 16))
        df["can_id_prev1"] = df["can_id"].shift(1).fillna(-1).astype(int)
        df["can_id_prev2"] = df["can_id"].shift(2).fillna(-1).astype(int)
        df["can_id_prev3"] = df["can_id"].shift(3).fillna(-1).astype(int)

        return df


def set_cfg(cfg_dict: dict[str, Any]) -> Cfg:
    """
    Convert a raw config dictionary (e.g., loaded from YAML)
    into a fully validated Cfg object.
    """
    # Build each section explicitly
    data = InputData(**cfg_dict["data"])
    model = Model(**cfg_dict["model"])
    features = Features(features=cfg_dict["features"])
    evaluation = Evaluation(**cfg_dict["evaluation"])
    out_paths = OutPuts(**cfg_dict["out_paths"])
    main_columns = MainColumns(main_columns=cfg_dict["main_columns"])

    return Cfg(
        data=data,
        model=model,
        features=features,
        evaluation=evaluation,
        out_paths=out_paths,
        main_columns=main_columns,
    )


def main(cfg_file: str, log: logger.logging.Logger) -> None:
    """Self explanetory"""
    required_key = [
        'data', 'main_columns', 'model', 'features', 'evaluation', 'out_paths'
        ]
    cfg_raw: dict[str, Any] = config_loader.get_config(
        log=log, required_keys=required_key, f_name=cfg_file)
    cfg: Cfg = set_cfg(cfg_raw)
    dt_modeling = CanBusDTree(cfg=cfg, log=log)
    dt_modeling.model_decision_tree()


if __name__ == '__main__':
    main(
        cfg_file='decision_tree', log=logger.setup_logger('decision_tree.log')
        )
