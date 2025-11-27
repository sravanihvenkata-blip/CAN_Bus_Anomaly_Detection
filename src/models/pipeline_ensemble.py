"""
Pipe line data for the Ensemble Learning models:
    - Decision Trees, Random Forests, and XGBoost

"""

import sys
from pathlib import Path
import multiprocessing as mp
import numpy as np
import pandas as pd

try:
    from ..utils import logger
    from .ensemble_learning_schema import Cfg
    from .can_data import CANDataCatalog, classify_from_path
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.models.ensemble_learning_schema import Cfg
    from src.models.can_data import CANDataCatalog, classify_from_path


class PipelineCanBus:
    """
    Pipeline for preprocessing CAN bus data for ensemble
    learning models.

    This class handles the complete data pipeline including:
    - Loading train/test datasets from the CAN data catalog
    - Parsing and splitting CAN message payloads into indi-
      vidual data bytes
    - Computing temporal features (delta_t, time difference)
    - Extracting previous CAN ID features for sequence anal-
      ysis
    - Preparing labeled datasets with attack scenario metad-
      ata

    The pipeline supports parallel processing for efficient
    payload splitting
    and prepares data for Decision Trees, Random Forests,
    and XGBoost models.
    """

    def __init__(self, cfg: Cfg, base_dir: Path, log: logger.logging.Logger
                 ) -> None:
        self.log = log
        self.cfg = cfg
        self.base_dir = base_dir

    def get_data_info(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Use can_data module to retrieve train/test file lists."""
        catalog = CANDataCatalog(self.cfg.data, self.base_dir)

        train_files = catalog.get_train_files()
        test_files = catalog.get_test_files()

        self.log.info(f"Found {len(train_files)} train files.")
        self.log.info(f"Found {len(test_files)} test files.")
        train_file_df: pd.DataFrame = classify_from_path(train_files, self.log)
        self.log.info('trian files:\n' + train_file_df.sort_values(
            by=['data_label']).to_markdown())
        test_file_df: pd.DataFrame = classify_from_path(test_files, self.log)
        self.log.info('test files:\n' + test_file_df.sort_values(
            by=['data_label']).to_markdown())

        return train_file_df, test_file_df

    def prepare_datasets(self, all_file_df: pd.DataFrame) -> pd.DataFrame:
        """combine all the train data sets"""
        dfs: list[pd.DataFrame] = []
        for _, row in all_file_df.iterrows():
            df = pd.read_parquet(row['path'])
            df = df.rename(columns={'arbitration_id': 'can_id'})
            df['delta_t'] = df['timestamp'].diff()

            df = self.split_payload_parallel(df)
            df = self.get_prev_canid(df)
            df = self.add_can_id_frequency(df)
            df = self.add_iat_std(df)

            df["set"] = row.set
            df["scenario_category"] = row.category
            df["vehicle_type"] = row.vehicle
            df["attack_scenario"] = row.attack_scenario
            df["data_label"] = row.data_label
            df["file_attack"] = row.attack
            df = df.dropna(axis=1, how='all')
            df = df.dropna(axis=0, ignore_index=True)
            dfs.append(df)

        return pd.concat(dfs)

    def add_can_id_frequency(self, df_i: pd.DataFrame, window: int = 100
                             ) -> pd.DataFrame:
        """
        Add rolling frequency of each CAN ID in the last
        `window` messages.
        Uses min_periods=1 so early rows are valid.
        """
        df = df_i.copy()
        df["can_id_freq"] = (
            df.
            groupby("can_id")["can_id"]
            .transform(
                lambda x: x.rolling(window=window, min_periods=1).count())
        )
        return df

    def add_iat_std(self, df_i: pd.DataFrame, window: int = 100
                    ) -> pd.DataFrame:
        """
        Add rolling standard deviation of inter-arrival times
        (IAT-STD).
        This detects subtle timing changes in RPM-like attacks.
        """
        df = df_i.copy()

        if "delta_t" not in df.columns:
            df["delta_t"] = df["timestamp"].diff()

        df["iat_std"] = (
            df["delta_t"]
            .rolling(window=window, min_periods=1)
            .std()
            .fillna(0)
            )
        df["iat_mean"] = (
            df["delta_t"]
            .rolling(window=window, min_periods=1)
            .mean()
            .fillna(0)
            )

        return df

    def split_payload_chunk(self, df_i: pd.DataFrame) -> pd.DataFrame:
        """
        Fast vectorized split of data_field into data0..data7,
        slicing from the RIGHT, with DLC calculation.
        """

        df = df_i.copy()

        df["data_field"] = df["data_field"].astype(str)
        data_cols = [f"data{i}" for i in range(8)]

        df["data_field"] = \
            df["data_field"].str.replace(r"[^0-9a-fA-F]", "", regex=True)

        max_length = df["data_field"].str.len().max()
        if max_length < 16:
            df["data_field"] = df["data_field"].str.pad(
                16, side="left", fillchar="0")

        for i in reversed(range(8)):
            start = -2 * (i + 1)
            end = -2 * i if i != 0 else None
            df[f"data{i}"] = df["data_field"].str.slice(start, end)

        df["dlc"] = df['data_field'].astype(str).str.strip().str.len() // 2

        for col in data_cols:
            df[col] = df[col].apply(
                lambda x: int(x, 16)
                if isinstance(x, str)
                and len(x) == 2
                else 0)
            df[col] = df[col].astype('Int64')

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

        df = df.sort_values("timestamp")
        df["can_id"] = df["can_id"].apply(lambda x: int(str(x), 16))
        df["can_id_prev1"] = df["can_id"].shift(1).fillna(-1).astype(int)
        df["can_id_prev2"] = df["can_id"].shift(2).fillna(-1).astype(int)
        df["can_id_prev3"] = df["can_id"].shift(3).fillna(-1).astype(int)

        return df
