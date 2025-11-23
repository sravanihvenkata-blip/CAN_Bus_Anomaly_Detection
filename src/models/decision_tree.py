"""
Applying Decision Tree supervised ML on the Anomaly Attack
data.
"""

import sys
from typing import Any
from pathlib import Path
import json
from pydantic import BaseModel
import numpy as np
import pandas as pd

from sklearn.metrics import (accuracy_score,
                             precision_score,
                             recall_score,
                             f1_score,
                             confusion_matrix)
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
        self.get_data_info()

    def get_data_info(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Use can_data module to retrieve train/test file lists."""
        catalog = CANDataCatalog(self.cfg.data, BASE_DIR)

        train_files = catalog.get_train_files()
        test_files = catalog.get_test_files()

        self.log.info(f"Found {len(train_files)} train files.")
        self.log.info(f"Found {len(test_files)} test files.")
        train_df: pd.DataFrame = classify_from_path(train_files, self.log)
        test_df: pd.DataFrame = classify_from_path(test_files, self.log)

        return train_df, test_df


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
