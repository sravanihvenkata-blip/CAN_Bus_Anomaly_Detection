"""
Applying Decision Tree supervised ML on the Anomaly Attack
data.
"""

import sys
from typing import Any
from pathlib import Path
import json
from pydantic import BaseModel, ConfigDict, Field
from dataclasses import dataclass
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
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.utils import config_loader
    from src.models.decision_tree_schema import \
        Metrics, Evaluation, Features, Model, InputData, MainColumns, OutPuts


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
        self.get_data(self.cfg.data)

    def get_data(self, data_cfg: InputData) -> None:
        """Get the data"""
        print(data_cfg)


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
    cfg: dict[str, Any] = config_loader.get_config(
        log=log, required_keys=required_key, f_name=cfg_file)
    print(set_cfg(cfg))


if __name__ == '__main__':
    main(
        cfg_file='decision_tree', log=logger.setup_logger('decision_tree.log')
        )
