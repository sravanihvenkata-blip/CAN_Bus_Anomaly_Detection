"""
Applying One-Class SVM on the Anomaly Attack data

"""

import sys
from typing import Any
from pathlib import Path
import json
from io import StringIO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from ..utils import logger
    from ..utils import config_loader
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.utils import config_loader

BASE_DIR: Path = Path(__file__).resolve().parents[2]


def get_data(data_cfg: dict[str, Any], log: logger.logging.Logger
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Get the data and return them"""
    if not data_cfg.get('train'):
        log.error(msg='There should be a train file')
        raise KeyError
    if not data_cfg.get('test'):
        log.error(msg='There should be a test file')
        raise KeyError

    data_path: Path = BASE_DIR / data_cfg['base_path']
    f_test: Path = \
        data_path / f"{data_cfg['test']}.{data_cfg['data_format']}"
    f_train: Path = \
        data_path / f"{data_cfg['train']}.{data_cfg['data_format']}"

    if not f_test.exists() or not f_train.exists():
        log.error('The paths for train and test does not exsit')
        raise FileExistsError

    if (fmt := data_cfg['data_format']) == 'parquet':
        train = pd.read_parquet(f_train)
        test = pd.read_parquet(f_test)
    elif fmt == 'csv':
        train = pd.read_csv(f_train)
        test = pd.read_csv(f_test)
    else:
        train = pd.DataFrame()
        test = pd.DataFrame()
    return test, train


def log_data_info(data_name: str, data: pd.DataFrame,
                  log: logger.logging.Logger) -> None:
    """Log info about the dataframe"""
    msg = f"The info about columns in {data_name}\n"
    buffer = StringIO()
    data.info(buf=buffer)
    msg += buffer.getvalue() + '\n'
    msg += (data
            .head(5)
            .to_markdown(numalign='left', stralign='left')
            ) + '\n'
    log.info(msg)


def main(log: logger.logging.Logger, cfg_src: Path) -> None:
    """Self expalnetory"""

    required_keys = \
        ['data', 'model', 'features', 'windowing', 'evaluation', 'out_paths']
    cfg: dict[str, Any] = config_loader.get_config(
        log=log, required_keys=required_keys, f_name=str(cfg_src))
    log.info('Configurations for SVM:\n' + json.dumps(cfg, indent=4))
    test, train = get_data(data_cfg=cfg['data'], log=log)
    log_data_info('test', test, log)
    log_data_info('train', train, log)


if __name__ == '__main__':
    main(log=logger.setup_logger(log_name='svm_oc.log'),
         cfg_src=BASE_DIR / 'config/svm_oc')
