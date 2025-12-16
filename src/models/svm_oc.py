"""
Applying One-Class SVM on the Anomaly Attack data

"""

import sys
from typing import Any
from pathlib import Path
import json
from io import StringIO
from pydantic import BaseModel, ConfigDict
import numpy as np
import pandas as pd

from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score,
                             precision_score,
                             recall_score,
                             f1_score,
                             confusion_matrix)
import joblib

import matplotlib.pyplot as plt

try:
    from ..utils import logger
    from ..utils import config_loader
    from svm_oc_features import FeaturesFeedSVM
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.utils import config_loader
    from src.models.svm_oc_features import FeaturesFeedSVM

BASE_DIR: Path = Path(__file__).resolve().parents[2]


class Metrics(BaseModel):
    """Metrics of the model"""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    accuracy: float
    precision: float | np.ndarray
    recall: float | np.ndarray
    f1: float | np.ndarray
    cm: np.ndarray


class SVMOCModel:
    """Applying One-Class SVM on the data"""
    def __init__(self, cfg: dict[str, Any], log: logger.logging.Logger
                 ) -> None:
        self.cfg = cfg
        self.log = log
        self.model: OneClassSVM
        self.scaler: StandardScaler | None = None

    def model_svm(self, train: pd.DataFrame, test: pd.DataFrame) -> None:
        """Apply the SVM model on the data"""
        self.train_model(train)

        if self.model:
            self.evaluate_model(test)
        else:
            self.log.error("Model not trained, skipping evaluation.")

    def train_model(self, train: pd.DataFrame) -> None:
        """
        Check the data for the SVM
        Since in SVM the train only happen on the attck-free
        data, the data should be checked
        """
        attack_free_train: pd.DataFrame = self._select_attack_free(train)
        attack_free_train = self._drop_nan_rows(attack_free_train)
        attack_free_train = self._hex_to_int(attack_free_train)
        attack_free_train = self._reduce_timestamp(attack_free_train)
        train_df: pd.DataFrame = self._drop_extra_cols(attack_free_train)
        train_window: list[pd.DataFrame] = self._apply_windowing(train_df)
        feat_vectors: pd.DataFrame = self.get_features(windows=train_window)
        scaled_train: np.ndarray = self.scale_features(
            feat_vectors, do_train=True)
        # Fit model on attack-free, scaled windows
        self.fit_svm_model(scaled_train=scaled_train)

    def get_features(self, windows: list[pd.DataFrame]) -> pd.DataFrame:
        """Compute the features"""
        feat = FeaturesFeedSVM(cfg=self.cfg)
        feat_vectors: list[dict[str, int | np.int64 | float | np.float64]] = []
        for df in windows:
            feat_vectors.append(feat.extract_features(df))
        return pd.DataFrame(feat_vectors)

    def scale_features(self, features: pd.DataFrame, do_train: bool = True
                       ) -> np.ndarray:
        """
        Fit StandardScaler on training features and transform them.
        Save the scaler for inference.
        """
        if do_train:
            self.scaler = StandardScaler()
            scaled = self.scaler.fit_transform(features)
            self.log.info("StandardScaler fitted and saved")
        else:
            if self.scaler is None:
                self.log.error("Scaler not fitted! Cannot transform test data")
                raise ValueError("Scaler not fitted. Must train first.")
            scaled = self.scaler.transform(features)

        return scaled

    def fit_svm_model(self, scaled_train: np.ndarray) -> None:
        """Fit the One-Class SVM model and save it."""

        model_cfg = self.cfg["model"]

        self.model = OneClassSVM(
            kernel=model_cfg["kernel"],
            nu=model_cfg["nu"],
            gamma=model_cfg["gamma"],
            tol=float(model_cfg["tol"]),
            max_iter=model_cfg["max_iter"]
        )

        self.model.fit(scaled_train)
        self.log.info("One-Class SVM model trained successfully.")

        base_dir: Path = Path(__file__).resolve().parents[2]
        model_path = base_dir / self.cfg["out_paths"]["model_save_path"]
        joblib.dump(self.model, model_path)

        self.log.info(f"SVM model saved to {model_path}")

    def evaluate_model(self, test: pd.DataFrame) -> None:
        """
        Pre-process test data, predict, calculate metrics,
        and report results.
        """
        msg = self._raw_test_statistic(test)
        msg += '\n\t- Statistics of the predictions:\n'
        test_processed = test.copy()
        test_processed = self._drop_nan_rows(test_processed)
        test_processed = self._hex_to_int(test_processed)
        test_processed = self._reduce_timestamp(test_processed)

        test_window: list[pd.DataFrame] = self._apply_windowing(test_processed)

        feat_vectors_test: pd.DataFrame = \
            self.get_features(windows=test_window)

        window_labels = [
            1 if (w['attack'] == 1).any() else 0 for w in test_window]

        y_true = np.array(window_labels)

        scaled_test: np.ndarray = self.scale_features(
            feat_vectors_test, do_train=False)

        predictions_svm = self.model.predict(scaled_test)

        y_pred = np.where(predictions_svm == 1, 0, 1)

        if len(y_true) != len(y_pred):
            min_len = min(len(y_true), len(y_pred))
            y_true = y_true[:min_len]
            y_pred = y_pred[:min_len]
            msg += (f"\t\tLabel count ({len(y_true)}) and Prediction "
                    f"count ({len(y_pred)}) mismatch. Truncating.")
        metrics = Metrics(
            accuracy = float(accuracy_score(y_true, y_pred)),
            precision = float(precision_score(y_true, y_pred, zero_division=0)
                              ),
            recall = float(recall_score(y_true, y_pred, zero_division=0)),
            f1 = float(f1_score(y_true, y_pred, zero_division=0)),
            cm = confusion_matrix(y_true, y_pred))

        cm_md = pd.DataFrame(metrics.cm,
                             index=['True Normal (0)', 'True Attack (1)'],
                             columns=['Pred Normal (0)', 'Pred Attack (1)']
                             ).to_markdown()
        msg += (
            "\t\tOC-SVM Evaluation Results\n"
            f"\t\tAccuracy: {metrics.accuracy:.4f}\n"
            f"\t\tPrecision: {metrics.precision:.4f}\n"
            f"\t\tRecall: {metrics.recall:.4f}\n"
            f"\t\tF1-Score: {metrics.f1:.4f}\n"
            "\n\t\t\tConfusion Matrix (True vs Predicted):\n"
            f"{cm_md}"
            f"\n{''.join(['*']*80)}\n"
        )
        self.log.info(msg)

    def _raw_test_statistic(self, test: pd.DataFrame) -> str:
        """Compute the raw info about the test dataframe"""
        df_len = len(test)
        n_attack: int = test['attack'].nunique()
        attacks_label: np.ndarray = test['attack'].unique()
        n_per_attack: pd.Series = test['attack'].value_counts()
        ratio_per_attack: pd.Series = n_per_attack / n_per_attack.sum()
        return ("Statistics of raw test about the attack column:\n"
               f"\t\tTotal number of rows: {df_len}\n"
               f"\t\tNumber of unique attack: {n_attack}\n"
               f"\t\tUnique types of the attacks: {attacks_label}\n"
               f"\t\tNumber of each attack: {n_per_attack.to_dict()}\n"
               f"\t\tRatio of each attack: {ratio_per_attack.to_dict()}\n"
               )

    def _select_attack_free(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check the data and return only attack-free rows"""
        msg = f"The Shape of train data is {df.shape}\n"
        upper_range: int = self.cfg.get('sample_size', 10000)
        attack_free_df = df[df['attack'] == 0][: upper_range]
        msg += f"The shape of the attack-free-df is: {attack_free_df.shape}"
        self.log.info(msg)
        return attack_free_df

    def _drop_nan_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """drop the rows with Nan in selected columns"""
        return df.dropna(subset=['timestamp', 'attack', 'dlc'],
                         ignore_index=True)

    def _hex_to_int(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert the data? columns to int from hex"""
        cols = [f'data{x}' for x in range(8)]
        for col in cols:
            df[col] = df[col].apply(
                lambda x: int(x, 16) if isinstance(x, str)
                and x is not None else 0)
        return df

    def _reduce_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reduce the timestamp and add diff"""
        df = df.sort_values(by=['timestamp'])
        df['delta_t'] = df['timestamp'].diff()
        df['time'] = df['timestamp'] - df['timestamp'].iloc[0]
        return df

    def _drop_extra_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop extra columns"""
        keep_cols: list[str] = self.cfg['main_columns']
        df = df.drop(
            columns=[item for item in df.columns if item not in keep_cols])
        return df

    def _apply_windowing(self, df: pd.DataFrame) -> list[pd.DataFrame]:
        """
        Slice the dataframe into sliding windows defined in config:
        - window_size (number of rows per window)
        - step_size  (how many rows to move forward)

        Returns:
            A list of DataFrames, each representing one window.
            Each window contains raw CAN rows (no features yet).
        """
        window_size = int(self.cfg['windowing']['window_size'])
        step_size = int(self.cfg['windowing']['step_size'])

        windows = []
        end = len(df)

        windows = [
            df.iloc[i:i + window_size]
            for i in range(0, end - window_size + 1, step_size)
        ]

        return windows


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
    log_data_info('train', train, log)
    log_data_info('test', test, log)
    svm = SVMOCModel(cfg=cfg, log=log)
    svm.model_svm(train=train, test=test)


if __name__ == '__main__':
    main(log=logger.setup_logger(log_name='svm_oc.log'),
         cfg_src=BASE_DIR / 'config/svm_oc')
