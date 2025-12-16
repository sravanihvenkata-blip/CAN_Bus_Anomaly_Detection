"""Extracting all the desired features from a dataframe"""

from typing import Any
import numpy as np
import pandas as pd


class FeaturesFeedSVM:
    """Extract the features for the One-Class SVM"""
    def __init__(self, cfg: dict[str, Any],) -> None:
        self.cfg = cfg

    def extract_features(self, df: pd.DataFrame
                         ) -> dict[str, int | np.int64 | float | np.float64]:
        """Compute the statistics for all the properties"""
        features: dict[str, int | np.int64 | float | np.float64] = {}
        features.update(self._time_features(df))
        features.update(self._can_id_features(df))
        features.update(self._payload_features(df))
        return features

    def _time_features(self, df: pd.DataFrame
                       ) -> dict[str, float | np.float64]:
        """
        Extract statistical features from delta_t in a window.
        df: a window (e.g. 100 rows) after preprocessing
        """

        dt = df['delta_t'].dropna()

        if len(dt) == 0:
            return {
                "dt_mean": 0.0,
                "dt_std": 0.0,
                "dt_min": 0.0,
                "dt_max": 0.0,
                "dt_median": 0.0,
                "dt_skew": 0.0,
                "dt_kurt": 0.0,
                "dt_autocorr": 0.0,
            }

        features = {
            "dt_mean":    dt.mean(),
            "dt_std":     dt.std(),
            "dt_min":     dt.min(),
            "dt_max":     dt.max(),
            "dt_median":  dt.median(),
            "dt_skew":    dt.skew(),
            "dt_kurt":    dt.kurtosis(),
            "dt_autocorr": dt.autocorr(lag=1),
        }

        return features

    def _can_id_features(self, df: pd.DataFrame
                         ) -> dict[str, float | np.float64]:
        """
        Compute CAN-ID distribution features for a window.
        df: window (e.g., 100 rows)
        """

        ids = df['can_id']

        counts = ids.value_counts()

        total = counts.sum()
        unique_ids = len(counts)

        probability = counts / total

        id_entropy = -(probability * np.log(probability + 1e-12)).sum()

        dominant_ratio = counts.iloc[0] / total

        top1_freq = counts.iloc[0]
        top2_freq = counts.iloc[1] if unique_ids > 1 else 0

        return {
            "id_unique_count": unique_ids,
            "id_entropy": id_entropy,
            "id_dominant_ratio": dominant_ratio,
            "id_top1_freq": top1_freq,
            "id_top2_freq": top2_freq,
        }

    def _payload_features(self, df: pd.DataFrame
                          ) -> dict[str, int | np.int64 | float | np.float64]:
        """
        Compute payload-based statistical features from data0–data7.
        df: a window (≈100 rows)
        """

        payload_cols = [f'data{i}'for i in range(8)]

        payload = df[payload_cols].values.flatten()

        payload = payload[~np.isnan(payload)]

        if len(payload) == 0:
            return {
                "pl_mean": 0.0,
                "pl_std": 0.0,
                "pl_min": 0.0,
                "pl_max": 0.0,
                "pl_unique_count": 0,
                "pl_entropy": 0.0
            }

        pl_mean = payload.mean()
        pl_std = payload.std()
        pl_min = payload.min()
        pl_max = payload.max()
        pl_unique = len(np.unique(payload))

        counts = np.bincount(payload.astype(int), minlength=256)
        p = counts / counts.sum()
        pl_entropy = -(p[p > 0] * np.log(p[p > 0])).sum()

        return {
            "pl_mean": pl_mean,
            "pl_std": pl_std,
            "pl_min": pl_min,
            "pl_max": pl_max,
            "pl_unique_count": pl_unique,
            "pl_entropy": pl_entropy,
        }

    def _dlc_features(self, df: pd.DataFrame
                      ) -> dict[str, int | np.int64 | float | np.float64]:
        """
        Compute DLC-based statistical features for a window.
        df: window (≈100 rows)
        """

        dlc = df['dlc'].dropna()

        if len(dlc) == 0:
            return {
                "dlc_mean": 0.0,
                "dlc_std": 0.0,
                "dlc_min": 0.0,
                "dlc_max": 0.0,
                "dlc_unique_count": 0,
                "dlc_entropy": 0.0
            }

        dlc_values = dlc.to_numpy()

        mean = dlc_values.mean()
        std = dlc_values.std()
        min_v = dlc_values.min()
        max_v = dlc_values.max()
        unique = len(np.unique(dlc_values))

        counts = np.bincount(dlc_values.astype(int), minlength=9)
        p = counts / counts.sum()
        entropy = -(p[p > 0] * np.log(p[p > 0])).sum()

        return {
            "dlc_mean": mean,
            "dlc_std": std,
            "dlc_min": min_v,
            "dlc_max": max_v,
            "dlc_unique_count": unique,
            "dlc_entropy": entropy
        }


if __name__ == '__main__':
    pass
