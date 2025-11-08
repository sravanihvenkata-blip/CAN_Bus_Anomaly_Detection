"""
Inspect patterns such as periodic CAN ID behavior, message
frequency, or entropy
"""

import sys
import json
from pathlib import Path
from textwrap import dedent
import pandas as pd

import matplotlib.pyplot as plt

try:
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger


def safe_plot(func):
    """Wrapper for closing figure! Sanity care!"""
    def wrapper(*args, **kwargs):
        plt.close('all')
        result = func(*args, **kwargs)
        plt.close('all')
        return result
    return wrapper


def make_pname(fig_path: str, fig_extension: str, pre_name: str,
               log: logger.logging.Logger
               ) -> Path:
    """Make the path for the output figure"""
    base_dir: Path = Path(__file__).resolve().parents[2]
    fig_dir: Path = base_dir / Path(fig_path)
    if not fig_dir.exists():
        log.info(f"Creating figure directory: {fig_dir}")
        fig_dir.mkdir(parents=True, exist_ok=True)
    pname: Path = fig_dir / f"{pre_name}.{fig_extension}"
    return pname


class TimeAnalysis:
    """Checking the times in the different data sets"""

    def __init__(self,
                 fig_path: str,
                 fig_extension: str,
                 log: logger.logging.Logger) -> None:
        self.log = log
        self.fig_path = fig_path
        self.fig_extension = fig_extension

    def time_analyzer(self, sel_df: pd.DataFrame) -> pd.DataFrame:
        """
        Iterate through CAN data files and perform time-series
        decomposition on message frequency or timing
        irregularity.
        """
        self.check_tstamp(sel_df)

        return sel_df

    def check_tstamp(self, sel_df: pd.DataFrame) -> None:
        """Check, plot, and log timestamp column"""
        if sel_df.empty:
            self.log.warning("Empty DataFrame provided to check_tstamp")
            return

        self.log.info("Analyzing timestamp patterns in selected files")

        for _, row in sel_df.iterrows():
            file_path = Path(row['path'])

            try:
                can_df = pd.read_parquet(file_path)

                can_df['time_diff'] = can_df['timestamp'].diff()

                self.log.info(
                    f"File: {file_path.name}\n"
                    f"Timestamp range: {can_df['timestamp'].min():.6f} - "
                    f"{can_df['timestamp'].max():.6f}\n"
                    f"Mean time diff: {can_df['time_diff'].mean():.6f}s\n"
                    f"Std time diff: {can_df['time_diff'].std():.6f}s\n")

            except (FileExistsError, FileNotFoundError, KeyError) as err:
                self.log.error(f"Error processing {file_path.name}: {err}")
