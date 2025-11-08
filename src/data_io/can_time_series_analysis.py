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
                 selected_files: dict[str, list[str] | dict[str, list[str]]],
                 fig_path: str,
                 fig_extension: str,
                 log: logger.logging.Logger) -> None:
        self.log = log
        self.fig_path = fig_path
        self.fig_extension = fig_extension
        self.selected_files = selected_files

    def time_analyzer(self, file_df: pd.DataFrame) -> pd.DataFrame:
        """
        Iterate through CAN data files and perform time-series
        decomposition on message frequency or timing
        irregularity.
        """
        sel_df = self.filter_selected_files(file_df)
        self.dump_yaml(file_df, sel_df)

        return sel_df

    def filter_selected_files(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter the provided DataFrame to keep only rows that
        match the selections stored in self.selected_files.
        Parameters

        df : pd.DataFrame
            Input DataFrame to be filtered. Must contain the
            columns:
            'set', 'vehicle', 'attack_scenario', 'data_label',
            'attack', 'category'.

        Returns
        -------
        pd.DataFrame
                A filtered view of df containing only rows
                that match all selection lists in
                self.selected_files.
        """

        sel = self.selected_files

        cat_sel = sel.get("category", [])
        if isinstance(cat_sel, dict):
            train = cat_sel.get("train", [])
            test = cat_sel.get("test", [])
            categories = list(train) + list(test)
        else:
            categories = list(cat_sel)
        categories = [item.lower() for item in categories]
        try:
            return df[
                df["set"].isin(sel["set"])
                & df["vehicle"].isin(sel["vehicle"])
                & df["attack_scenario"].isin(sel["attack_scenario"])
                & df["data_label"].isin(sel["data_label"])
                & df["attack"].isin(sel["attack"])
                & df["category"].isin(categories)
            ]
        except KeyError as kerr:
            self.log.error("Error! Failed to select the files based on"
                           f" the key provided\n{kerr}\n")
            return pd.DataFrame()

    def dump_yaml(self, file_df: pd.DataFrame, sel_df: pd.DataFrame) -> None:
        """Log the information about the selection process in
        a clear format."""

        config_str = json.dumps(self.selected_files, indent=6)
        ignore_cols = ['path', 'n_rows']
        file_unique_str = \
            repr(file_df.drop(ignore_cols, axis=1).apply(lambda x: x.unique()))
        sel_unique_str = \
            repr(sel_df.drop(ignore_cols, axis=1).apply(lambda x: x.unique()))
        all_file_nr_rows: int = file_df["n_rows"].sum(skipna=True)
        sel_file_nr_rows: int = sel_df["n_rows"].sum(skipna=True)

        msg = dedent(f"""
            **********************************************************
            Provided key for the file selection:
            {config_str}

            Unique values available from all the files (file_df):\n
            {file_unique_str}
            With the shape: {file_df.shape}
            with total number of rows: {all_file_nr_rows}

            The final selected DataFrame (sel_df) has the following
            unique values:\n
            {sel_unique_str}
            With the shape: {sel_df.shape}
            with total number of rows: {sel_file_nr_rows}
            **********************************************************
            """).strip()

        self.log.info(msg)
