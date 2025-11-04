"""
Exploratory Dataset Analysis (EDA) and Statistic summarization
across CAN datasets.
"""

import sys
from pathlib import Path
from typing import Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import numpy as np
from scipy.stats import entropy

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns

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


class FileLevelAnalysis:
    """
    check dataset balance and whether certain attack types
    dominate the dataset.
    """

    def __init__(self,
                 fig_path: str,
                 fig_extension: str,
                 log: logger.logging.Logger
                 ) -> None:
        self.log = log
        self.fig_path = fig_path
        self.fig_extension = fig_extension

    def analyze_file_level(self,
                           df: pd.DataFrame
                           ) -> None:
        """do statistics and plots"""
        self.log.info(f"Presence table:\n\t{self.presence_matrix(df)}")
        self.plot_set_category_balance(df)
        self.log.info("Contingency table: \n"
                      f"\t{self.summarize_experimental_balance(df)}")

    @staticmethod
    def presence_matrix(df: pd.DataFrame) -> pd.DataFrame:
        """Check which categories exist in each set."""
        pivot = (
            df.groupby(["set", "category"])
            .size()
            .unstack(fill_value=0)
            .map(lambda x: "OK" if x > 0 else "Failed")
        )
        return pivot

    @safe_plot
    def plot_set_category_balance(self, df: pd.DataFrame) -> None:
        """
        Visualizes the count of files across 'set' and
        'category' to check for overall balance.
        """
        self.log.info(
            "Making plot for file distribution across sets and categories."
            )

        df_plot = \
            df.groupby(['set', 'category']).size().reset_index(name='Count')

        fig = plt.figure(figsize=(12, 6))
        ax = sns.barplot(
            data=df_plot,
            x='set',
            y='Count',
            hue='category',
            palette='viridis'
        )

        plt.title('File Distribution Across Datasets and Categories',
                  fontsize=16)
        plt.xlabel('Dataset Set', fontsize=12)
        plt.ylabel('Number of Files', fontsize=12)
        plt.legend(title='File Category',
                   bbox_to_anchor=(1.05, 1),
                   loc='upper left')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()

        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

        pname: Path = make_pname(
            self.fig_path, self.fig_extension, 'file_dist', self.log)
        fig.savefig(pname)
        self.log.info("File distribution plot displayed/saved.")

    def summarize_experimental_balance(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates a cross-tabulation of 'vehicle' and
        'attack_type' for test files to quantify the balance
        of the four experimental conditions.
        """
        self.log.info(
            "Calculating experimental condition balance matrix for test files."
            )

        df_test_files = \
            df[df['vehicle'].notna() & df['attack_type'].notna()].copy()

        if df_test_files.empty:
            self.log.warning(
                "No test files found for experimental balance summary.")
            return pd.DataFrame()

        balance_matrix = pd.crosstab(
            df_test_files['vehicle'],
            df_test_files['attack_type'],
            margins=True,
            margins_name='Total'
        )

        self.log.info("Experimental Balance Matrix calculated.")
        return balance_matrix


class CanStats:
    """
    Extracting statistical and temporal features that
    describe CAN traffic.
    """

    def __init__(self,
                 log: logger.logging.Logger) -> None:
        self.log = log

    def mini_preprocessing(self,
                           file_df: pd.DataFrame
                           ) -> pd.DataFrame:
        """
        Computing some statistical data from the files
        """

        summarized_df: pd.DataFrame | None = self.summarize_can_file(file_df)
        if summarized_df is None:
            return pd.DataFrame()
        df: pd.DataFrame = \
            self._combine_df(file_df, summarized_df, key_column='path')

        return df

    def summarize_can_file(self,
                           file_df: pd.DataFrame,
                           max_workers: int = 6
                           ) -> pd.DataFrame | None:
        """
        Do some computations in parallel

        Args:
            file_df: DataFrame containing file paths
            max_workers: Maximum number of parallel workers (default: 4)
        """
        paths = file_df['path'].tolist()

        if not paths:
            self.log.warning("No file paths provided")
            return None

        stats: list[dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:

            future_to_path = {
                executor.submit(self._process_single_file, path): path
                for path in paths
            }

            for future in as_completed(future_to_path):
                path = future_to_path[future]
                exc = future.exception()
                if exc is not None:
                    self.log.error(f"File {path} generated: {exc}")
                    continue
                result = future.result()

                if result is not None:
                    stats.append(result)
                else:
                    self.log.warning(f"Empty result for file: {path}")

        if not stats:
            self.log.warning("No valid statistics computed from any files")
            return None

        self.log.info(f"Successfull on {len(stats)}/{len(paths)} files")
        return pd.DataFrame(stats)

    def _process_single_file(self, path: Path) -> dict[str, Any] | None:
        """
        Process a single CAN file and extract statistics

        Args:
            path: Path to the parquet file

        Returns:
            Dictionary with file statistics or None if file
            is empty/invalid
        """
        try:
            df_i = pd.read_parquet(path)

            if df_i.empty:
                self.log.warning(f"Empty DataFrame for file: {path}")
                return None

            l_df = len(df_i)
            delta_t: pd.Series = df_i['timestamp'].diff().dropna()
            total_time = df_i['timestamp'].iloc[-1] - df_i['timestamp'].iloc[0]

            result = {
                "path": path,
                "n_frames": l_df,
                "msg_rate": l_df / total_time if total_time > 0 else np.nan,
                "mean_dt": delta_t.mean(),
                "std_dt": delta_t.std(),
                "unique_ids": df_i["arbitration_id"].nunique(),
                # "mean_dlc": df_i["DLC"].mean(),
                "payload_entropy": self._compute_entropy(df_i),
            }
            del df_i
            return result

        except (OSError, IOError, ValueError, KeyError, TypeError,
                pd.errors.EmptyDataError) as e:
            self.log.error(f"Error processing file {path}: {e}")
            return None

    @staticmethod
    def _compute_entropy(df: pd.DataFrame) -> float:
        """
        Compute Shannon entropy of payload data

        Args:
            df: DataFrame with CAN data including 'data_field' column

        Returns:
            Shannon entropy value (base 2)
        """
        try:
            probs = (
                df['data_field']
                .dropna()
                .astype(str)
                .str.split(' ')
                .explode()
                .value_counts(normalize=True)
                .values
            )

            probs_array = np.array(probs, dtype=np.float64)
            result = entropy(probs_array, base=2)
            return float(result) if not np.isnan(result) else 0.0

        except (KeyError, TypeError, AttributeError, ValueError, IndexError,
                pd.errors.EmptyDataError):
            return 0.0

    def _combine_df(self,
                    file_df: pd.DataFrame, summarized_df: pd.DataFrame,
                    key_column='path'
                    ) -> pd.DataFrame:
        """combine the dfs based on 'column'"""
        drop_cols = [c for c in summarized_df.columns if c in
                     file_df.columns and c != key_column]
        summarized_df = summarized_df.drop(columns=drop_cols)

        merged = pd.merge(left=file_df,
                          right=summarized_df,
                          on=key_column,
                          how='left')
        return merged


class PlotCanStats:
    """Plot EDA analysis on the CAN data"""

    def __init__(self,
                 fig_path: str,
                 fig_extension: str,
                 log: logger.logging.Logger
                 ) -> None:
        self.fig_path = fig_path
        self.fig_extension = fig_extension
        self.log = log

    def plot_stats(self, df: pd.DataFrame) -> None:
        """Plot and save stats analysis"""
        self._temporal_features(df)

    @safe_plot
    def _temporal_features(self, df: pd.DataFrame) -> None:
        """
        Distribution of msg_rate per category:
            sns.boxplot(x='category', y='msg_rate', data=df)
            Do attack tests show higher message rates (DoS) than normal?
        Distribution of mean_dt per attack type:
            sns.boxplot(x='attack_type', y='mean_dt', data=df)
            Smaller Δt → bus flooding (DoS). Larger Δt → sluggish behavior.
        Compare std_dt per vehicle type:
            sns.violinplot(x='vehicle', y='std_dt', data=df)
            Higher variability = unstable timing (often attack).
        """
        self._category_msg(df)
        self._attack_mean_dt(df)
        self._attack_std(df)
        fig = plt.figure(figsize=(16, 14))
        sns.heatmap(df[
            ['msg_rate', 'mean_dt', 'std_dt', 'unique_ids', 'payload_entropy']
            ].corr(), annot=True)
        pname = make_pname(self.fig_path, self.fig_extension, 'heat', self.log)
        fig.savefig(fname=pname)

    @safe_plot
    def _category_msg(self, df: pd.DataFrame) -> None:
        fig = plt.figure(figsize=(8, 5))
        sns.boxplot(x='msg_rate', y='category', data=df)
        plt.title('Message Rate by Experimental Category')
        plt.xlabel('Message Rate')
        plt.ylabel('Experimental Category')
        plt.xticks(rotation=90)
        plt.tight_layout()

        pname: Path = make_pname(
            self.fig_path, self.fig_extension, 'temporal_boxplot', self.log)
        fig.savefig(pname)
        plt.close(fig)
        self.log.info("Temporal boxplot displayed/saved.")

    @safe_plot
    def _attack_mean_dt(self, df: pd.DataFrame) -> None:
        fig = plt.figure(figsize=(8, 5))
        sns.boxplot(x='attack_type', y='mean_dt', data=df)
        plt.title('Sluggish behavior')
        plt.xlabel('Attack type')
        plt.ylabel('Mean dt')
        plt.xticks(rotation=90)
        plt.tight_layout()

        pname: Path = make_pname(
            self.fig_path, self.fig_extension, 'mean_dt_boxplot', self.log)
        fig.savefig(pname)
        plt.close(fig)
        self.log.info("Temporal boxplot for mean dt/attack displayed/saved.")

    @safe_plot
    def _attack_std(self, df: pd.DataFrame) -> None:
        fig = plt.figure(figsize=(15, 9))
        sns.violinplot(x='msg_rate', y='category', data=df)
        plt.title('Sluggish behavior')
        plt.xlabel('msg_rate')
        plt.ylabel('Category')
        plt.xticks(rotation=90)
        plt.tight_layout()

        pname: Path = make_pname(
            self.fig_path, self.fig_extension, 'category_violen', self.log)
        fig.savefig(pname)
        plt.close(fig)
        self.log.info("Temporal violen for attack/category displayed/saved.")
