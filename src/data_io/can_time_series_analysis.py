"""
Inspect patterns such as periodic CAN ID behavior, message
frequency, or entropy
"""

import sys
from typing import Any
from pathlib import Path
from dataclasses import dataclass
import pandas as pd
import numpy as np

from statsmodels.tsa.seasonal import seasonal_decompose
from scipy.stats import entropy

import matplotlib.pyplot as plt
from  matplotlib import gridspec
from matplotlib.figure import Figure
from matplotlib.axes._axes import Axes
import seaborn as sns

try:
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger


@dataclass
class DashboardTitles:
    """Dashboard design"""
    a: str = 'a) Timestamp Distribution'
    b: str = 'b) Frequency over Time'
    c: str = 'c) File Mean/Std Comparison'
    d: str = 'd) FFT Spectrum'
    e: str = 'e) Autocorrelation'
    f: str = 'f) Entropy Trend'
    g: str = 'g) Combined Time Analysis Summary'
    main: str = 'CAN-Bus Time Analysis Dashboard'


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
        check_tstamp = TimeStampAnalysis(self.log)
        time_metric: pd.DataFrame = check_tstamp.analyze(sel_df=sel_df)
        fig, axes = self.create_time_dashboard_canvas(titles=DashboardTitles())
        self.plot_axes(time_metric, axes)

        pname = make_pname(fig_path=self.fig_path,
                           fig_extension=self.fig_extension,
                           pre_name='time_dashbord',
                           log=self.log)
        fig.savefig(pname)

        return sel_df

    def plot_axes(
            self, time_metric: pd.DataFrame, axes: list[Axes]) -> None:
        """plot all axes one by one"""
        for i, meter in enumerate(
           ["mean_dt", "std_dt", "entropy", "autocorr_lag1"]):
            self._plot_ax_a(time_metric, axes[i], metric=meter)

        heat = sns.heatmap(time_metric.select_dtypes("number").corr(),
                           ax=axes[4], cmap="coolwarm", cbar=True, annot=True)
        cbar = heat.collections[0].colorbar
        cbar.ax.tick_params(colors='white')

        axes[4].set_title("e) Metric Correlation", color="white")
        axes[4].tick_params(axis="x", rotation=25)
        axes[5].tick_params(axis="x", rotation=25)

        sns.boxplot(data=time_metric, x="data_label", y="trend_strength",
                    ax=axes[5], palette="Set2")
        axes[5].set_title("f) Trend Strength", color="white")

    def _plot_ax_a(self, metrics_df: pd.DataFrame, ax: Axes,
                   metric: str = "entropy", group_col: str = "data_label"
                   ) -> None:
        """
        Violin plot for a single metric across attack types.
        """
        if metrics_df.empty:
            self.log.warning("Empty DataFrame passed to _plot_ax_a")
            return

        sns.violinplot(
            data=metrics_df,
            x=group_col,
            y=metric,
            ax=ax,
            hue=group_col,
            palette="Set2",
        )

        ax.set_title(metric, color="white")
        ax.tick_params(axis="x", rotation=25)
        ax.set_xlabel("")
        ax.set_ylabel(metric, color="white")
        ax.title.set_color("white")

        for label in ax.get_yticklabels() + ax.get_xticklabels():
            label.set_color("white")

    def create_time_dashboard_canvas(
            self,
            titles: DashboardTitles = DashboardTitles()
            ) -> tuple[Figure, list[Axes]]:
        """
        Create the empty dashboard-style canvas for time
        analysis plots.
        """

        fig = plt.figure(
            figsize=(14, 8), facecolor='black', constrained_layout=True)

        gs = gridspec.GridSpec(3, 3, figure=fig, wspace=0.1, hspace=0.1)

        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[0, 2])
        ax_d = fig.add_subplot(gs[1, 0])
        ax_e = fig.add_subplot(gs[1:3, 1:3])
        ax_f = fig.add_subplot(gs[2, 0])
        # ax_g = fig.add_subplot(gs[2, :])

        for ax in [ax_a, ax_b, ax_c, ax_d, ax_e, ax_f]:
            ax.set_facecolor('#1e1e1e')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('white')

        ax_a.set_title(titles.a, color='white')
        ax_b.set_title(titles.b, color='white')
        ax_c.set_title(titles.c, color='white')
        ax_d.set_title(titles.d, color='white')
        ax_e.set_title(titles.e, color='white')
        ax_f.set_title(titles.f, color='white')

        fig.suptitle(titles.main, color='white', fontsize=16)

        return fig, [ax_a, ax_b, ax_c, ax_d, ax_e, ax_f]


class TimeStampAnalysis:
    """Analyzing the timestamp columns and computing basic
    time-series metrics."""

    def __init__(self, log) -> None:
        self.log = log

    def analyze(self, sel_df: pd.DataFrame) -> pd.DataFrame:
        """
        Iterate through selected CAN files and compute timing
        metrics.
        Returns a DataFrame summarizing all files.
        """
        if sel_df.empty:
            self.log.warning(
                "Empty DataFrame provided to TimeStampAnalysis.analyze()")
            return pd.DataFrame()

        self.log.info("Starting timestamp analysis for selected files...")
        return self.compute_time_metrics(sel_df)

    def compute_time_metrics(self, sel_df: pd.DataFrame) -> pd.DataFrame:
        """Loop over files and aggregate their computed metrics."""
        records: list[dict[str, Any]] = []

        for _, row in sel_df.iterrows():
            file_path = Path(row["path"])
            try:
                df = pd.read_parquet(file_path)
                metrics = self._analyze_time(file_path, df)

                if metrics is not None:
                    metrics["path"] = str(file_path)
                    metrics["attack"] = row.get("attack", "unknown")
                    metrics["data_label"] = row.get("data_label", "unknown")
                    records.append(metrics)

            except (FileNotFoundError, ValueError, KeyError, FileExistsError
                    ) as e:
                self.log.error(f"Error reading {file_path.name}: {e}")
                continue

        if not records:
            self.log.warning("No valid files processed.")
            return pd.DataFrame()

        result_df = pd.DataFrame(records)
        self.log.info(
            f"Computed timestamp metrics for {len(result_df)} files.")
        return result_df

    def _analyze_time(self, fpath: Path, df: pd.DataFrame
                      ) -> dict[str, Any] | None:
        """
        Compute time-difference-based metrics for a single
        CAN data file.
        """
        try:
            series: pd.Series | None = \
                self._prepare_resampled_delta_t(fpath, df)
            if series is None:
                return None

            metrics: dict[str, Any] = \
                self._compute_basic_metrics(series, fpath)

            decomposition_metrics = self._compute_decomposition_metrics(series)

            metrics.update(decomposition_metrics)

            return metrics

        except (ValueError, KeyError, FileExistsError, FileNotFoundError) as e:
            self.log.error(f"{fpath.name}: Error: overall time analysis: {e}")
            return None

    def _prepare_resampled_delta_t(self, fpath: Path, df: pd.DataFrame
                                   ) -> pd.Series | None:
        """
        Validates the DataFrame, calculates delta_t, and
        resamples it to 100ms.
        Returns the resampled delta_t series or None on
        failure.
        """
        fname = fpath.name

        if "timestamp" not in df.columns:
            self.log.warning(f"{fname}: Missing 'timestamp' column.")
            return None

        if not np.issubdtype(df["timestamp"].dtype, np.datetime64):
            df["timestamp"] = \
                pd.to_datetime(df["timestamp"], unit="s", errors="coerce")

        df = df.dropna(subset=["timestamp"])
        if df.empty:
            self.log.debug(f"{fname}: All timestamps were NaN.")
            return None

        if len(df) < 10:
            self.log.debug(f"{fname}: Too few samples for analysis.")
            return None

        df["timestamp"] -= df["timestamp"].iloc[0]
        df["delta_t"] = (df["timestamp"]
                         .diff()
                         .dt.total_seconds()
                         .fillna(0))

        series = (df
                  .set_index("timestamp")["delta_t"]
                  .resample("100ms")
                  .mean()
                  .fillna(0))

        return series

    def _compute_basic_metrics(self, series: pd.Series, fpath: Path
                               ) -> dict[str, Any]:
        """
        Computes basic statistical metrics:
            (mean, std, entropy, autocorr).
        """
        metrics = {
            "path": fpath,
            "mean_dt": series.mean(),
            "std_dt": series.std(),
            "entropy": entropy(np.histogram(series, bins=20)[0] + 1e-9),
            "autocorr_lag1": series.autocorr(lag=1),
        }

        self.log.info(
            f"{fpath.name}: mean Δt={metrics['mean_dt']:.6f}s, "
            f"std={metrics['std_dt']:.6f}s, "
            f"entropy={metrics['entropy']:.3f}, "
            f"autocorr(1)={metrics['autocorr_lag1']:.3f}"
        )

        return metrics

    def _compute_decomposition_metrics(self, series: pd.Series
                                       ) -> dict[str, Any]:
        """
        Performs seasonal decomposition and computes
        trend/seasonal strength.
        """
        try:
            res = seasonal_decompose(series, model="additive", period=100)
            var_total = np.nanvar(series)

            trend_strength = \
                np.nanvar(res.trend) / var_total if var_total else np.nan
            seasonal_strength = \
                np.nanvar(res.seasonal) / var_total if var_total else np.nan
            residual_var = np.nanvar(res.resid)
        except ValueError:
            trend_strength = np.nan
            seasonal_strength = np.nan
            residual_var = np.nan

        return {
            "trend_strength": trend_strength,
            "seasonal_strength": seasonal_strength,
            "residual_var": residual_var,
        }
