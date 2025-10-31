"""
Exploratory Dataset Analysis (EDA) and Statistic summarization
across CAN datasets.
"""

import sys
from pathlib import Path
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns

try:
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger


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
        self.log.info(self.presence_matrix(df))
        self.plot_set_category_balance(df)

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

        base_dir: Path = Path(__file__).resolve().parents[2]
        fig_dir: Path = base_dir / Path(self.fig_path)
        if not fig_dir.exists():
            self.log.info(f"Creating figure directory: {fig_dir}")
            fig_dir.mkdir(parents=True, exist_ok=True)
        pname: Path = fig_dir / f"file_dist.{self.fig_extension}"
        fig.savefig(pname)
        self.log.info("File distribution plot displayed/saved.")
