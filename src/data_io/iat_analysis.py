"""
Analysing Inter-Arrival Time (IAT) of Attacks
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
try:
    from .schemas import AttackInfo
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.data_io.schemas import AttackInfo
    from src.utils import logger


WINDOW_SIZE: int = 100  # ms


def make_pname(fig_path: str, fig_extension: str, pre_name: str,
               log: logger.logging.Logger | None = None
               ) -> Path:
    """Make the path for the output figure"""
    base_dir: Path = Path(__file__).resolve().parents[2]
    fig_dir: Path = base_dir / Path(fig_path)
    if not fig_dir.exists():
        if log:
            log.info(f"Creating figure directory: {fig_dir}")
        fig_dir.mkdir(parents=True, exist_ok=True)
    pname: Path = fig_dir / f"{pre_name}.{fig_extension}"
    return pname


class IATAnalysis:
    """Analysing the attacks"""

    def __init__(self, attack_info: AttackInfo, fname: str) -> None:
        self.msg = ''
        self.attack_info = attack_info
        self.fname = fname

    def analyze_iat(self, df: pd.DataFrame, iat_summary: pd.DataFrame) -> None:
        """
        Performs IAT analysis, focusing on targeted attacks
        (DoS/Specific Injection).
        """

        self.msg += ("\n" + ("=" * 50) +
                     "\nIAT ANALYSIS RESULTS" +
                     "\n" + ("=" * 50))

        n_effected_cans = self.attack_info.n_effected_cans

        self.msg += \
            f"\nAttack type: Focused ({n_effected_cans} CAN IDs affected)."

        df_attack = df[df['attack'] == 1]
        target_ids = df_attack['can_id'].unique()

        df_focused = df[df['can_id'].isin(target_ids)].copy()

        df_focused = df_focused.dropna(subset=['iat'])

        plot_title = (f"Focused Attack IAT for IDs in {self.fname}: "
                      f"{', '.join(map(str, target_ids))}")

        self._plot_iat_comparison(df_focused, plot_title)

        target_summary = iat_summary.loc[target_ids]
        self.msg += (
            "\n\nSummary Statistics for Target IDs during Attack:"
            "\n(Mean IAT should drop significantly for injected IDs or rise "
            "for suppressed IDs)\n")
        self.msg += target_summary.to_markdown(numalign="left",
                                               stralign="left")

    def _plot_iat_comparison(self, df_focused: pd.DataFrame, title: str
                             ) -> None:
        """Helper to create a violin plot comparing IAT distributions."""
        fig_path = "reports/figures/preprocessing"
        fig_extension = 'jpeg'
        plt.figure(figsize=(12, 6))

        df_focused['Status'] = \
            df_focused['attack'].map({1: 'Attacked', 0: 'Attack-Free'})

        sns.violinplot(
            data=df_focused,
            x='can_id',
            y='iat',
            hue='Status',
            split=True,
            inner='quart',
            palette={'Attacked': 'r', 'Attack-Free': 'b'}
        )

        plt.title(f'{title} - IAT Distribution Comparison')
        plt.ylabel('Inter-Arrival Time (seconds)')
        plt.xlabel('CAN ID')
        plt.legend(title='Row Status', loc='upper right')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        pname = make_pname(
            fig_path, fig_extension, f'iat_attack_comparison{self.fname}')
        plt.savefig(pname)
        self.msg += f'\nGenerated plot: {pname}\n'
