"""
Analyzing attack patterns in CAN data files.

This module takes a DataFrame containing:
    file paths, attack labels,and attack types.
It groups the files into attacked and attack-free
categories, and further by attack type (e.g., DoS, Fuzzy,
Force-neutral).

Each file is read individually, and the data is split into
segments based on the in-file `attack` column (attacked vs.
non-attacked rows).
Time-series analysis is then performed separately for each
segment.

The goal is to produce visualizations that summarize:
1. The overall time-series behavior of each file.
2. The behavior of non-attacked versus attacked segments.
"""


import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from ..utils import logger
    from schemas import GeneralInfo, AttackInfo
    from iat_analysis import IATAnalysis
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.data_io.schemas import GeneralInfo, AttackInfo
    from src.data_io.iat_analysis import IATAnalysis


class AttackTypeTimeAnalyzer:
    """Check the files based on their attack types"""
    def __init__(self, log: logger.logging.Logger) -> None:
        self.log = log
        self._msg: str = ""

    def time_analyzer(self, attack_scenario: str, df: pd.DataFrame) -> None:
        """Analyzing one by one"""
        total_rows: int = df['n_rows'].sum()
        self._msg += \
            f"{attack_scenario}: Contains in total '{total_rows}' rows:\n"

        for _, row in df.iterrows():
            fname = row['path'].name.split('.')[0]
            df = pd.read_parquet(row['path'])
            df = self.adjust_columns(df)

            info: GeneralInfo = self.general_info(row, df)
            self._msg += json.dumps(info.model_dump(mode='json'), indent=4)
            self._msg += '\n'

            iat_summary: pd.DataFrame = self.iat_per_can(df)
            self.msg_iat(iat_summary)
            self._msg += plot_iat_summary(iat_summary=iat_summary,
                                          n_top_ids=15,
                                          fname=fname)

            attack_info: AttackInfo = self.attack_info(df, info)
            self._msg += json.dumps(attack_info.model_dump(), indent=4)

            self.iat_analyzer(df, iat_summary, attack_info, fname)

            self._msg += '\n' + "=" * 75 + '\n\n'

        self.log.info(self._msg)

    def iat_analyzer(self, df: pd.DataFrame, iat_summary: pd.DataFrame,
                     attack_info: AttackInfo, fname: str,
                     attack_threshold: int = 5) -> None:
        """
        Applying analysis to IAT when the number of affeced
        can_id is lower than attack_thershold
        """
        if attack_info.n_effected_cans < attack_threshold:
            iat = IATAnalysis(attack_info, fname)
            iat.analyze_iat(df=df, iat_summary=iat_summary)
            self._msg += iat.msg

    def adjust_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """rename and update the columns for the analyzing"""
        df = df.rename(columns={"arbitration_id": "can_id"})
        df['timestamp'] = pd.to_numeric(df['timestamp'])
        df = df.sort_values(by='timestamp').reset_index(drop=True)
        return df

    def general_info(self, row: pd.Series, df: pd.DataFrame) -> GeneralInfo:
        """return a str of genral info to log"""
        init_time = df['timestamp'].min()
        final_time = df['timestamp'].max()
        duration = final_time - init_time
        ave_msg_sec = len(df) / duration
        n_can_id = df['can_id'].nunique()
        del df
        return GeneralInfo(path=row['path'],
                           init_time=init_time,
                           final_time=final_time,
                           duration=duration,
                           avg_msg_sec=ave_msg_sec,
                           n_can_id=n_can_id,
                           n_rows=row['n_rows']
                           )

    def attack_info(self, df: pd.DataFrame, info: GeneralInfo) -> AttackInfo:
        """Analysing the attack frequency"""
        df_attack = df[df['attack'] == 1]
        n_attack = len(df_attack)
        ratio_per_file = n_attack / info.n_rows
        frequency = n_attack / info.duration
        n_effected_cans = df_attack['can_id'].nunique()
        ratio_effected_cans = n_effected_cans / info.n_can_id
        del df
        return AttackInfo(n_attack=n_attack,
                          ratio_per_file=ratio_per_file,
                          frequency=frequency,
                          n_effected_cans=n_effected_cans,
                          ratio_effected_cans=ratio_effected_cans,
                          )

    def iat_per_can(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate Inter-Arrival Time (IAT) per can_id"""
        df['iat'] = df.groupby('can_id')['timestamp'].diff()
        df_iat = df.dropna(subset=['iat'])
        top_ids = df['can_id'].value_counts().index.to_list()
        iat_summary = (
            df_iat[df_iat['can_id'].isin(top_ids)]
            .groupby('can_id')['iat']
            .agg(['count', 'mean', 'std', 'min', 'max']))
        return iat_summary

    def msg_iat(self, iat_summary: pd.DataFrame) -> None:
        """Update the log msg"""
        self._msg += (
            iat_summary
            .head(5)
            .map(
                lambda x: f'{x:.6f}' if
                isinstance(x, (float, np.number)) and x > 1e-6 else
                (f'{x:.6e}' if isinstance(x, (float, np.number)) else
                 f'{x}')
                 ).to_markdown(numalign="left", stralign="left")
                ) + '\n'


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


def plot_iat_summary(iat_summary: pd.DataFrame, n_top_ids: int = 15,
                     fname: str = '') -> str:
    """
    Plots the Mean and Standard Deviation of Inter-Arrival Time (IAT)
    for the most frequent CAN IDs.
    """
    fig_path = "reports/figures/preprocessing"
    fig_extension = 'jpeg'
    iat_summary = iat_summary.sort_values(by='count', ascending=False)
    top_n_iat = iat_summary.head(n_top_ids)

    top_n_iat.index = top_n_iat.index.map(str)

    plt.figure(figsize=(14, 6))

    mean_plot_data = top_n_iat.sort_values(by='mean', ascending=False)

    plt.bar(mean_plot_data.index, mean_plot_data['mean'], color='skyblue')
    plt.ylabel('Mean IAT (seconds)')
    plt.xlabel(f'CAN ID (Top {n_top_ids} by Count)', labelpad=15)
    plt.title(f'Mean IAT for Top {n_top_ids} CAN IDs in {fname}')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    fig_name_i = make_pname(
        fig_path, fig_extension, f'mean_iat_by_can_id_{fname}')
    plt.savefig(fig_name_i)
    plt.close()

    plt.figure(figsize=(14, 6))
    plt.bar(top_n_iat.index, top_n_iat['std'], color='salmon')
    plt.ylabel('Standard Deviation of IAT (seconds)')
    plt.xlabel(f'CAN ID (Top {n_top_ids} by Count)', labelpad=15)
    plt.title(f'Stability (Std) of IAT for Top {n_top_ids} CAN IDs in {fname}')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    fig_name_f = make_pname(
        fig_path, fig_extension, f'std_dev_iat_by_can_id_{fname}')
    plt.savefig(fig_name_f)
    plt.close()

    return f"plots: {fig_name_i} and\n\t{fig_name_f} are saved.\n"


def split_on_column(df: pd.DataFrame, column: str, log: logger.logging.Logger
                    ) -> dict[str, pd.DataFrame]:
    """
    split the dataframe based on the unique values
    of the asked column
    """

    try:
        keys = list(df[column].unique())
        return {key: df[df[column] == key] for key in keys}
    except KeyError:
        log.error(f"The column '{column}' not in df!\n")
        return {}
    except ValueError:
        log.debug("There is a problem in the df!")
        return {}


def check_splited_df(dict_df: dict[str, pd.DataFrame],
                     log: logger.logging.Logger,
                     key_to_check: str | None = None,
                     ) -> None:
    """Check the splitted dict and if a key is in it"""
    if not dict_df:
        log.error('Cannot split the attack column!')
        return

    if key_to_check is not None and key_to_check not in dict_df.keys():
        log.info(f"The asked key '{key_to_check}' is not there")
        return


def analyzer(dict_df: dict[str, pd.DataFrame],
             log: logger.logging.Logger
             ) -> None:
    """Go through each key and analyse the data"""
    if not dict_df:
        return
    for key, df in dict_df.items():
        attacker = AttackTypeTimeAnalyzer(log)
        attacker.time_analyzer(key, df)


def analyze_attack_time(df: pd.DataFrame, log: logger.logging.Logger,
                        attack_type: str | None = None) -> None:
    """Analysing the attacks be spliting the rows
    the df should have the following columns with examples:
        set: [set_04, set_01]
        category: [test_04, test_01]
        vehicle: [unknown_vehicle, known_vehicle]
        attack_scenario: [unknown_attack, known_attack]
        data_label: [dos, fuzzing, force-neutral]
        attack: [attacked, attack-free]
        n_rows  [402001, 920350, 154255, 904145, 839873]
    """

    splitted_dict: dict[str, pd.DataFrame] = split_on_column(
        df, column='attack', log=log)
    check_splited_df(splitted_dict, log)

    splitted_attack: dict[str, pd.DataFrame] = split_on_column(
        splitted_dict['attacked'], column='data_label', log=log)
    check_splited_df(splitted_attack, log, attack_type)

    analyzer(splitted_attack, log)


if __name__ == '__main__':
    pass
