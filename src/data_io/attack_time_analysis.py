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

import pandas as pd

try:
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger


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


def check_splited_df(dict_df: dict[str, pd.DataFrame] | None,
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

    splitted_dict: dict[str, pd.DataFrame] = split_on_column(df, 'attack', log)
    check_splited_df(splitted_dict, log)

    splitted_attack: dict[str, pd.DataFrame] = \
        split_on_column(splitted_dict['attack'], column='data_label', log=log)
    check_splited_df(splitted_attack, log, attack_type)


if __name__ == '__main__':
    pass
