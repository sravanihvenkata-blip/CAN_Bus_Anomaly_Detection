"""
All the dataclasses and schemas in the data_io
"""

from pathlib import Path
from dataclasses import dataclass, field
from pydantic import BaseModel
from typing import Any
import pandas as pd


@dataclass
class OTIDSStats:
    """Stats and analysis of the data in OTIDS"""
    head5_dict: dict[str, pd.DataFrame] = \
        field(default_factory=dict)
    shape_dict: dict[str, tuple[int, int]] = field(default_factory=dict)
    duplicate_sum: dict[str, int] = field(default_factory=dict)
    can_id_unique: dict[str, int] = field(default_factory=dict)
    time_sanity: dict[str, Any] = field(default_factory=dict)
    time_describe: dict[str, pd.Series] = field(default_factory=dict)


class GeneralInfo(BaseModel):
    """General setting for each path"""
    path: Path
    init_time: float
    final_time: float
    duration: float
    n_rows: int
    avg_msg_sec: float
    n_can_id: int


class AttackInfo(BaseModel):
    """Info about the attack"""
    n_attack: int
    ratio_per_file: float
    frequency: float
    n_effected_cans: int
    ratio_effected_cans: float
