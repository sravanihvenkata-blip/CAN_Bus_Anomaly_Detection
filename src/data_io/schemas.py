"""
All the dataclasses and schemas in the data_io
"""

from dataclasses import dataclass, field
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
