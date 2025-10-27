"""
Preprocessing the data
statistics and visulisations
"""

import sys
from pprint import pformat
from pathlib import Path
from typing import Any
from glob import glob
from dataclasses import dataclass, field
import pandas as pd


try:
    from ..utils import config_loader as cfg_loader
    from .validate_can import run_validate as can
    from .validate_otids import run_validate as otids
    from ..utils import logger
    from . import tools_preprocess as tools
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.data_io.validate_can import run_validate as can
    from src.data_io.validate_otids import run_validate as otids
    from src.utils import config_loader as cfg_loader
    from src.utils import logger
    import src.data_io.tools_preprocess as tools


@dataclass
class OTIDSStats:
    """Stats and analysis of the data in OTIDS"""
    shape_dict: dict[str, tuple[int, int]] = field(default_factory=dict)
    duplicate_sum: dict[str, int] = field(default_factory=dict)
    can_id_unique: dict[str, int] = field(default_factory=dict)
    time_sanity: dict[str, Any] = field(default_factory=dict)
    time_describe: dict[str, pd.Series] = field(default_factory=dict)


def mk_catalog(cfg: dict[str, Any]) -> dict[str, list[Path]]:
    """make catalog of all the files"""
    project_root = Path(__file__).resolve().parents[2]
    base_dir: str = cfg['base']

    base_path: Path = project_root / base_dir
    catalog: dict[str, list[Path]] = {}

    subsets = cfg.get('subsets', {})
    if isinstance(subsets, dict):
        subset_names = list(subsets.keys())
    elif isinstance(subsets, list):
        subset_names = subsets
    else:
        subset_names = []

    for name in subset_names:
        subset_path = base_path / name
        pattern = str(subset_path / '**' / '*')
        paths = [Path(f) for f in glob(pattern, recursive=True)]
        files = [p for p in paths if p.is_file()]
        catalog[name] = files

    return catalog


def process_otids(files: list[Path], log: logger.logging.Logger) -> None:
    """Preprocessing OTIDS"""
    otidsst = OTIDSStats()
    for f_i in files:
        df = pd.read_parquet(f_i)
        path = str(tools.get_short_path(f_i, n_parts=2))
        otidsst.shape_dict[path] = df.shape
        otidsst.duplicate_sum[path] = int(df.duplicated().sum())
        # Time sanity
        otidsst.time_sanity[path] = df['Timestamp'].is_monotonic_increasing
        otidsst.time_describe[path] = df["Timestamp"].diff().describe()
        otidsst.can_id_unique[path] = df['CAN_ID'].nunique()
    dump_otids_stats(otidsst, log)


def dump_otids_stats(otidsst: OTIDSStats, log: logger.logging.Logger) -> None:
    """Log the statistics of the OTIDS otidsst"""
    _log_dump(otidsst.shape_dict, 'OTIDS shape', log)
    _log_dump(otidsst.duplicate_sum, 'OTIDS duplications', log)
    _log_dump(otidsst.can_id_unique, 'OTIDS.CAN.ID nunique', log)
    _log_dump(otidsst.time_sanity, 'OTIDS.Timestamp mono_increases', log)
    _log_dump(otidsst.time_describe, 'OTIDS.Timestamp difference-describe', log)


def _log_dump(info: dict[str, Any],
              msg: str,
              log: logger.logging.Logger
              ) -> None:
    """Log dictionaries in a readable format"""
    log.info(f"{msg}:\n{pformat(info)}")


def run_processed(log: logger.logging.Logger,
                  do_validations: bool = False
                  ) -> None:
    """Run all the processing"""
    if do_validations:
        otids(log=log)
        can(log=log, do_validation=False)
    required_keys = ["base", "subsets", "data_format"]
    cfg = cfg_loader.get_config(log, required_keys, "preprocessing")
    catalog: dict[str, list[Path]] = mk_catalog(cfg)
    process_otids(catalog["OTIDS"], log)


if __name__ == '__main__':
    run_processed(log=logger.setup_logger('preprocess.log'))
