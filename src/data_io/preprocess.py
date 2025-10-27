"""
Preprocessing the data
statistics and visulisations
"""

import sys
from pprint import pformat
from pathlib import Path
from typing import Any
from glob import glob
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
    shape_dict: dict[str, tuple[int, int]] = {}
    duplicate_sum: dict[str, int] = {}
    can_id_unique: dict[str, int] = {}
    time_sanity: dict[str, Any] = {}
    time_describe: dict[str, pd.Series] = {}
    for f_i in files:
        df = pd.read_parquet(f_i)
        f_path = str(tools.get_short_path(f_i, n_parts=2))
        shape_dict[f_path] = df.shape
        duplicate_sum[f_path] = int(df.duplicated().sum())
        # Time sanity
        time_sanity[f_path] = df['Timestamp'].is_monotonic_increasing
        time_describe[f_path] = df["Timestamp"].diff().describe()
        can_id_unique[f_path] = df['CAN_ID'].nunique()
        # print(df["DLC"].value_counts().sort_index())
    _log_dump(shape_dict, 'OTIDS shape', log)
    _log_dump(duplicate_sum, 'OTIDS duplications', log)
    _log_dump(can_id_unique, 'OTIDS.CAN.ID nunique', log)
    _log_dump(time_sanity, 'OTIDS.Timestamp mono_increases', log)
    _log_dump(time_describe, 'OTIDS.Timestamp difference descriptions', log)


def _log_dump(data: dict[str, Any],
              dict_typ: str,
              log: logger.logging.Logger
              ) -> None:
    """Log dictionaries in a readable format"""
    log.info(f"{dict_typ}:\n{pformat(data)}")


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
