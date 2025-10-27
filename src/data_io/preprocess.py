"""
Preprocessing the data
statistics and visulisations
"""

import sys
import json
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
    for f_i in files:
        df_i = pd.read_parquet(f_i)
        f_path = str(tools.get_short_path(f_i, n_parts=2))
        shape_dict[f_path] = df_i.shape
    log.info(f"Shpes of OTIDS data: {json.dumps(shape_dict, indent=4)}")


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
