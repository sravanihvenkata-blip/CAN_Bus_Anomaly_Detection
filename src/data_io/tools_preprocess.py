"""Tools for running the preprocessing of the data"""

import sys
from pathlib import Path
from glob import glob
from typing import Any
from pprint import pformat

try:
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger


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


def get_short_path(file_path: Path, n_parts: int = 3) -> Path:
    """
    Get the last n parts of a path.

    Args:
        file_path: Full path to the file
        n_parts: Number of path parts to include from the end

    Returns:
        Path with only the last n parts

    Example:
        get_short_path(Path("/home/user/data/processed/OTIDS/file.txt"), 3)
        # Returns: data/processed/OTIDS/file.txt
    """
    return Path(*file_path.parts[-n_parts:])


def log_dump(info: dict[str, Any],
             msg: str,
             log: logger.logging.Logger
             ) -> None:
    """Log dictionaries in a readable format"""
    log.info(f"{msg}:\n{pformat(info)}")
