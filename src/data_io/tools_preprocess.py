"""Tools for running the preprocessing of the data"""

import sys
from pathlib import Path
from glob import glob
from typing import Any
from pprint import pformat
import matplotlib.pyplot as plt
import numpy as np

try:
    from ..utils import logger
    from . import schemas
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.data_io import schemas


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


def create_subplots(
        n_plots: int, figsize: tuple[int, int] = (15, 10)) -> tuple[Any, Any]:
    """
    Create a simple figure with n subplots.
    Args:
        n_plots: Number of subplots needed
        figsize: Figure size (width, height)

    Returns:
        Tuple of (figure, axes)
    """
    # Calculate rows and columns
    if n_plots <= 2:
        rows, cols = 1, n_plots
    elif n_plots <= 4:
        rows, cols = 2, 2
    elif n_plots <= 6:
        rows, cols = 2, 3
    else:
        cols = int(np.ceil(np.sqrt(n_plots)))
        rows = int(np.ceil(n_plots / cols))

    fig, axes = plt.subplots(rows, cols, figsize=figsize)

    if isinstance(axes, np.ndarray):
        axes = list(axes.ravel())
    else:
        axes = [axes]

    total_subplots = rows * cols
    if n_plots < total_subplots:
        for i in range(n_plots, total_subplots):
            if i < len(axes):
                axes[i].axis('off')

    return fig, axes


def log_dump(info: dict[str, Any],
             msg: str,
             log: logger.logging.Logger
             ) -> None:
    """Log dictionaries in a readable format"""
    log.info(f"{msg}:\n{pformat(info)}")


def dump_otids_stats(otidsst: schemas.OTIDSStats,
                     log: logger.logging.Logger) -> None:
    """Log the statistics of the OTIDS otidsst"""
    log_dump(otidsst.head5_dict, 'OTIDS head5', log)
    log_dump(otidsst.shape_dict, 'OTIDS shape', log)
    log_dump(otidsst.duplicate_sum, 'OTIDS duplications', log)
    log_dump(otidsst.can_id_unique, 'OTIDS.CAN.ID nunique', log)
    log_dump(otidsst.time_sanity, 'OTIDS.Timestamp mono_increases', log)
    log_dump(otidsst.time_describe, 'OTIDS.Timestamp diff-describe', log)
