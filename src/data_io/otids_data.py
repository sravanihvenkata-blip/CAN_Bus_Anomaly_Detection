"""
OTIDS Data File Managment Module.
"""

import sys
from pathlib import Path
from typing import Any

try:
    from ..utils import config_loader as cfg_loader
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import config_loader as cfg_loader
    from src.utils import logger


def _process_string_entry(base_path: Path, entry: str) -> Path:
    """Process a string entry and return the full path."""
    return base_path / entry


def _process_dict_entry(base_path: Path, entry: dict[str, Any]) -> list[Path]:
    """Process a dictionary entry and return list of can-intrusion paths."""
    can_intrusion_paths = []
    can_intrusion_base = base_path / "can-intrusion"

    for value in entry.values():
        if isinstance(value, (list, tuple)):
            # Handle list of filenames
            for filename in value:
                can_intrusion_paths.append(can_intrusion_base / filename)
        elif isinstance(value, str):
            # Handle single filename
            can_intrusion_paths.append(can_intrusion_base / value)

    return can_intrusion_paths


def _locate_files(base: str,
                  files_names: list[str | dict[str, Any]]
                  ) -> dict[str, list[Path]]:
    """
    Build directory paths for all files based on configuration.

    Args:
        base: Base directory path
        files_names: List of file entries (strings or dictionaries)

    Returns:
        Dictionary with 'files' and 'can-intrusion' path lists
    """
    project_root = Path(__file__).resolve().parents[2]
    base_path = project_root / base

    files: list[Path] = []
    can_intrusion: list[Path] = []

    for entry in files_names:
        if isinstance(entry, str):
            files.append(_process_string_entry(base_path, entry))
        elif isinstance(entry, dict):
            can_intrusion.extend(_process_dict_entry(base_path, entry))

    return {"files": files, "can-intrusion": can_intrusion}


def mk_catalog(log: logger.logging.Logger
               ) -> tuple[dict[str, list[Path]], dict[str, Any]]:
    """
    Build a catalog of the OTIDS data.

    Returns:
        Dictionary with file paths organized by category
    """
    required_keys = ["base", "cleaned_base", "files", "drop_nan"]
    cfg: dict[str, Any] = \
        cfg_loader.get_config(log, required_keys, f_name='otids')

    base = cfg['base']
    files_config = cfg['files']

    if not isinstance(base, str):
        raise ValueError(f"Expected 'base' to be string, got {type(base)}")

    if not isinstance(files_config, list):
        raise ValueError(
            f"Expected 'files' to be list, got {type(files_config)}")

    catalog = _locate_files(base, files_config)

    log.info(f"Located {len(catalog['files'])} regular files")
    log.info(f"Located {len(catalog['can-intrusion'])} can-intrusion files")

    return catalog, cfg


if __name__ == '__main__':
    LOG = logger.setup_logger(log_name="OTIDS_data.log")
    result_catalog, _ = mk_catalog(log=LOG)
    total_files = sum(len(paths) for paths in result_catalog.values())
    print(f"Catalog created with {total_files} total files")
