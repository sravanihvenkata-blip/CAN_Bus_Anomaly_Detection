"""
To validate all the data and log the info and statistics
from all the csv files
"""

import sys
from pathlib import Path
from typing import Iterator
from typing import Any
import pandas as pd


try:
    from ..utils import config_loader as cfg_loader
    from .can_data import mk_catalog
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.data_io.can_data import mk_catalog
    from src.utils import config_loader as cfg_loader


def iterate_files(catalog_files: dict[str, dict[str, list[Path]]]
                  ) -> Iterator[tuple[str, str, Path]]:
    """
    Yield (set_name, subset_name, file_path) for every file
    in the catalog.
    """
    for set_name, subsets in catalog_files.items():
        for subset_name, subset_list in subsets.items():
            yield from ((set_name, subset_name, f) for f in subset_list)


def check_cvs(
        f_path: Path, expected_columns: list[str],
        log: logger.logging.Logger) -> pd.DataFrame | None:
    """Open the CSV file and validate its columns"""
    df = pd.read_csv(f_path, sep=',', nrows=5)
    if not _check_columns_names(df, expected_columns, f_path.stem, log):
        return None

    return df


def _check_columns_names(
        df: pd.DataFrame, expected_columns: list[str],
        f_name: str, log: logger.logging.Logger) -> bool:
    """Make sure all the files have the main columns"""
    actual_columns = list(df.columns)

    if all(x in expected_columns for x in set(actual_columns)):
        return True
    log.warning(f"Columns in '{f_name}' does not contain the needed ones")
    return False


def validate_file(catalog_files: dict[str, dict[str, list[Path]]],
                  log: logger.logging.Logger
                  ) -> None:
    """Validate files"""
    cvs_cfg: dict[str, Any] = cfg_loader.load_yaml('cvs')
    columns: list[str] = cvs_cfg['columns']
    for _, _, f_i in iterate_files(catalog_files):
        check_cvs(f_i, columns, log)


if __name__ == '__main__':
    LOG = logger.setup_logger(log_name='validate_data.log')
    catalog: dict[str, dict[str, list[Path]]] = mk_catalog(log=LOG)
    validate_file(catalog, log=LOG)
