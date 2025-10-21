"""
To validate all the data and log the info and statistics
from all the csv files
"""

import sys
from pathlib import Path
from typing import Iterator
from typing import Any
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    df = pd.read_csv(f_path, sep=',')
    if not _check_columns_names(df, expected_columns, f_path.stem, log):
        return None
    df.drop_duplicates(inplace=True)
    df = _check_nans(df, f_path, log)
    if df.empty:
        return None
    return df[expected_columns]


def _check_columns_names(
        df: pd.DataFrame, expected_columns: list[str],
        f_name: str, log: logger.logging.Logger) -> bool:
    """Make sure all the files have the main columns"""
    actual_columns = list(df.columns)

    if all(x in expected_columns for x in set(actual_columns)):
        return True
    log.warning(f"Columns in '{f_name}' does not contain the needed ones")
    return False


def _check_nans(df: pd.DataFrame,
                f_path: Path,
                log: logger.logging.Logger) -> pd.DataFrame:
    """check weathere there is Nan in data"""
    nan_counts: pd.Series = df.isna().sum()
    if (nan_counts > 0).any():
        log.warning(f"There is Nan in: {f_path}:\n\t{nan_counts}\n"
                    "\tThe rows contains with missing data is droped.")
        df = df.dropna(ignore_index=True)
    return df


def validate_file(catalog_files: dict[str, dict[str, list[Path]]],
                  log: logger.logging.Logger
                  ) -> None:
    """Validate files"""
    cvs_cfg: dict[str, Any] = cfg_loader.load_yaml('cvs')
    excepted_columns: list[str] = cvs_cfg['columns']
    for _, _, f_i in iterate_files(catalog_files):
        check_cvs(f_i, excepted_columns, log)


def _worker(f_path: Path,
            expected_columns: list[str],
            log: logger.logging.Logger
            ) -> tuple[Path, bool]:
    """Worker: call check_cvs for a single file"""
    try:
        df = check_cvs(f_path, expected_columns, log)
        return (f_path, df is not None)
    except (pd.errors.ParserError, UnicodeDecodeError) as err:
        log.error(f"Error reading '{f_path}': {err}")
        return (f_path, False)


def _get_files_to_checks(catalog_files: dict[str, dict[str, list[Path]]],
                         check_percentage: float,
                         log: logger.logging.Logger
                         ) -> list[Path]:
    """Get the list with desired number of file paths"""
    all_files = [f for _, _, f in iterate_files(catalog_files)]

    nn = len(all_files)
    if check_percentage < 1.0:
        num = int(check_percentage*nn)
        log.info(f"'{num}' files outs of '{nn}' are checked")
        all_files = random.sample(all_files, num)
    else:
        log.info(f"All files outs ,'{nn}' files, are checked")

    return all_files


def validate_file_parallel(
        catalog_files: dict[str, dict[str, list[Path]]],
        log: logger.logging.Logger,
        max_worker: int = 8,
        check_percentage: float = 1.0
        ) -> None:
    """"Validate data in parallel"""

    cvs_cfg: dict[str, Any] = cfg_loader.load_yaml('cvs')
    files_to_check: list[Path] = _get_files_to_checks(
        catalog_files, check_percentage, log)

    expected_columns: list[str] = cvs_cfg['columns']

    results: list[tuple[Path, bool]] = []
    with ThreadPoolExecutor(max_workers=max_worker) as executer:
        future_to_file = {executer.submit(
            _worker, f, expected_columns, log): f for f in files_to_check}

        for future in as_completed(future_to_file):
            f_path, success = future.result()
            results.append((f_path, success))
            if not success:
                log.warning(f"[FAILED] {f_path.stem}")
    total_ok: int = sum(s for _, s in results)
    log.info(f"Number of files passed validations: '{total_ok}'")


if __name__ == '__main__':
    LOG = logger.setup_logger(log_name='validate_data.log')
    catalog: dict[str, dict[str, list[Path]]] = mk_catalog(log=LOG)
    validate_file_parallel(catalog, log=LOG, check_percentage=0.1)
