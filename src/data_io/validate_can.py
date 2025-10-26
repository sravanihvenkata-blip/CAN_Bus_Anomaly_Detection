"""
To validate all the data and log the info and statistics
from all the csv files
"""

import sys
import random
from pathlib import Path
from typing import Iterator
from typing import Any
from dataclasses import dataclass
from dataclasses import field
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


@dataclass
class CheckInput:
    """Inputs for checking the datasets"""
    processed_path: dict[str, str]  # Path for writing cleaned data
    drop_nan: bool  # if drop nan in data
    expected_columns: list[str] = field(default_factory=list[str])


@dataclass
class CheckStats:
    """Return prameters from check_cvs"""
    success: bool | None = None  # if df
    df_len: int | None = None  # length if df
    nan_couns: pd.Series | None = None  # number of missing values if df
    path: Path | None = None  # Path of the file


def string_to_boolean(in_s: str) -> bool:
    """Converts a string ('True', 'False', case-insensitive)
    to a boolean."""
    if isinstance(in_s, bool):
        return in_s
    if in_s.lower() == 'true':
        return True
    if in_s.lower() == 'false':
        return False
    raise ValueError(f"'{in_s}' is not / cannot convert to a boolean.")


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
        f_path: Path, in_args: CheckInput, log: logger.logging.Logger
        ) -> CheckStats:
    """Open the CSV file and validate its columns"""
    df = pd.read_csv(f_path, sep=',')
    df_len = df.shape[0]
    if not _check_columns_name(df, in_args.expected_columns, f_path.stem, log):
        return CheckStats(None, None, None, None)
    df.drop_duplicates(inplace=True)
    df, nan_counts = _check_nans(df, in_args.drop_nan, f_path, log)
    if df.empty:
        return CheckStats(None, None, None, None)
    _dump_clean(df, f_path, in_args.processed_path, log)
    del df
    return CheckStats(True, df_len, nan_counts, None)


def _check_columns_name(
        df: pd.DataFrame, expected_columns: list[str],
        f_name: str, log: logger.logging.Logger) -> bool:
    """Make sure all the files have the main columns"""
    actual_columns = list(df.columns)

    if all(x in expected_columns for x in set(actual_columns)):
        return True
    log.warning(f"Columns in '{f_name}' does not contain the needed ones")
    return False


def _check_nans(df: pd.DataFrame,
                drop_nan: bool,
                f_path: Path,
                log: logger.logging.Logger
                ) -> tuple[pd.DataFrame, pd.Series]:
    """check weathere there is Nan in data"""
    nan_counts: pd.Series = df.isna().sum()
    if (nan_counts > 0).any() and drop_nan:
        log.warning(f"There is Nan in: {f_path}:\n\t{nan_counts}\n"
                    "\tThe rows contains with missing data is droped.")
        df = df.dropna(ignore_index=True)

    return df, nan_counts


def _dump_clean(
        df: pd.DataFrame,
        f_path: Path,
        write_root: dict[str, str],
        log: logger.logging.Logger
        ) -> None:
    """Write the cleaned df into a parquet file with gzip compression"""

    try:
        # Convert path from raw to processed location
        raw_path = list(write_root.keys())[0]
        processed_path = list(write_root.values())[0]

        new_path_str = str(f_path).replace(raw_path, processed_path)
        write_path = Path(new_path_str).with_suffix('.parquet.gzip')

        write_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_parquet(write_path, index=False, compression='gzip')
        log.debug(f"Successfully wrote parquet file: {write_path}")

    except ImportError as _:
        log.error("PyArrow not available. Install with: conda install pyarrow")
        log.info("Falling back to CSV format...")
        _dump_clean_csv_fallback(df, f_path, write_root, log)
    except (OSError, ValueError, TypeError, RuntimeError,
            pd.errors.EmptyDataError) as e:
        log.error(f"Parquet writing failed: {e}")
        log.info("Falling back to CSV format...")
        _dump_clean_csv_fallback(df, f_path, write_root, log)


def _dump_clean_csv_fallback(
        df: pd.DataFrame,
        f_path: Path,
        write_root: dict[str, str],
        log: logger.logging.Logger
        ) -> None:
    """Fallback function to write CSV when parquet fails"""

    try:
        raw_path = list(write_root.keys())[0]
        processed_path = list(write_root.values())[0]

        write_path = Path(str(f_path).replace(raw_path, processed_path))
        write_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(write_path, index=False)
        log.debug(f"Successfully wrote CSV file: {write_path}")

    except (OSError, ValueError, pd.errors.EmptyDataError) as e:
        log.error(f'CSV fallback writing failed: {e}')


def _worker(f_path: Path,
            in_args: CheckInput,
            log: logger.logging.Logger
            ) -> CheckStats:
    """Worker: call check_cvs for a single file"""
    checked_stats = CheckStats()
    checked_stats.path = f_path
    try:
        checked_stats = check_cvs(f_path,
                                  in_args,
                                  log)
        return checked_stats
    except (pd.errors.ParserError, UnicodeDecodeError) as err:
        log.error(f"Error reading '{f_path}': {err}")
        return checked_stats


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
        log.info(f"All files,'{nn}' files, will be checked")

    return all_files


def _log_stats(results: list[CheckStats],
               log: logger.logging.Logger,
               ) -> None:
    """log the info of the missing values"""
    passed: int = sum(1 for s in results if s.success is True)
    instances: int = sum((i.df_len or 0) for i in results)
    nan_list: list[pd.Series] = \
        [i.nan_couns for i in results if i.nan_couns is not None]
    total_missed_df = pd.DataFrame(nan_list).T
    total_missed = total_missed_df.sum(axis=1)
    files_has_missing_value = (total_missed_df != 0).any().sum()
    log.info(f"Number of files passed validations: '{passed}'")
    log.info(f"Total number of instances in all the dfs: '{instances}'")
    log.info(f"Total number of missed values: '{total_missed}'")
    log.info(f"Percent of missed values:\n'{total_missed / instances * 100}'")
    log.info(f"Number of file with missed values: '{files_has_missing_value}'")


def validate_file_parallel(
        catalog_files: dict[str, dict[str, list[Path]]],
        log: logger.logging.Logger,
        cfg: dict[str, Any],
        check_percentage: float = 1.0,
        max_worker: int = 8,
        ) -> None:
    """"Validate data in parallel"""

    cvs_cfg: dict[str, Any] = cfg_loader.load_yaml('cvs')
    files_to_check: list[Path] = _get_files_to_checks(
        catalog_files, check_percentage, log)

    worker_args = CheckInput(processed_path=cfg['cleaned_base'][0],
                             drop_nan=string_to_boolean(cfg['drop_nan']),
                             expected_columns=cvs_cfg['columns'])

    results: list[CheckStats] = []
    with ThreadPoolExecutor(max_workers=max_worker) as executer:
        future_to_file = {executer.submit(
            _worker, f, worker_args, log): f for f in files_to_check}

        for future in as_completed(future_to_file):
            checked_stats = future.result()
            results.append(checked_stats)
            if not checked_stats.success:
                if checked_stats.path is not None:
                    log.warning(f"[FAILED] {checked_stats.path.stem}")
                else:
                    log.warning(f"[FAILED] {checked_stats.path}")
    _log_stats(results, log)


def run_validate(log: logger.logging.Logger,
                 do_validatation: bool = True
                 ) -> dict[str, dict[str, list[Path]]]:
    """Run validation"""
    catalog: dict[str, dict[str, list[Path]]]
    cfg: dict[str, Any]
    catalog, cfg = mk_catalog(log=log)
    if do_validatation:
        validate_file_parallel(catalog, log=log, cfg=cfg, check_percentage=1)

    return catalog


if __name__ == '__main__':
    run_validate(log=logger.setup_logger(log_name='validate_data.log'))
