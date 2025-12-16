"""
Validate and write data from OTIDS and write them in binary
format for compression
"""

import sys
import re
from pathlib import Path
from typing import Any
import pandas as pd

try:
    from ..utils import config_loader as cfg_loader
    from .otids_data import mk_catalog
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.data_io.otids_data import mk_catalog
    from src.utils import config_loader as cfg_loader


def _get_list_files(catalog: dict[str, list[Path]]) -> list[Path]:
    """Return a flat list of all file Paths in the catalog."""
    return [path for files in catalog.values() for path in files]


def _validate_file_contents(
        f_i: Path, pattern: re.Pattern) -> pd.DataFrame:
    """Read the check the files"""
    records = []
    with open(f_i, "r", encoding='utf8') as f:
        for line in f:
            m = pattern.match(line)
            if not m:
                continue
            ts, can_id, rtr, dlc, data_str = m.groups()
            data = data_str.strip().split()
            data += [None] * (8 - len(data))
            base: list[Any] = [float(ts), can_id, rtr, int(dlc)]
            records.append(base + data[:8])
    cols = ["Timestamp", "CAN_ID", "RTR", "DLC"] + \
        [f"DATA[{i}]" for i in range(8)]
    return pd.DataFrame(records, columns=cols)


def _find_value_by_key(data_list: list[dict],
                       search_key: str,
                       default=None
                       ) -> str | None:
    """Find value by key (case-insensitive)."""
    search_key_lower = search_key.lower()
    for item in data_list:
        for key, value in item.items():
            if key.lower() == search_key_lower:
                return value
    return default


def _label_data(df: pd.DataFrame, label: str | None) -> pd.DataFrame:
    """Label the data frame"""
    df['label'] = [label for _ in range(len(df))]
    return df


def _parquet_df(
        df: pd.DataFrame, cfg: dict[str, Any], f_path: Path,
        log: logger.logging.Logger) -> None:
    """Parquet the data to a new file in cleaned path"""
    try:
        cleaned_base_config = cfg['cleaned_base']

        if isinstance(cleaned_base_config, list) and cleaned_base_config:
            replacement_dict = cleaned_base_config[0]
            raw_path = list(replacement_dict.keys())[0]
            processed_path = list(replacement_dict.values())[0]
        else:
            log.error("Invalid cleaned_base configuration")
            return

        file_path_str = str(f_path)
        if raw_path in file_path_str:
            new_path_str = file_path_str.replace(raw_path, processed_path)

            write_path = Path(new_path_str).with_suffix('.parquet.gzip')
        else:
            log.warning(f"Raw path '{raw_path}' not found in: {f_path}")
            return

        write_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_parquet(write_path, index=False, compression='gzip')
        log.info(f"Successfully wrote parquet file: {write_path}")

    except KeyError as e:
        log.error(f"Configuration key missing: {e}")
        raise
    except (OSError, ValueError) as e:
        log.error(f"File operation failed: {e}")
        raise


def validate_files(catalog: dict[str, list[Path]],
                   cfg: dict[str, Any],
                   log: logger.logging.Logger
                   ) -> None:
    """validate data and write them in the prcesse dir"""
    txt_cfg: dict[str, Any] = cfg_loader.load_yaml('txt')
    labels: list[dict[str, str]] = txt_cfg['labels']
    all_files: list[Path] = _get_list_files(catalog)
    pattern = re.compile(
        r"Timestamp:\s*(\S+)\s*ID:\s*(\S+)\s*(\S+)\s*DLC:\s*(\d+)\s*(.*)")
    for f_i in all_files:
        df_i: pd.DataFrame = _validate_file_contents(f_i, pattern)
        label = _find_value_by_key(labels, str(f_i.stem))
        df_i = _label_data(df_i, label=label)
        _parquet_df(df_i, cfg, f_i, log)


def run_validate(log: logger.logging.Logger,
                 do_validation: bool = True
                 ) -> dict[str, list[Path]]:
    """Run validataion"""
    cfg: dict[str, Any]
    catalog: dict[str, list[Path]]
    catalog, cfg = mk_catalog(log=log)
    if do_validation:
        validate_files(catalog, cfg, log)

    return catalog


if __name__ == '__main__':
    run_validate(log=logger.setup_logger(log_name='validate_otids.log'))
