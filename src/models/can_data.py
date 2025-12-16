"""
CAN Bus Data File Management Module.

This module provides utilities for discovering, validating,
and cataloging CAN bus data files from a structured directory
hierarchy. It loads configuration from YAML files and builds
a comprehensive catalog of CSV files for anomaly detection
analysis.

The module follows a pipeline pattern:
1. Load configuration from YAML (sets, subsets, base directory)
2. Locate subdirectories based on configuration
3. Build a catalog of all CSV files in the directory structure
4. Validate files (check existence, non-empty size)
5. Return cleaned catalog with validation statistics
"""

import re
import sys
from pathlib import Path
import pandas as pd

try:
    from ..utils import config_loader as cfg_loader
    from ..utils import logger
    from .ensemble_learning_schema import InputData
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import config_loader as cfg_loader
    from src.utils import logger
    from src.models.ensemble_learning_schema import InputData


class CANDataCatalog:
    """Get the data for modeling"""
    def __init__(self, data_cfg: InputData, base_dir: Path):
        self.base_path = base_dir / data_cfg.base_path
        self.sets = data_cfg.sets
        self.train_subdirs = data_cfg.train
        self.test_subdirs = data_cfg.test
        self.data_format = data_cfg.data_format

    def _glob_files(self, dir_path):
        ext = self.data_format
        if not ext.startswith("*."):
            ext = f"*.{ext}"
        return list(Path(dir_path).glob(ext))

    def get_train_files(self):
        """
        Docstring für get_train_files

        :param self: Beschreibung
        """
        files = []
        for set_name in self.sets:
            set_path = self.base_path / set_name
            for sub in self.train_subdirs:
                files.extend(self._glob_files(set_path / sub))
        return files

    def get_test_files(self):
        """
        Docstring für get_test_files

        :param self: Beschreibung
        """
        files = []
        for set_name in self.sets:
            set_path = self.base_path / set_name
            for sub in self.test_subdirs:
                files.extend(self._glob_files(set_path / sub))
        return files

    def get_summary(self):
        """OPTIONAL: A table summarizing counts per folder."""
        summary = {}
        for set_name in self.sets:
            set_path = self.base_path / set_name
            summary[set_name] = {}
            for sub in self.train_subdirs + self.test_subdirs:
                full = set_path / sub
                summary[set_name][sub] = len(self._glob_files(full))
        return summary


def locate_subdirectory_files(dir_names: dict[str, str | list[str]]
                              ) -> dict[str, dict[str, Path]]:
    """
    Build directory paths for all sets and subsets.

    Args:
        dir_names: Configuration containing 'base', 'sets',
        and 'subsets'

    Returns:
        Dictionary mapping set names to subset names to
        directory paths

    Raises:
        ValueError: If 'base' is not a string
    """
    project_root = Path(__file__).resolve().parents[2]
    base_value = dir_names["base"]

    if isinstance(base_value, list):
        raise ValueError("Expected 'base' to be a string, but "
                         f"got a {type(base_value).__name__} instead.")

    base_path: Path = project_root / base_value

    return {
        set_name: {
            subset_name: base_path / set_name / subset_name
            for subset_name in dir_names["subsets"]
        }
        for set_name in dir_names["sets"]
    }


def build_catalog(subdirs: dict[str, dict[str, Path]]
                  ) -> dict[str, dict[str, list[Path]]]:
    """
    Build a catalog of CSV files from subdirectories.

    Args:
        subdirs: Dictionary mapping set names to subdirectory
        paths

    Returns:
        Dictionary mapping set names to subdirectory names
        to CSV file lists
    """
    return {
        set_name: {
            subdir_name: list(subdir_path.glob("*.csv"))
            for subdir_name, subdir_path in subdirs_dict.items()
        }
        for set_name, subdirs_dict in subdirs.items()
    }


def validate_files(file_catalog: dict[str, dict[str, list[Path]]],
                   log: logger.logging.Logger
                   ) -> dict[str, dict[str, list[Path]]]:
    """
    Check the csv files and remove invalid ones.

    Returns:
        - cleaned_catalog: The catalog with invalid files removed
    """
    removed_stats: dict[str, dict[str, int]] = {}

    for key, value in file_catalog.items():
        removed_stats[key] = {}
        for sub_dir, csv_files in value.items():
            # Create a list of valid files
            valid_files = []
            removed_count = 0

            for f in csv_files:
                # Check if file exists first
                if not f.is_file():
                    log.warning(f"Warning! '{f.stem}' is not a file, "
                                f"dropped from '{sub_dir}' inside '{key}'")
                    removed_count += 1
                    continue

                # Only check file size if file exists
                if not f.stat().st_size > 1:
                    log.warning(f"Warning! '{f.stem}' is empty, "
                                f"dropped from '{sub_dir}' inside '{key}'")
                    removed_count += 1
                    continue

                # File is valid
                valid_files.append(f)

            # Replace the original list with the validated list
            file_catalog[key][sub_dir] = valid_files
            removed_stats[key][sub_dir] = removed_count

    # Print summary of validation results
    total_removed = sum(
            sum(stats.values()) for stats in removed_stats.values())
    if total_removed > 0:
        log.info(
            f"Validation complete. Total files removed: {total_removed}")
    else:
        log.info("Validation complete. All files are valid.")

    return file_catalog


def log_data_summary(file_catalog: dict[str, dict[str, list[Path]]],
                     log: logger.logging.Logger) -> None:
    """
    Log the main dirs, subdirs, and number of files in
    the catalog
    """
    subdirs = \
        list(list(file_catalog.values())[0].keys()) if file_catalog else []

    # Calculate total number of files across all sets and subdirs
    total_files = sum(
        len(files)
        for set_dict in file_catalog.values()
        for files in set_dict.values()
    )

    log.info("Summary of the file catalog:\n"
             f"\t\t- Main dirs are: {list(file_catalog.keys())}\n"
             f"\t\t- Subdirs are: {subdirs}\n"
             f"\t\t- Total number of files: {total_files}")


def mk_catalog(log: logger.logging.Logger
               ) -> tuple[dict[str, dict[str, list[Path]]],
                          dict[str, str | list[str]]]:
    """build and return a catalog of files"""
    required_keys = ["base", "cleaned_base", "sets", "subsets", "drop_nan"]
    cfg: dict[str, str | list[str]] = \
        cfg_loader.get_config(log, required_keys, f_name='data')
    subdirs_path: dict[str, dict[str, Path]] = locate_subdirectory_files(cfg)
    all_file_catalog: dict[str, dict[str, list[Path]]] = \
        build_catalog(subdirs_path)

    # Get both the cleaned catalog and validation stats
    catalog: dict[str, dict[str, list[Path]]] = \
        validate_files(all_file_catalog, log)
    log_data_summary(all_file_catalog, log)
    return catalog, cfg


def classify_from_path(paths: list[Path], log: logger.logging.Logger,
                       check_attack: bool = True
                       ) -> pd.DataFrame:
    """
    Classify the files manually based on the names of dirs
    the dirs are catagorized as:
    tree -d data/processed/can-train-and-test/
        data/processed/can-train-and-test/
        ├── set_01
        │   ├── test_01_known_vehicle_known_attack
        │   ├── test_02_unknown_vehicle_known_attack
        │   ├── test_03_known_vehicle_unknown_attack
        │   ├── test_04_unknown_vehicle_unknown_attack
        │   └── train_01
        ├── set_02
        │   ├── test_01_known_vehicle_known_attack
        │   ├── test_02_unknown_vehicle_known_attack
        │   ├── test_03_known_vehicle_unknown_attack
        │   ├── test_04_unknown_vehicle_unknown_attack
        │   └── train_01
        ├── set_03
        │   ├── test_01_known_vehicle_known_attack
        │   ├── test_02_unknown_vehicle_known_attack
        │   ├── test_03_known_vehicle_unknown_attack
        │   ├── test_04_unknown_vehicle_unknown_attack
        │   └── train_01
        └── set_04
            ├── test_01_known_vehicle_known_attack
            ├── test_02_unknown_vehicle_known_attack
            ├── test_03_known_vehicle_unknown_attack
            ├── test_04_unknown_vehicle_unknown_attack
            └── train_01

        25 directories
    """
    records: list[dict[str, str | Path | int | None]] = []
    patterns = {
        'set': r'(?i)set_(\d+)',
        'category': r'(?i)(test_\d+|train_\d+)',
        'vehicle': r'(?i)(known|unknown)_vehicle',
        'attack_scenario': r'(?i)(known|unknown)_attack',
        'data_label': (
            r'(?i)(DoS|force-neutral|rpm|standstill|double|'
            r'fuzzing|interval|speed|systematic|triple|'
            r'accessory|attack-free)(?=-\d)'),
        }

    for p in paths:
        results: dict[str, str | None] = {}
        for key, pattern in patterns.items():
            match_i = re.search(pattern, str(p))
            if match_i:
                results[key] = match_i.group(0).lower()
            else:
                results[key] = None

        attack: str = "unknown"
        n_rows: int | str = "unknown"

        if check_attack:
            attack, n_rows = _check_attack(p, log)

        records.append({
            'path': p,
            'set': results.get('set'),
            'category': results.get('category'),
            'vehicle': results.get('vehicle'),
            'attack_scenario': results.get('attack_scenario'),
            'data_label': results.get('data_label'),
            'attack': attack,
            'n_rows': n_rows
        })

    return pd.DataFrame(records)


def _check_attack(path: Path, log: logger.logging.Logger
                  ) -> tuple[str, int | str]:
    """read the files and check if they are attacked or not"""
    try:
        df = pd.read_parquet(path, columns=["attack"])
        n_rows = df.shape[0]
    except (FileExistsError, FileNotFoundError, IOError, KeyError) as err:
        log.error(f"Error in reading: '{path}' with error:\n{err}\n")
        return "unknown", "unknown"

    if (df["attack"] == 1).any():
        del df
        return "attacked", n_rows

    return "attack-free", n_rows


def filter_selected_files(
        df: pd.DataFrame,
        selected_files: dict[str, list[str] | dict[str, list[str]]],
        log: logger.logging.Logger
        ) -> pd.DataFrame:
    """
    Filter the provided DataFrame to keep only rows that
    match the selections stored in self.selected_files.
    Parameters

    df : pd.DataFrame
        Input DataFrame to be filtered. Must contain the
        columns:
        'set', 'vehicle', 'attack_scenario', 'data_label',
        'attack', 'category'.

    Returns
    -------
    pd.DataFrame
            A filtered view of df containing only rows
            that match all selection lists in
            self.selected_files.
    """

    sel = selected_files

    cat_sel = sel.get("category", [])
    if isinstance(cat_sel, dict):
        train = cat_sel.get("train", [])
        test = cat_sel.get("test", [])
        categories = list(train) + list(test)
    else:
        categories = list(cat_sel)
    categories = [item.lower() for item in categories]
    try:
        return df[
            df["set"].isin(sel["set"])
            & df["vehicle"].isin(sel["vehicle"])
            & df["attack_scenario"].isin(sel["attack_scenario"])
            & df["data_label"].isin(sel["data_label"])
            & df["attack"].isin(sel["attack"])
            & df["category"].isin(categories)
        ]
    except KeyError as kerr:
        log.error("Error! Failed to select the files based on"
                  f" the key provided\n{kerr}\n")
        return pd.DataFrame()


if __name__ == "__main__":
    mk_catalog(log=logger.setup_logger(log_name='make_catalog.log'))
