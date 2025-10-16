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

import sys
from pathlib import Path

if __name__ == "__main__" or __package__ is None:
    # add project root (two levels up) to sys.path
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import src.utils.config_loader as cfg_loader


def get_config() -> dict[str, str | list[str]]:
    """
    Load and validate the configuration from the YAML file.

    Returns:
        Configuration dictionary with validated keys

    Raises:
        SystemExit: If required keys are missing from config
    """
    dir_names: dict[str, str | list[str]] = cfg_loader.load_yaml(name="data")
    required_keys = ['base', 'sets', 'subsets']

    missing_keys = [key for key in required_keys if dir_names.get(key) is None]

    if missing_keys:
        missing_str = "', '".join(missing_keys)
        print(f"Error! Missing key(s) '{missing_str}' in the config YAML file")
        sys.exit(f"Error! Required keys are: {', '.join(required_keys)}")

    return dir_names


def locate_subdirectory_files(dir_names: dict[str, str | list[str]]
                              ) -> dict[str, dict[str, Path]]:
    """
    Build directory paths for all sets and subsets.

    Args:
        dir_names: Configuration containing 'base', 'sets', and 'subsets'

    Returns:
        Dictionary mapping set names to subset names to directory paths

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
        subdirs: Dictionary mapping set names to subdirectory paths

    Returns:
        Dictionary mapping set names to subdirectory names to CSV file lists
    """
    return {
        set_name: {
            subdir_name: list(subdir_path.glob("*.csv"))
            for subdir_name, subdir_path in subdirs_dict.items()
        }
        for set_name, subdirs_dict in subdirs.items()
    }


def validate_files(file_catalog: dict[str, dict[str, list[Path]]]
                   ) -> tuple[dict[str, dict[str, list[Path]]],
                              dict[str, dict[str, int]]]:
    """
    Check the csv files and remove invalid ones.

    Returns:
        tuple: (cleaned_catalog, removed_files_stats)
            - cleaned_catalog: The catalog with invalid files removed
            - removed_files_stats: Stats about removed files per set & subset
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
                    print(f"Warning! '{f.stem}' is not a file, "
                          f"dropped from '{sub_dir}' inside '{key}'")
                    removed_count += 1
                    continue

                # Only check file size if file exists
                if not f.stat().st_size > 1:
                    print(f"Warning! '{f.stem}' is empty, "
                          f"dropped from '{sub_dir}' inside '{key}'")
                    removed_count += 1
                    continue

                # File is valid
                valid_files.append(f)

            # Replace the original list with the validated list
            file_catalog[key][sub_dir] = valid_files
            removed_stats[key][sub_dir] = removed_count

    return file_catalog, removed_stats


if __name__ == "__main__":
    cfg: dict[str, str | list[str]] = get_config()
    subdirs_path: dict[str, dict[str, Path]] = locate_subdirectory_files(cfg)
    all_file_catalog: dict[str, dict[str, list[Path]]] = \
        build_catalog(subdirs_path)

    # Get both the cleaned catalog and validation stats
    catalog, validation_stats = validate_files(all_file_catalog)

    # Print summary of validation results
    total_removed = sum(
        sum(stats.values()) for stats in validation_stats.values())
    if total_removed > 0:
        print(f"\nValidation complete. Total files removed: {total_removed}")
    else:
        print("\nValidation complete. All files are valid.")
