"""
Get, check and set all the files in the data directory
"""

import os
import sys
from pathlib import Path

if __name__ == "__main__" or __package__ is None:
    # add project root (two levels up) to sys.path
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import src.utils.config_loader as cfg_loader


def get_config() -> dict[str, str | list[str]]:
    """Load and check the keys in the config-yaml file"""
    dir_names: dict[str, str | list[str]] = cfg_loader.load_yaml(name="data")
    main_keys = ['base', 'sets', 'subsets']

    key_flag: bool = False
    for key in main_keys:
        if dir_names.get(key) is None:
            print(f"Error! '{key}' does not exsit in the confog-yaml file\n")
            key_flag = True
    if key_flag:
        sys.exit("Error! There should be: 'base', 'sets', 'subsets'.\n")
    return dir_names


def locate_subdirectory_files(dir_names: dict[str, str | list[str]]
                              ) -> dict[str, dict[str, Path]]:
    """check the dirs and get path for the subdirs"""
    project_root = Path(__file__).resolve().parents[2]
    base_value = dir_names["base"]

    if isinstance(base_value, list):
        raise ValueError("Expected 'base' to be a string, got a list instead.")

    base_path: Path = project_root / Path(base_value)

    paths: dict[str, dict[str, Path]] = {}

    for dir_i in dir_names["sets"]:
        paths[dir_i] = {}
        for sub in dir_names["subsets"]:
            paths[dir_i][sub] = Path(base_path / dir_i / sub)
    return paths


def build_catalog(subdirs: dict[str, dict[str, Path]]):
    """
    Building a catalog of the files.
    There are not too many files, so for the sake of the
    simplicity we can read them here.
    """
    paths: dict[str, dict[str, list[Path]]] = {}
    for key, value in subdirs.items():
        paths[key] = {}
        for dir_i, sub_i in value.items():
            paths[key][dir_i] = list(sub_i.glob("*.csv"))
    return paths


def validate_files():
    ...


def load_subset():
    ...


if __name__ == "__main__":
    cfg: dict[str, str | list[str]] = get_config()
    subdirs_path: dict[str, dict[str, Path]] = locate_subdirectory_files(cfg)
    build_catalog(subdirs_path)
