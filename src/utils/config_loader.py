"""
To load the configurations in config directory
"""

import sys
from pathlib import Path
from typing import Any

import yaml

try:
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger


class LowercaseLoader(yaml.SafeLoader):
    """A custom YAML loader that converts all string values
    to lowercase."""

    def construct_scalar(self, node) -> str:
        value = super().construct_scalar(node)
        if isinstance(value, str):
            return value.lower()
        return value


def load_yaml(name: str) -> dict[str, Any]:
    """return the loaded data in the yaml files"""
    project_root = Path(__file__).resolve().parents[2]
    config_path: Path = project_root / "config" / f"{name}.yaml"

    try:
        with open(config_path, "r", encoding="utf8") as f:
            return yaml.load(f, LowercaseLoader)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}") from e
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing YAML file {config_path}: {e}")


def get_config(log: logger.logging.Logger,
               required_keys: list[str],
               f_name: str,
               ) -> dict[str, str | list[str]]:
    """
    Load and validate the configuration from the YAML file.

    Returns:
        Configuration dictionary with validated keys

    Raises:
        SystemExit: If required keys are missing from config
    """
    dir_names: dict[str, Any] = load_yaml(name=f_name)

    missing_keys = [key for key in required_keys if dir_names.get(key) is None]

    if missing_keys:
        missing_str = "', '".join(missing_keys)
        log.error(
            f"Error! Missing key '{missing_str}' in '{f_name}' YAML file")
        sys.exit(f"Error! Required keys are: {', '.join(required_keys)}")

    return dir_names
