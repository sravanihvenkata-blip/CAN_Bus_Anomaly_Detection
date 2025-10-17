"""
To load the configurations in config directory
"""

from pathlib import Path
from typing import Any

import yaml


def load_yaml(name: str) -> dict[str, Any]:
    """return the loaded data in the yaml files"""
    project_root = Path(__file__).resolve().parents[2]
    config_path: Path = project_root / "config" / f"{name}.yaml"

    try:
        with open(config_path, "r", encoding="utf8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}") from e
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing YAML file {config_path}: {e}")
