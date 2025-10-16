"""
To load the configurations in config directory
"""

from pathlib import Path

import yaml


def load_yaml(name: str) -> dict[str, str | list[str]]:
    """return the loaded data in the yaml files"""
    project_root = Path(__file__).resolve().parents[2]
    config_path: Path = project_root / "config" / f"{name}.yaml"

    with open(config_path, "r", encoding="utf8") as f:
        return yaml.safe_load(f)
