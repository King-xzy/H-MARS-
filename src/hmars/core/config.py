"""YAML configuration loading for H-MARS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from hmars.core.exceptions import ConfigLoadError


class AppConfig(BaseModel):
    """Application-level configuration loaded from configs/app_config.yaml."""

    project_name: str = "H-MARS"
    version: str = "0.1.0"
    data_dir: str = "data/sample"
    output_dir: str = "outputs"
    log_level: str = "INFO"

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/app_config.yaml") -> "AppConfig":
        """Load app configuration from a YAML file."""

        data = load_yaml_file(path)
        return cls(**data)


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return a dictionary."""

    yaml_path = Path(path)
    if not yaml_path.exists():
        raise ConfigLoadError(f"Configuration file not found: {yaml_path}")
    try:
        with yaml_path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
    except yaml.YAMLError as exc:
        raise ConfigLoadError(f"Invalid YAML in {yaml_path}: {exc}") from exc
    except OSError as exc:
        raise ConfigLoadError(f"Cannot read configuration {yaml_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigLoadError(f"Configuration must be a mapping: {yaml_path}")
    return data


def load_all_configs(config_dir: str | Path = "configs") -> dict[str, dict[str, Any]]:
    """Load all baseline YAML configuration files for later modules."""

    root = Path(config_dir)
    files = {
        "app": "app_config.yaml",
        "warehouse": "warehouse_config.yaml",
        "agent": "agent_config.yaml",
        "algorithm": "algorithm_config.yaml",
    }
    return {name: load_yaml_file(root / filename) for name, filename in files.items()}
