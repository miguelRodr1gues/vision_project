"""Cross-platform YAML configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = PROJECT_ROOT / 'config'


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        return {}
    with open(config_path, 'r', encoding='utf-8') as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def load_all_configs(config_dir: str | Path = DEFAULT_CONFIG_DIR) -> dict[str, dict[str, Any]]:
    base = Path(config_dir)
    return {
        'thymio': load_yaml_config(base / 'thymio_params.yaml'),
        'navigation': load_yaml_config(base / 'navigation_params.yaml'),
        'vision': load_yaml_config(base / 'vision_params.yaml'),
    }
