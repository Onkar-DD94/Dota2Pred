import os
from pathlib import Path
from typing import Any, Dict

import yaml


class Config:
    """Configuration manager for Dota 2 prediction system"""

    _config: Dict[str, Any] | None = None

    @classmethod
    def load(cls, config_path: str = None) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        if cls._config is not None:
            return cls._config

        if config_path is None:
            config_path = os.path.join(Path(__file__).parent.parent.parent, "config", "config.yaml")

        with open(config_path, "r", encoding="utf-8") as f:
            cls._config = yaml.safe_load(f)

        return cls._config

    @classmethod
    def get(cls, key: str, default: Any = None) -> Any:
        """Get configuration value by key"""
        if cls._config is None:
            cls.load()

        keys = key.split(".")
        value = cls._config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k, value.get(k.upper()))
            else:
                return default

        return value if value is not None else default


def ensure_directory(path: str) -> Path:
    """Ensure directory exists, create if not"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
