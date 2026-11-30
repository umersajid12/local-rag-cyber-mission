"""YAML configuration loader with dot-notation access."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config:
    """Thin wrapper around a nested dict that supports attribute access.

    Example::

        cfg = Config.from_file("config/datasets/dev.yaml")
        print(cfg.seed)
        print(cfg.graph.missions)
    """

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            elif isinstance(value, list):
                setattr(self, key, _wrap_list(value))
            else:
                setattr(self, key, value)

    # ------------------------------------------------------------------ #
    # Construction                                                         #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_file(cls, path: str | Path) -> Config:
        """Load a YAML file and return a Config instance."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return cls(data)

    # ------------------------------------------------------------------ #
    # Access                                                               #
    # ------------------------------------------------------------------ #

    def get(self, key: str, default: Any = None) -> Any:
        """Safe get with default."""
        return self._data.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        """Return the raw underlying dict."""
        return self._data

    def __repr__(self) -> str:
        return f"Config({self._data!r})"

    def __contains__(self, key: str) -> bool:
        return key in self._data


def _wrap_list(items: list[Any]) -> list[Any]:
    return [Config(i) if isinstance(i, dict) else i for i in items]
