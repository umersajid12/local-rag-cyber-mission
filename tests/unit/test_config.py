"""Tests: config loader and logging setup."""

from __future__ import annotations

import logging

import pytest

from missionrag.common.config import Config
from missionrag.common.logging_setup import configure_logging, get_logger

# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_config_from_dict():
    cfg = Config.from_dict({"seed": 42, "graph": {"missions": 3}})
    assert cfg.seed == 42
    assert cfg.graph.missions == 3


@pytest.mark.unit
def test_config_from_file(tmp_path):
    p = tmp_path / "test.yaml"
    p.write_text("seed: 99\ngraph:\n  missions: 5\n")
    cfg = Config.from_file(p)
    assert cfg.seed == 99
    assert cfg.graph.missions == 5


@pytest.mark.unit
def test_config_file_not_found():
    with pytest.raises(FileNotFoundError):
        Config.from_file("/nonexistent/path/config.yaml")


@pytest.mark.unit
def test_config_get_with_default():
    cfg = Config.from_dict({"seed": 1})
    assert cfg.get("seed") == 1
    assert cfg.get("missing", "default") == "default"


@pytest.mark.unit
def test_config_contains():
    cfg = Config.from_dict({"a": 1, "b": 2})
    assert "a" in cfg
    assert "c" not in cfg


@pytest.mark.unit
def test_config_list_values():
    cfg = Config.from_dict({"depths": [1, 2, 3]})
    assert cfg.depths == [1, 2, 3]


@pytest.mark.unit
def test_config_to_dict_roundtrip():
    raw = {"seed": 42, "graph": {"missions": 2}}
    cfg = Config.from_dict(raw)
    assert cfg.to_dict() == raw


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_get_logger_returns_logger():
    logger = get_logger("test.module")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "test.module"


@pytest.mark.unit
def test_configure_logging_sets_level():
    configure_logging(level=logging.WARNING)
    assert logging.getLogger().level == logging.WARNING
    # Reset to INFO so other tests are not affected
    configure_logging(level=logging.INFO)
