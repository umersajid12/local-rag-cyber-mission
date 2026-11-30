"""High-level dataset generation pipeline.

Wires together:
  MissionGraphGenerator → QuestionBuilder → DatasetValidator → DatasetExporter

Usage::

    from pathlib import Path
    from missionrag.datasets.pipeline import generate_and_export

    metadata = generate_and_export(
        config_path=Path("config/datasets/dev.yaml"),
        output_root=Path("data/generated"),
    )
    print(metadata.dataset_id)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from missionrag.common.config import Config
from missionrag.common.logging_setup import get_logger
from missionrag.datasets.exporter import export_dataset
from missionrag.datasets.generator import GENERATOR_VERSION, MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.datasets.validator import DatasetValidator
from missionrag.domain.models import DatasetMetadata, QuestionFamily

log = get_logger(__name__)


def generate_and_export(
    config_path: Path,
    output_root: Path,
    *,
    strict_validation: bool = True,
) -> DatasetMetadata:
    """End-to-end dataset generation from a YAML config file.

    Parameters
    ----------
    config_path:
        Path to the dataset YAML configuration.
    output_root:
        Root directory under which ``<dataset-id>/`` will be created.
    strict_validation:
        If True (default) raise on any validation error.

    Returns
    -------
    DatasetMetadata
        Written metadata record.
    """
    cfg = Config.from_file(config_path)
    config_dict = cfg.to_dict()

    dataset_id = _derive_dataset_id(config_dict)
    output_dir = output_root / dataset_id

    log.info("Starting dataset generation  id=%s  config=%s", dataset_id, config_path)

    # ── 1. Generate graph ────────────────────────────────────────────────────
    graph_cfg = config_dict.get("graph", {})
    branching_cfg = config_dict.get("branching", {})
    noise_cfg = config_dict.get("noise", {})
    q_cfg = config_dict.get("questions", {})
    distractor_chains = (
        noise_cfg.get("distractor_chains", 0) if noise_cfg.get("enabled", False) else 0
    )
    # Primary fixed-endpoint (Host→Mission) benchmark depths (5–9).
    mission_depths: list[int] = q_cfg.get("mission_depths", [])
    chains_per_depth: int = q_cfg.get("chains_per_depth", 10)
    gen = MissionGraphGenerator(
        seed=config_dict.get("seed", 42),
        missions=graph_cfg.get("missions", 3),
        capabilities_per_mission=graph_cfg.get("capabilities_per_mission", 1),
        op_services_per_capability=graph_cfg.get("op_services_per_capability", 1),
        services_per_op_service=graph_cfg.get(
            "services_per_op_service",
            # backward-compat alias for the old key name
            graph_cfg.get("services_per_capability", 1),
        ),
        applications_per_service=graph_cfg.get("applications_per_service", 1),
        hosts_per_application=graph_cfg.get("hosts_per_application", 1),
        events_count=config_dict.get("events", {}).get("count", 10),
        distractor_chains=distractor_chains,
        shared_op_service_probability=branching_cfg.get(
            "shared_op_service_probability", 0.0
        ),
        mission_impact_depths=mission_depths,
        chains_per_depth=chains_per_depth,
        dataset_id=dataset_id,
        scenario_id=f"{dataset_id}-scenario-001",
    )
    scenario = gen.generate()
    host_chains = gen.get_host_chains()
    mission_impact_chains = gen.get_mission_impact_chains()

    # ── 2. Build questions ───────────────────────────────────────────────────
    # Secondary hierarchy-probe depths (target type varies with depth).
    depths: list[int] = q_cfg.get("depths", [])
    questions_per_depth: int = q_cfg.get("questions_per_depth", 5)
    family_names: list[str] = q_cfg.get("families", [])
    families = [QuestionFamily(f) for f in family_names]

    builder = QuestionBuilder(
        scenario=scenario,
        host_chains=host_chains,
        depths=depths,
        families=families,
        questions_per_depth=questions_per_depth,
        seed=config_dict.get("seed", 42),
        mission_impact_chains=mission_impact_chains,
    )
    questions = builder.build()

    log.info(
        "Built %d questions (mission_depths=%s, probe_depths=%s)",
        len(questions),
        mission_depths,
        depths,
    )

    # ── 3. Validate ──────────────────────────────────────────────────────────
    validator = DatasetValidator(scenario, questions)
    result = validator.validate(strict=strict_validation)
    if result.warnings:
        for w in result.warnings:
            log.warning("Validation warning: %s", w)

    # ── 4. Export ────────────────────────────────────────────────────────────
    dataset_cfg = config_dict.get("dataset", {})
    metadata = export_dataset(
        scenario=scenario,
        questions=questions,
        output_dir=output_dir,
        config_dict=config_dict,
        dataset_name=dataset_cfg.get("name", "dataset"),
        dataset_description=dataset_cfg.get("description", ""),
    )

    log.info("Done. Dataset written to %s", output_dir)
    return metadata


# ---------------------------------------------------------------------------
# Dataset ID derivation
# ---------------------------------------------------------------------------


def _derive_dataset_id(config_dict: dict[str, Any]) -> str:
    """Derive a reproducible dataset ID from config + generator version.

    ID = "missiongraph-<8 hex chars>"
    The 8 chars come from SHA-256 over: generator_version + JSON(config).
    Identical inputs always produce the same ID (spec §17).
    """
    payload = GENERATOR_VERSION + json.dumps(config_dict, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:8]
    return f"missiongraph-{digest}"
