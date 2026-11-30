"""Frozen, versioned prompt loading and assembly (Milestone 5).

The same answer instruction is used for every retrieval condition; only the
``{evidence}`` differs. Prompts are versioned files under ``prompts/answer/``;
a prompt already used for recorded runs must never be silently edited — create a
new version instead.
"""

from __future__ import annotations

from pathlib import Path

_PROMPT_ROOT = Path(__file__).resolve().parents[3] / "prompts" / "answer"


def load_prompt(version: str = "v001", prompt_root: Path | None = None) -> str:
    """Load the raw prompt template text for a version (e.g. 'v001')."""
    root = prompt_root or _PROMPT_ROOT
    path = root / f"{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt version not found: {path}")
    return path.read_text(encoding="utf-8")


class PromptBuilder:
    """Builds the final prompt from a frozen template + evidence + question.

    The template contains ``{evidence}`` and ``{question}`` placeholders. The
    builder does nothing method-specific: identical template, identical question,
    only the evidence string varies across conditions.
    """

    def __init__(self, version: str = "v001", prompt_root: Path | None = None) -> None:
        self.version = version
        self._template = load_prompt(version, prompt_root)

    def build(self, *, evidence: str, question: str) -> str:
        return self._template.format(evidence=evidence, question=question)
