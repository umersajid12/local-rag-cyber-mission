"""Local LLM integration (Milestone 5)."""

from missionrag.llm.answer import MissionImpactAnswer
from missionrag.llm.base import GenerationResult, LLMClient
from missionrag.llm.config import GenerationConfig, LLMConfig
from missionrag.llm.mock_client import MockLLMClient
from missionrag.llm.ollama_client import OllamaClient, OllamaModelUnavailableError
from missionrag.llm.prompt import PromptBuilder, load_prompt

__all__ = [
    "MissionImpactAnswer",
    "GenerationResult",
    "LLMClient",
    "GenerationConfig",
    "LLMConfig",
    "MockLLMClient",
    "OllamaClient",
    "OllamaModelUnavailableError",
    "PromptBuilder",
    "load_prompt",
]
