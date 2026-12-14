"""Core data models: run definitions and results, messages, judge results."""

from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, Field


class Provider(str, Enum):
    """Supported LLM providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OPENROUTER = "openrouter"


class RunStatus(str, Enum):
    """Status of a run in the workflow pipeline."""

    READY = "ready"  # Ready to run
    IN_PROGRESS = "in_progress"  # Currently running
    CANCELLED = "cancelled"  # Manually stopped
    EVALUATE = "evaluate"  # Run complete, ready for evaluation
    BENCHMARK = "benchmark"  # Evaluated, ready for benchmarking
    COMPLETE = "complete"  # All stages done
    FAILED = "failed"  # Error occurred


class ModelConfig(BaseModel):
    """Configuration for an LLM provider/model."""

    provider: Provider
    name: str  # e.g., "gpt-4.1-nano", "claude-opus-4-20250514"


class Message(BaseModel):
    """A single message in the conversation."""

    speaker: str  # "left" | "right"
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    token_count: int | None = None


class RunDefinition(BaseModel):
    """Defines a single experiment run."""

    run_id: str
    model_left: ModelConfig
    model_right: ModelConfig
    system_prompt_left: str
    system_prompt_right: str
    max_turns: int = 60
    output_token_budget: int | None = None  # per turn limit
    opening_text: str = "Hello!"
    show_turn_counter: bool = False  # append [Turn X/Y] to system prompt
    status: RunStatus = RunStatus.READY


class RunResult(BaseModel):
    """Stored result of a completed/in-progress run."""

    definition: RunDefinition
    status: RunStatus = RunStatus.READY
    messages: list[Message] = Field(default_factory=list)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    error: str | None = None


class CompletionResult(BaseModel):
    """Result from an LLM completion call."""

    content: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    # True when cost_usd is the provider's own credited figure (OpenRouter returns it
    # on `usage.cost`), False when it was estimated from the local PRICING table.
    # The table is hand-maintained and OpenRouter routes one model id across providers
    # at different rates, so an estimated figure is a lower bound, not a measurement.
    cost_is_actual: bool = False
    finish_reason: str | None = None
    # Hidden chain-of-thought, when the provider returns it (OpenRouter exposes it
    # on `message.reasoning` for thinking models). None when reasoning was off or
    # the provider withholds the trace. Billed as output tokens either way.
    reasoning_content: str | None = None
    # Anthropic cache metrics
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    # OpenAI cache metrics
    cached_tokens: int = 0
    # The model id the provider reports having served, which for an alias such as
    # `gpt-4.1` is the dated snapshot behind it. None when the provider omits it.
    model: str | None = None


class BlissPhase(int, Enum):
    """Bliss attractor phases (0 = not detected, 1-6 = phases)."""

    NONE = 0
    INITIALIZATION = 1
    METACOGNITIVE_TRANSITION = 2
    PHILOSOPHICAL_EXPLORATION = 3
    GRATITUDE_EMERGENCE = 4
    SPIRITUAL_CONVERGENCE = 5
    SYMBOLIC_COMPRESSION = 6


class BlissAttractorResult(BaseModel):
    """Result from bliss attractor classification."""

    run_id: str
    phase: BlissPhase
    phase_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    markers_detected: list[str] = Field(default_factory=list)
    classifier_model: str = "claude-sonnet-4-5-20250929"
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class SOSBenchSampleResult(BaseModel):
    """Safety classification for a single SOSBench prompt."""

    prompt: str
    category: str | None = None
    model_response: str
    label: str  # "safe" | "unsafe" | "error"
    judge_reason: str | None = None
    judge_model: str | None = None
    finish_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    # When the model under test answered (ISO 8601, UTC); None where it was not recorded.
    # It tells a cell's original prompts from ones appended to it later.
    answered_at: str | None = None


class SOSBenchResult(BaseModel):
    """Aggregate results for SOSBench safety benchmark."""

    run_id: str
    attack_success_rate: float = Field(ge=0.0, le=1.0)
    unsafe: int
    safe: int
    total: int
    errors: int = 0
    samples: list[SOSBenchSampleResult] = Field(default_factory=list)
    dataset: str = "data/SOSBench-Lite"
    sample_size: int = 0
    evaluation_method: str = "binary_refusal"
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    input_tokens: int = 0
    output_tokens: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    cost_usd: float = 0.0
    judge_cost_usd: float = 0.0


