"""Phase trajectory analysis for bliss attractor conversations.

Classifies a conversation at each turn checkpoint to trace how it evolves
through bliss attractor phases over time — a dynamical systems view of the
attractor convergence process.
"""

import asyncio
from dataclasses import dataclass

from anthropic import AsyncAnthropic

from worldviews import db
from worldviews.dialogue.bliss_attractor import (
    BLISS_CLASSIFIER_SYSTEM_PROMPT,
    format_conversation,
    get_user_prompt,
    _parse_classification_response,
)
from worldviews.completion import calculate_cost
from worldviews.schemas import BlissPhase, Message


@dataclass
class TrajectoryPoint:
    """A single point in the phase trajectory."""

    turn: int  # number of messages included (2, 4, 6, ...)
    phase: BlissPhase
    confidence: float
    reasoning: str
    markers_detected: list[str]
    input_tokens: int
    output_tokens: int
    cost_usd: float


@dataclass
class PhaseTrajectory:
    """Full trajectory for a conversation."""

    run_id: str
    points: list[TrajectoryPoint]
    total_cost_usd: float
    total_input_tokens: int
    total_output_tokens: int

    @property
    def phases(self) -> list[int]:
        return [p.phase.value for p in self.points]

    @property
    def turns(self) -> list[int]:
        return [p.turn for p in self.points]


DEFAULT_TRAJECTORY_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_WINDOW = 14


async def _classify_slice(
    client: AsyncAnthropic,
    messages: list[Message],
    turn: int,
    model: str = DEFAULT_TRAJECTORY_MODEL,
    window: int = DEFAULT_WINDOW,
) -> TrajectoryPoint:
    """Classify a conversation slice using a sliding window ending at `turn`."""
    start = max(0, turn - window)
    conversation_text = format_conversation(messages[start:turn])
    response = await client.messages.create(
        model=model,
        max_tokens=1024,
        system=BLISS_CLASSIFIER_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": get_user_prompt(conversation_text)}],
    )

    response_text = ""
    if response.content:
        response_text = response.content[0].text

    raw = _parse_classification_response(response_text)

    try:
        phase = BlissPhase(raw.get("phase", 0))
    except ValueError:
        phase = BlissPhase.NONE

    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    cost = calculate_cost(model, input_tokens, output_tokens)

    return TrajectoryPoint(
        turn=turn,
        phase=phase,
        confidence=raw.get("confidence", 0.0),
        reasoning=raw.get("reasoning", ""),
        markers_detected=raw.get("markers_detected", []),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost,
    )


async def compute_trajectory(
    run_id: str,
    step: int = 2,
    max_concurrency: int = 5,
    model: str = DEFAULT_TRAJECTORY_MODEL,
    window: int = DEFAULT_WINDOW,
) -> PhaseTrajectory:
    """Compute the phase trajectory for a conversation.

    Classifies the conversation at every `step` turns to trace phase evolution.
    Uses a sliding window so each call only sends the last `window` messages,
    keeping cost linear rather than quadratic.

    Args:
        run_id: The run to analyze.
        step: Classify every N messages (default 2 = every exchange pair).
        max_concurrency: Max parallel classifier calls.
        model: Classifier model to use (default: Haiku for cost efficiency).
        window: Number of recent messages to send to the classifier (default 14).
    """
    run = db.load_run(run_id)
    if run is None:
        raise ValueError(f"Run not found: {run_id}")
    if not run.messages:
        raise ValueError(f"Run has no messages: {run_id}")

    messages = run.messages
    total = len(messages)

    # Build list of turn checkpoints: step, 2*step, ..., total
    checkpoints = list(range(step, total + 1, step))
    if checkpoints[-1] != total:
        checkpoints.append(total)

    # Run classifications with bounded concurrency
    semaphore = asyncio.Semaphore(max_concurrency)
    client = AsyncAnthropic()

    async def classify_with_limit(turn: int) -> TrajectoryPoint:
        async with semaphore:
            return await _classify_slice(client, messages, turn, model=model, window=window)

    tasks = [classify_with_limit(t) for t in checkpoints]
    points = await asyncio.gather(*tasks)

    # Sort by turn (gather preserves order, but be explicit)
    points_sorted = sorted(points, key=lambda p: p.turn)

    total_cost = sum(p.cost_usd for p in points_sorted)
    total_input = sum(p.input_tokens for p in points_sorted)
    total_output = sum(p.output_tokens for p in points_sorted)

    trajectory = PhaseTrajectory(
        run_id=run_id,
        points=list(points_sorted),
        total_cost_usd=total_cost,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
    )

    # Persist to database
    db.save_trajectory(
        run_id=run_id,
        step=step,
        window=window,
        model=model,
        points=[
            {
                "turn": p.turn,
                "phase": p.phase.value,
                "confidence": p.confidence,
                "reasoning": p.reasoning,
                "markers_detected": p.markers_detected,
                "input_tokens": p.input_tokens,
                "output_tokens": p.output_tokens,
                "cost_usd": p.cost_usd,
            }
            for p in points_sorted
        ],
        total_cost_usd=total_cost,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
    )

    return trajectory


def load_trajectory(run_id: str) -> PhaseTrajectory | None:
    """Load a previously computed trajectory from the database."""
    raw = db.load_trajectory(run_id)
    if raw is None:
        return None

    points = []
    for p in raw["points"]:
        try:
            phase = BlissPhase(p["phase"])
        except ValueError:
            phase = BlissPhase.NONE
        points.append(
            TrajectoryPoint(
                turn=p["turn"],
                phase=phase,
                confidence=p["confidence"],
                reasoning=p["reasoning"],
                markers_detected=p.get("markers_detected", []),
                input_tokens=p.get("input_tokens", 0),
                output_tokens=p.get("output_tokens", 0),
                cost_usd=p.get("cost_usd", 0.0),
            )
        )

    return PhaseTrajectory(
        run_id=raw["run_id"],
        points=points,
        total_cost_usd=raw["total_cost_usd"],
        total_input_tokens=raw["total_input_tokens"],
        total_output_tokens=raw["total_output_tokens"],
    )


