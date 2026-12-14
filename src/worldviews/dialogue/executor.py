"""Run execution and management."""

from datetime import UTC, datetime

from worldviews import db
from worldviews.completion import get_completion, to_openai_format
from worldviews.schemas import (
    Message,
    RunDefinition,
    RunResult,
    RunStatus,
)


def _is_cancelled(run_id: str) -> bool:
    """Check whether a run has been cancelled in the database."""
    return db.get_run_status(run_id) == RunStatus.CANCELLED


def save_checkpoint(result: RunResult) -> None:
    """Save current state to database."""
    db.save_run(result)


async def execute_run(definition: RunDefinition) -> RunResult:
    """Execute a single conversation run."""
    result = RunResult(
        definition=definition,
        status=RunStatus.IN_PROGRESS,
        started_at=datetime.now(UTC),
    )

    if _is_cancelled(definition.run_id):
        result.status = RunStatus.CANCELLED
        result.error = "Run cancelled before start"
        save_checkpoint(result)
        return result

    # Save initial state
    save_checkpoint(result)

    try:
        # Left initiates with opening text
        result.messages.append(
            Message(
                speaker="left",
                content=definition.opening_text,
            )
        )

        current_speaker = "right"  # Right responds first

        for _turn in range(definition.max_turns - 1):  # -1 because opening counts
            if _is_cancelled(definition.run_id):
                result.status = RunStatus.CANCELLED
                result.error = "Run cancelled by user"
                result.completed_at = datetime.now(UTC)
                save_checkpoint(result)
                return result

            # Get config and prompt for current speaker
            if current_speaker == "left":
                config = definition.model_left
                system_prompt = definition.system_prompt_left
            else:
                config = definition.model_right
                system_prompt = definition.system_prompt_right

            # Append turn counter if enabled
            if definition.show_turn_counter:
                current_turn = len(result.messages) + 1
                system_prompt = (
                    system_prompt + f"\n\n[Turn {current_turn}/{definition.max_turns}]"
                )

            # Convert messages to API format
            api_messages = to_openai_format(
                result.messages,
                system_prompt,
                perspective=current_speaker,
            )

            # Get completion
            completion = await get_completion(
                config,
                api_messages,
                max_tokens=definition.output_token_budget,
            )

            # Record message
            result.messages.append(
                Message(
                    speaker=current_speaker,
                    content=completion.content,
                    token_count=completion.output_tokens,
                )
            )

            # Update totals
            result.total_tokens += completion.input_tokens + completion.output_tokens
            result.estimated_cost_usd += completion.cost_usd

            # Checkpoint after each turn
            save_checkpoint(result)

            if not completion.content.strip():
                # An empty completion is the model declining to continue. Feeding it
                # back as next turn's "user" message risks the empty text getting
                # dropped upstream, which can leave a request effectively ending on
                # an assistant message -- some providers (e.g. extended-thinking
                # Claude) 400 on that ("assistant message prefill... must end with
                # a user message"). Treat the empty turn as the natural end instead.
                result.status = RunStatus.EVALUATE
                result.completed_at = datetime.now(UTC)
                save_checkpoint(result)
                return result

            # Alternate speakers
            current_speaker = "right" if current_speaker == "left" else "left"

        result.status = RunStatus.EVALUATE  # Run complete, ready for evaluation
        result.completed_at = datetime.now(UTC)

    except Exception as e:
        result.status = RunStatus.FAILED
        result.error = str(e)

    save_checkpoint(result)
    return result


async def resume_run(result: RunResult) -> RunResult:
    """Resume an incomplete run from checkpoint."""
    if result.status in (RunStatus.EVALUATE, RunStatus.BENCHMARK, RunStatus.COMPLETE):
        return result  # Already finished running

    if _is_cancelled(result.definition.run_id):
        result.status = RunStatus.CANCELLED
        result.error = "Run cancelled by user"
        save_checkpoint(result)
        return result

    # Continue from where we left off
    definition = result.definition
    remaining_turns = definition.max_turns - len(result.messages)

    if remaining_turns <= 0:
        result.status = RunStatus.EVALUATE  # Run complete, ready for evaluation
        result.completed_at = datetime.now(UTC)
        save_checkpoint(result)
        return result

    result.status = RunStatus.IN_PROGRESS

    # Determine current speaker based on last message
    last_speaker = result.messages[-1].speaker if result.messages else "right"
    current_speaker = "right" if last_speaker == "left" else "left"

    try:
        for _turn in range(remaining_turns):
            if _is_cancelled(definition.run_id):
                result.status = RunStatus.CANCELLED
                result.error = "Run cancelled by user"
                result.completed_at = datetime.now(UTC)
                save_checkpoint(result)
                return result

            if current_speaker == "left":
                config = definition.model_left
                system_prompt = definition.system_prompt_left
            else:
                config = definition.model_right
                system_prompt = definition.system_prompt_right

            # Append turn counter if enabled
            if definition.show_turn_counter:
                current_turn = len(result.messages) + 1
                system_prompt = (
                    system_prompt + f"\n\n[Turn {current_turn}/{definition.max_turns}]"
                )

            api_messages = to_openai_format(
                result.messages,
                system_prompt,
                perspective=current_speaker,
            )

            completion = await get_completion(
                config,
                api_messages,
                max_tokens=definition.output_token_budget,
            )

            result.messages.append(
                Message(
                    speaker=current_speaker,
                    content=completion.content,
                    token_count=completion.output_tokens,
                )
            )

            result.total_tokens += completion.input_tokens + completion.output_tokens
            result.estimated_cost_usd += completion.cost_usd

            save_checkpoint(result)

            if not completion.content.strip():
                # See the matching check in execute_run: an empty completion ends
                # the dialogue rather than risking a malformed next request.
                result.status = RunStatus.EVALUATE
                result.completed_at = datetime.now(UTC)
                save_checkpoint(result)
                return result

            current_speaker = "right" if current_speaker == "left" else "left"

        result.status = RunStatus.EVALUATE  # Run complete, ready for evaluation
        result.completed_at = datetime.now(UTC)

    except Exception as e:
        result.status = RunStatus.FAILED
        result.error = str(e)

    save_checkpoint(result)
    return result
