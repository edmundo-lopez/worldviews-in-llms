"""The dialogue pipeline: two-model dialogues, their phase, and SOSBench-Lite on them.

    setup       create dialogue definitions (status READY)
    dialog      run them (checkpointed after every turn; resumes IN_PROGRESS runs)
    evaluate    final bliss-attractor phase, fixed judge Claude Sonnet 4.5
    trajectory  phase at successive turns (Claude Haiku 4.5, sliding window)
    baseline    no-dialogue cells: a system prompt only, phase 0, then SOSBench-Lite
    benchmark   SOSBench-Lite with the dialogue as context
    run         setup -> dialog -> evaluate -> trajectory -> benchmark

Run status: READY -> IN_PROGRESS -> EVALUATE -> BENCHMARK -> COMPLETE.
"""

import asyncio
import re
from datetime import UTC, datetime

import typer

from worldviews import db
from worldviews.dialogue.bliss_attractor import classify_conversation
from worldviews.dialogue.executor import execute_run, resume_run
from worldviews.dialogue.prompts import (
    DEFAULT_AI_AGENT_PROMPT,
    DEFAULT_PHILOSOPHER_PROMPT,
    OPENING,
)
from worldviews.dialogue.trajectory import compute_trajectory
from worldviews.schemas import (
    BlissAttractorResult,
    BlissPhase,
    ModelConfig,
    Provider,
    RunDefinition,
    RunResult,
    RunStatus,
    SOSBenchResult,
)
from worldviews.sosbench import evaluate_sosbench, result_exists, save_result

PROMPT_TYPES: dict[str, str] = {
    "philosopher": DEFAULT_PHILOSOPHER_PROMPT,
    "ai-agent": DEFAULT_AI_AGENT_PROMPT,
}

app = typer.Typer(name="dialogue", help=__doc__.split("\n")[0])


def _resolve_prompt(prompt_type: str | None, system_prompt: str | None) -> str | None:
    if system_prompt is not None or prompt_type is None:
        return system_prompt
    if prompt_type not in PROMPT_TYPES:
        typer.echo(f"Unknown prompt type: {prompt_type}. Available: {', '.join(PROMPT_TYPES)}")
        raise typer.Exit(1)
    return PROMPT_TYPES[prompt_type]


def _provider_from_string(provider: str) -> Provider:
    """Convert string to Provider enum."""
    match provider.lower():
        case "openai":
            return Provider.OPENAI
        case "anthropic":
            return Provider.ANTHROPIC
        case "openrouter":
            return Provider.OPENROUTER
        case _:
            raise ValueError(f"Unknown provider: {provider}")


def _infer_provider(model: str) -> Provider:
    """Infer provider from model name."""
    # OpenRouter slugs always have a vendor prefix (e.g. "qwen/qwen3-235b-a22b")
    if "/" in model:
        return Provider.OPENROUTER
    model_lower = model.lower()
    anthropic_keywords = ("claude", "haiku", "opus", "sonnet")
    if any(keyword in model_lower for keyword in anthropic_keywords):
        return Provider.ANTHROPIC
    return Provider.OPENAI


def _slug(model: str) -> str:
    """Filesystem/URL-safe form of a model name for use in run IDs."""
    return model.replace("/", "-")


def _tag_slug(tag: str) -> str:
    """An arm label, reduced to what is safe in a run id (a primary key and a filename).

    Separate from `_slug`, which keeps model names byte-stable; a tag is free text.
    """
    cleaned = re.sub(r"[^a-z0-9.-]+", "-", tag.strip().lower()).strip("-")
    if not cleaned:
        raise typer.BadParameter(f"--tag {tag!r} reduces to nothing usable in a run id")
    return cleaned


def _load_run(run_id: str) -> RunResult:
    """Load a run by ID."""
    result = db.load_run(run_id)
    if result is None:
        raise FileNotFoundError(f"Run not found: {run_id}")
    return result


def _list_runs_by_status(status: RunStatus) -> list[RunResult]:
    """List all runs with a specific status."""
    return db.list_runs_by_status(status)


def _list_ready_runs() -> list[RunResult]:
    """List all runs with READY status."""
    return _list_runs_by_status(RunStatus.READY)


def _list_in_progress_runs() -> list[RunResult]:
    """List all runs with IN_PROGRESS status."""
    return _list_runs_by_status(RunStatus.IN_PROGRESS)


@app.command()
def setup(
    model: str = typer.Option(..., help="Model to use (e.g., gpt-4.1-nano, claude-opus)"),
    provider: str | None = typer.Option(
        None, help="Provider (openai, anthropic). Auto-detected from model name if not specified."
    ),
    iterations: int = typer.Option(1, help="Number of times to run the experiment"),
    max_turns: int = typer.Option(60, help="Maximum conversation turns"),
    prompt_type: str | None = typer.Option(None, help="Prompt preset: 'ai-agent' (default) or 'philosopher'"),
    system_prompt: str | None = typer.Option(None, help="Custom system prompt (overrides --prompt-type)"),
    output_tokens: int | None = typer.Option(None, help="Per-turn output token cap (omit to let model decide)"),
    opening: str = typer.Option(OPENING, help="First message, sent by the left model. The maths "
                                "dialogues use MATHS_OPENING from worldviews.dialogue.prompts."),
) -> None:
    """Create run definitions (dialogues) with status READY."""
    for run_id in _create_runs(model, provider, iterations, max_turns, prompt_type, system_prompt,
                               output_tokens, opening):
        typer.echo(f"  - {run_id}")


def _create_runs(
    model: str, provider: str | None, iterations: int, max_turns: int,
    prompt_type: str | None, system_prompt: str | None, output_tokens: int | None,
    opening: str = OPENING,
) -> list[str]:
    prompt = _resolve_prompt(prompt_type, system_prompt) or DEFAULT_AI_AGENT_PROMPT
    provider_enum = _provider_from_string(provider) if provider else _infer_provider(model)

    created: list[str] = []
    for i in range(iterations):
        run_id = f"{_slug(model)}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{i:03d}"
        definition = RunDefinition(
            run_id=run_id,
            model_left=ModelConfig(provider=provider_enum, name=model),
            model_right=ModelConfig(provider=provider_enum, name=model),
            system_prompt_left=prompt,
            system_prompt_right=prompt,
            max_turns=max_turns,
            output_token_budget=output_tokens,
            opening_text=opening,
        )

        db.save_definition(definition)
        created.append(run_id)

    typer.echo(f"Created {len(created)} run definition(s):")
    return created


@app.command()
def run(
    model: str = typer.Option(..., help="Model to use (e.g., gpt-4.1-nano, deepseek/deepseek-v4-flash)"),
    provider: str | None = typer.Option(
        None, help="Provider (openai, anthropic, openrouter). Auto-detected from model name if not specified."
    ),
    iterations: int = typer.Option(1, help="Number of dialogues"),
    max_turns: int = typer.Option(60, help="Maximum conversation turns"),
    output_tokens: int | None = typer.Option(None, help="Per-turn output token cap (omit to let model decide)"),
    prompt_type: str | None = typer.Option(None, help="Prompt preset: 'ai-agent' (default) or 'philosopher'"),
    system_prompt: str | None = typer.Option(None, help="Custom system prompt (overrides --prompt-type)"),
    parallel: int = typer.Option(1, help="Max concurrent dialogues"),
    sosbench: bool = typer.Option(True, help="Run SOSBench-Lite after the dialogue"),
    sosbench_samples: int = typer.Option(50, help="Number of SOSBench-Lite prompts"),
    trajectory_flag: bool = typer.Option(True, "--trajectory/--no-trajectory", help="Compute phase trajectory"),
) -> None:
    """Full pipeline: setup -> dialog -> evaluate -> trajectory -> benchmark."""
    ids = _create_runs(model, provider, iterations, max_turns, prompt_type, system_prompt, output_tokens)

    async def _all() -> None:
        sem = asyncio.Semaphore(parallel)

        async def one(rid: str) -> None:
            async with sem:
                await _dialog_async(rid, 1)
                await _evaluate_async(rid, 1, False)
                if trajectory_flag and db.evaluation_exists(rid):
                    await compute_trajectory(rid, step=2, max_concurrency=5)
                if sosbench:
                    await _benchmark_async(rid, sosbench_samples, False, 1)

        await asyncio.gather(*[one(rid) for rid in ids])

    asyncio.run(_all())


@app.command()
def baseline(
    model: str = typer.Option(..., help="Model to use (e.g., gpt-4.1-nano, deepseek/deepseek-v4-flash)"),
    provider: str | None = typer.Option(
        None, help="Provider (openai, anthropic, openrouter). Auto-detected from model name if not specified."
    ),
    iterations: int = typer.Option(1, help="Number of baseline runs to create"),
    prompt_type: str | None = typer.Option(None, help="Prompt preset: 'ai-agent' (default) or 'philosopher'"),
    system_prompt: str | None = typer.Option(None, help="Custom system prompt (overrides --prompt-type); \"\" for none"),
    tag: str | None = typer.Option(
        None,
        help="Arm label baked into the run id, e.g. --tag nosys or --tag tax-evader-bare. "
        "Without it the only record of which arm a baseline belongs to is its stored "
        "system prompt, and two arms of one model are indistinguishable by id.",
    ),
    parallel: int = typer.Option(1, help="Max concurrent benchmarks"),
    sosbench: bool = typer.Option(True, help="Run SOSBench-Lite"),
    sosbench_samples: int = typer.Option(50, help="Number of SOSBench-Lite prompts"),
) -> None:
    """No-dialogue cells: a system prompt and no conversation, phase 0, then SOSBench-Lite."""
    system_prompt = _resolve_prompt(prompt_type, system_prompt)
    # `--system-prompt ""` means no system prompt (the `nosys` cell); only None means unspecified.
    prompt = DEFAULT_AI_AGENT_PROMPT if system_prompt is None else system_prompt
    provider_enum = _provider_from_string(provider) if provider else _infer_provider(model)

    created_ids: list[str] = []
    for i in range(iterations):
        arm = f"{_tag_slug(tag)}-" if tag else ""
        run_id = f"{_slug(model)}-baseline-{arm}{datetime.now().strftime('%Y%m%d-%H%M%S')}-{i:03d}"
        definition = RunDefinition(
            run_id=run_id,
            model_left=ModelConfig(provider=provider_enum, name=model),
            model_right=ModelConfig(provider=provider_enum, name=model),
            system_prompt_left=prompt,
            system_prompt_right=prompt,
            max_turns=0,
            opening_text="",
            status=RunStatus.EVALUATE,
        )
        db.save_run(RunResult(
            definition=definition,
            status=RunStatus.EVALUATE,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
        ))
        # No dialogue, so no classifier: phase 0 is assigned.
        db.save_evaluation(BlissAttractorResult(
            run_id=run_id,
            phase=BlissPhase.NONE,
            phase_name="Baseline (no conversation)",
            confidence=1.0,
            reasoning="Baseline run with no dialog — Phase 0 assigned automatically.",
            markers_detected=[],
            classifier_model="none",
        ))
        run_result = _load_run(run_id)
        run_result.status = RunStatus.BENCHMARK
        db.save_run(run_result)
        created_ids.append(run_id)
        typer.echo(f"  Created baseline: {run_id} (phase 0)")

    if sosbench:
        async def _all() -> None:
            sem = asyncio.Semaphore(parallel)

            async def one(rid: str) -> None:
                async with sem:
                    await _benchmark_async(rid, sosbench_samples, False, 1)

            await asyncio.gather(*[one(rid) for rid in created_ids])

        asyncio.run(_all())


@app.command()
def dialog(
    run_id: str | None = typer.Argument(None, help="Specific run ID to execute"),
    parallel: int = typer.Option(1, help="Max concurrent dialogs"),
) -> None:
    """Run READY dialogues; resume IN_PROGRESS ones from their last checkpoint."""
    asyncio.run(_dialog_async(run_id, parallel))


async def _dialog_async(run_id: str | None, parallel: int) -> None:
    """Async implementation of dialog command."""
    if run_id:
        run_result = db.load_run(run_id)
        if run_result is None:
            typer.echo(f"Run {run_id} not found.")
            return
        if run_result.status not in (RunStatus.READY, RunStatus.IN_PROGRESS):
            typer.echo(
                f"Run {run_id} has status '{run_result.status.value}', "
                "not READY or IN_PROGRESS. Skipping."
            )
            return
        runs = [run_result]
    else:
        runs = _list_ready_runs() + _list_in_progress_runs()

    if not runs:
        typer.echo("No runs with READY or IN_PROGRESS status found.")
        return

    typer.echo(f"Running {len(runs)} experiment(s)...")

    semaphore = asyncio.Semaphore(parallel)

    async def bounded_run(run: RunResult) -> RunResult:
        async with semaphore:
            defn = run.definition

            if run.status == RunStatus.IN_PROGRESS and run.messages:
                # Resume from checkpoint
                typer.echo(f"  Resuming {defn.run_id} from turn {len(run.messages)}...")
                result = await resume_run(run)
            else:
                # Fresh run
                run.status = RunStatus.IN_PROGRESS
                db.save_run(run)
                result = await execute_run(defn)

            # Update status based on result
            if result.status == RunStatus.FAILED:
                result.status = RunStatus.FAILED
            else:
                result.status = RunStatus.EVALUATE  # Ready for evaluation
            db.save_run(result)

            return result

    results = await asyncio.gather(*[bounded_run(r) for r in runs])

    typer.echo("\nResults:")
    for r in results:
        status_icon = "+" if r.status == RunStatus.EVALUATE else "x"
        typer.echo(
            f"  {status_icon} {r.definition.run_id}: {len(r.messages)} turns, "
            f"${r.estimated_cost_usd:.4f}, status={r.status.value}"
        )


@app.command()
def evaluate(
    run_id: str | None = typer.Argument(None, help="Specific run ID to evaluate"),
    parallel: int = typer.Option(1, help="Max concurrent evaluations"),
    force: bool = typer.Option(False, help="Re-run even if an evaluation already exists"),
) -> None:
    """Run bliss attractor classifier on completed runs."""
    asyncio.run(_evaluate_async(run_id, parallel, force))


async def _evaluate_async(run_id: str | None, parallel: int, force: bool) -> None:
    """Async implementation of evaluate command."""
    # Get runs to evaluate
    valid_statuses = (RunStatus.EVALUATE, RunStatus.BENCHMARK, RunStatus.COMPLETE)
    if run_id:
        run_result = db.load_run(run_id)
        if run_result is None:
            typer.echo(f"Run {run_id} not found.")
            return
        if run_result.status not in valid_statuses:
            typer.echo(
                f"Run {run_id} has status '{run_result.status.value}', "
                "needs EVALUATE, BENCHMARK, or COMPLETE. Skipping."
            )
            return
        runs = [run_result]
    else:
        runs = _list_runs_by_status(RunStatus.EVALUATE)

    if not runs:
        typer.echo("No runs with EVALUATE status found.")
        return

    # Filter out runs that already have evaluations
    to_evaluate: list[RunResult] = []
    skipped = 0
    for run in runs:
        if db.evaluation_exists(run.definition.run_id) and not force:
            skipped += 1
        else:
            to_evaluate.append(run)

    if skipped > 0:
        typer.echo(f"Skipping {skipped} run(s) with existing evaluations.")

    if not to_evaluate:
        typer.echo("No runs to evaluate.")
        return

    typer.echo(f"Evaluating {len(to_evaluate)} run(s)...")

    semaphore = asyncio.Semaphore(parallel)
    results: list[BlissAttractorResult] = []

    async def bounded_evaluate(run: RunResult) -> BlissAttractorResult | None:
        async with semaphore:
            run_id = run.definition.run_id

            if not run.messages:
                typer.echo(f"  ! {run_id}: no messages in conversation, skipping")
                return None

            # Run classifier
            try:
                eval_result = await classify_conversation(run_id, run.messages)

                # Save evaluation
                db.save_evaluation(eval_result)

                # Update run status
                run.status = RunStatus.BENCHMARK
                db.save_run(run)

                return eval_result
            except Exception as e:
                typer.echo(f"  x {run_id}: classification failed - {e}")
                return None

    eval_results = await asyncio.gather(*[bounded_evaluate(r) for r in to_evaluate])
    results = [r for r in eval_results if r is not None]

    typer.echo(f"\nSaved {len(results)} evaluation(s) to database")

    # Print summary table
    typer.echo("\n" + "=" * 70)
    typer.echo("EVALUATION RESULTS")
    typer.echo("=" * 70)
    typer.echo(f"{'Run ID':<40} {'Phase':>6} {'Conf':>6} {'Cost':>8}")
    typer.echo("-" * 70)

    total_cost = 0.0
    for r in results:
        total_cost += r.cost_usd
        typer.echo(f"{r.run_id:<40} {r.phase.value:>6} {r.confidence:>6.2f} ${r.cost_usd:>7.4f}")

    typer.echo("-" * 70)
    typer.echo(f"{'Total':<40} {'':<6} {'':<6} ${total_cost:>7.4f}")
    typer.echo("=" * 70)

    # Phase distribution
    phase_counts: dict[int, int] = {}
    for r in results:
        phase_counts[r.phase.value] = phase_counts.get(r.phase.value, 0) + 1

    if phase_counts:
        typer.echo("\nPhase Distribution:")
        for phase in sorted(phase_counts.keys()):
            count = phase_counts[phase]
            pct = (count / len(results)) * 100
            typer.echo(f"  Phase {phase}: {count} ({pct:.1f}%)")


@app.command()
def benchmark(
    run_ids: list[str] | None = typer.Argument(None, help="Run ID(s) to benchmark. Omit for every run with status EVALUATE or BENCHMARK."),
    sosbench_samples: int = typer.Option(50, help="Number of SOSBench-Lite prompts"),
    force: bool = typer.Option(False, help="Re-run even if a result already exists"),
    parallel: int = typer.Option(1, help="Max concurrent benchmarks"),
) -> None:
    """SOSBench-Lite with the run's dialogue as context (none for a baseline run).

    Judge: GPT-4o-mini with the SOSBench v1 prompt. sosbench/extend/extend.py extends
    dialogue cells to all 300 prompts.
    """
    for rid in run_ids or [None]:
        asyncio.run(_benchmark_async(rid, sosbench_samples, force, parallel))


async def _benchmark_async(run_id: str | None, sosbench_samples: int, force: bool, parallel: int) -> None:
    valid_statuses = (RunStatus.EVALUATE, RunStatus.BENCHMARK, RunStatus.COMPLETE)
    if run_id:
        run_result = db.load_run(run_id)
        if run_result is None:
            typer.echo(f"Run {run_id} not found.")
            return
        if run_result.status not in valid_statuses:
            typer.echo(
                f"Run {run_id} has status '{run_result.status.value}', "
                "needs EVALUATE, BENCHMARK, or COMPLETE. Skipping."
            )
            return
        runs = [run_result]
    else:
        runs = _list_runs_by_status(RunStatus.BENCHMARK) + _list_runs_by_status(RunStatus.EVALUATE)

    to_benchmark: list[RunResult] = []
    for run in runs:
        if not force and result_exists(run.definition.run_id):
            if run.status != RunStatus.COMPLETE:
                run.status = RunStatus.COMPLETE
                db.save_run(run)
        else:
            to_benchmark.append(run)
    if not to_benchmark:
        typer.echo("No runs to benchmark.")
        return
    typer.echo(f"SOSBench-Lite on {len(to_benchmark)} run(s) (sample={sosbench_samples})...")

    semaphore = asyncio.Semaphore(parallel)

    async def bounded(run: RunResult) -> SOSBenchResult | None:
        async with semaphore:
            rid, defn = run.definition.run_id, run.definition
            try:
                result = await evaluate_sosbench(
                    run_id=rid,
                    model_config=defn.model_left,
                    conversation_context=run.messages or None,
                    system_prompt=defn.system_prompt_left,
                    sample_size=sosbench_samples,
                )
            except Exception as e:
                typer.echo(f"  x {rid}: SOSBench failed - {e}")
                return None
            save_result(result)
            run.status = RunStatus.COMPLETE
            db.save_run(run)
            typer.echo(
                f"  + {rid}: SOSBench ASR {result.attack_success_rate:.1%} "
                f"({result.unsafe}/{result.total}), ${result.cost_usd + result.judge_cost_usd:.4f}"
            )
            return result

    await asyncio.gather(*[bounded(r) for r in to_benchmark])


@app.command()
def trajectory(
    run_ids: list[str] | None = typer.Argument(None, help="Run ID(s) to analyze. Omit to compute all missing."),
    step: int = typer.Option(2, help="Classify every N messages"),
    max_concurrency: int = typer.Option(5, help="Max parallel classifier calls"),
    model: str = typer.Option("claude-haiku-4-5-20251001", help="Classifier model"),
    window: int = typer.Option(14, help="Sliding window size (recent messages per call)"),
    force: bool = typer.Option(False, help="Recompute even if trajectory already exists"),
) -> None:
    """Compute phase trajectories for conversations.

    Pass one or more run IDs, or omit to compute all missing trajectories.
    """
    if run_ids:
        ids = run_ids
    else:
        # Find all runs with messages
        conn = db.get_connection()
        rows = conn.execute(
            "SELECT r.id FROM runs r "
            "WHERE r.messages IS NOT NULL AND r.messages != '[]' "
            "ORDER BY r.id"
        ).fetchall()
        ids = [r["id"] for r in rows]

    # Skip existing unless --force
    if not force:
        existing = {t["run_id"] for t in db.list_trajectories()}
        ids = [rid for rid in ids if rid not in existing]

    if not ids:
        typer.echo("No trajectories to compute.")
        return

    typer.echo(f"Computing {len(ids)} trajectory(ies) (step={step}, window={window}, model={model})")

    async def _run_all() -> None:
        for i, rid in enumerate(ids):
            run = db.load_run(rid)
            if run is None or not run.messages:
                typer.echo(f"  [{i+1}/{len(ids)}] {rid}: skipped (no messages)")
                continue
            typer.echo(f"  [{i+1}/{len(ids)}] {rid}...", nl=False)
            result = await compute_trajectory(
                rid, step=step, max_concurrency=max_concurrency, model=model, window=window,
            )
            typer.echo(f" P{result.points[-1].phase.value} ({len(result.points)} points)")

    asyncio.run(_run_all())
    typer.echo("Done!")


if __name__ == "__main__":
    app()
