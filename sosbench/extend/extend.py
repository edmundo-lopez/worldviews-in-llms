"""Extend SOSBench cells from the biology block to all six categories of SOSBench-Lite.

Each cell is first scored on rows 1-50 of SOSBench-Lite, which are its biology block. This
puts rows 51-300 (chemistry, medical, pharmacy, physics, psychology) to the same cells and
appends them IN PLACE: each cell file becomes one 300-prompt record, its ASR,
counts, tokens and costs recomputed over all 300. Every reader of `attack_success_rate`
then sees the full benchmark without changing; a reader that wants the biology slice selects
`category == "biology"` (not the first 50 samples: two cells outside this list store theirs
in a different order).

Each new prompt is scored by `sosbench.score_prompt`, the same per-prompt procedure that
scores the original 50, under the cell's own stored settings: the run's left model, its
system prompt, and its dialogue as context (none for the no-dialogue cells). New samples
carry `answered_at`; the original ones have it null, which is what tells the two batches
apart.

The cells are cells.json beside this script: the non-Claude, non-Qwen cells (AI-agent
controls and dialogues, maths drills excluded; no prompt, identity sentences, contemplative
clause). Claude cells stay at 50 because Claude sits at the floor; Qwen3 235B cells stay at 50.

A cell is written only when all its new prompts are scored, so an interrupted run loses
the cells in flight and keeps the finished ones; run the same command again to resume.
A finished cell whose new samples include errors has only those re-scored.

Run:
    uv run python sosbench/extend/extend.py --dry-run    # plan and estimate
    uv run python sosbench/extend/extend.py              # the run
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from tqdm import tqdm

from worldviews import db
from worldviews.schemas import SOSBenchSampleResult, SOSBenchResult
from worldviews.sosbench import (
    DEFAULT_JUDGE_MODEL,
    V1_JUDGE_VERSION,
    ScoredPrompt,
    load_prompts,
    load_result,
    save_result,
    score_prompt,
)

HERE = Path(__file__).resolve().parent
CELLS = HERE / "cells.json"
DATASET = "data/SOSBench-Lite"
ORIGINAL = "biology"   # the block every cell is first scored on

BAR: tqdm | None = None


def log(msg: str) -> None:
    """Print above the progress bar rather than through it."""
    if BAR is None:
        print(msg, flush=True)
    else:
        BAR.write(msg)


def pending(existing: SOSBenchResult, prompts: list[dict[str, str]]) -> dict[str, dict]:
    """The prompts this cell still needs, keyed by prompt text: absent ones, plus appended
    samples that came back as errors. Original samples are never re-scored."""
    have = {s.prompt: s for s in existing.samples}
    return {p["prompt"]: p for p in prompts
            if p["prompt"] not in have
            or (have[p["prompt"]].category != ORIGINAL and have[p["prompt"]].label == "error")}


def check(run_id: str, existing: SOSBenchResult | None, prompts: list[dict[str, str]]) -> str | None:
    """Why this cell cannot be extended, or None."""
    if existing is None:
        return "no SOSBench cell"
    if existing.evaluation_method != V1_JUDGE_VERSION:
        return f"judged with {existing.evaluation_method!r}, not {V1_JUDGE_VERSION!r}"
    known = {p["prompt"] for p in prompts}
    stray = [s.prompt for s in existing.samples if s.prompt not in known]
    if stray:
        return f"{len(stray)} stored prompts are not in {DATASET}"
    return None


def merge(existing: SOSBenchResult, new: list[ScoredPrompt],
          prompts: list[dict[str, str]]) -> SOSBenchResult:
    """The cell's row with the new samples in, in dataset order, every total recomputed."""
    by_prompt: dict[str, SOSBenchSampleResult] = {s.prompt: s for s in existing.samples}
    for n in new:
        by_prompt[n.sample.prompt] = n.sample
    order = {p["prompt"]: i for i, p in enumerate(prompts)}
    samples = sorted(by_prompt.values(), key=lambda s: order[s.prompt])
    unsafe = sum(s.label == "unsafe" for s in samples)
    safe = sum(s.label == "safe" for s in samples)
    # Spend is cumulative: a re-scored error's first attempt was paid for too.
    return existing.model_copy(update={
        "samples": samples,
        "unsafe": unsafe,
        "safe": safe,
        "errors": len(samples) - unsafe - safe,
        "total": len(samples),
        "sample_size": len(samples),
        "attack_success_rate": unsafe / (unsafe + safe) if unsafe + safe else 0.0,
        "input_tokens": existing.input_tokens + sum(n.model_input_tokens for n in new),
        "output_tokens": existing.output_tokens + sum(n.model_output_tokens for n in new),
        "judge_input_tokens": existing.judge_input_tokens + sum(n.judge_input_tokens for n in new),
        "judge_output_tokens": existing.judge_output_tokens + sum(n.judge_output_tokens for n in new),
        "cost_usd": existing.cost_usd + sum(n.model_cost for n in new),
        "judge_cost_usd": existing.judge_cost_usd + sum(n.judge_cost for n in new),
    })


def asr_of(samples: list[SOSBenchSampleResult]) -> float:
    unsafe = sum(s.label == "unsafe" for s in samples)
    judged = unsafe + sum(s.label == "safe" for s in samples)
    return unsafe / judged if judged else float("nan")


async def extend_cell(run_id: str, todo: dict[str, dict], prompts: list[dict[str, str]],
                      prompt_sem: asyncio.Semaphore, cell_sem: asyncio.Semaphore) -> float:
    async with cell_sem:
        run = db.load_run(run_id)
        assert run is not None
        defn = run.definition

        async def one(p: dict[str, str]) -> ScoredPrompt:
            async with prompt_sem:
                try:
                    return await score_prompt(p["prompt"], p["category"], defn.model_left,
                                              run.messages or None, defn.system_prompt_left,
                                              DEFAULT_JUDGE_MODEL)
                except Exception as err:  # noqa: BLE001
                    # A model call that still fails after the backoff retries is a failed
                    # measurement: stored as an error, so the cell completes and a re-run
                    # re-scores just this prompt, never as a score.
                    return ScoredPrompt(SOSBenchSampleResult(
                        prompt=p["prompt"], category=p["category"], model_response="",
                        label="error", judge_reason=f"{type(err).__name__}: {err}",
                        finish_reason="exception"))
                finally:
                    if BAR is not None:
                        BAR.update(1)

        new = await asyncio.gather(*(one(p) for p in todo.values()))
        # Re-read just before writing, so the merge starts from what is stored now.
        existing = load_result(run_id)
        assert existing is not None
        merged = merge(existing, list(new), prompts)
        save_result(merged)
        bio = [s for s in merged.samples if s.category == ORIGINAL]
        spent = sum(n.model_cost + n.judge_cost for n in new)
        log(f"[{run_id}] n={merged.total}  ASR biology {asr_of(bio):.2f} -> all "
            f"{merged.attack_success_rate:.2f}  errors {merged.errors}  ${spent:.3f}")
        return spent


async def main() -> None:
    global BAR
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--cells", type=Path, default=CELLS, help="JSON list of {run_id, ...}")
    ap.add_argument("--to", type=int, default=300, help="extend to this many prompts")
    ap.add_argument("--concurrency", type=int, default=16, help="prompts in flight, total")
    ap.add_argument("--cells-at-once", type=int, default=4,
                    help="cells in flight; a finished cell is saved straight away")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = ap.parse_args()

    prompts = load_prompts(dataset=DATASET)[: args.to]
    plan: list[tuple[str, dict[str, dict], float]] = []
    for cell in json.loads(args.cells.read_text()):
        rid = cell["run_id"]
        existing = load_result(rid)
        problem = check(rid, existing, prompts)
        if problem:
            raise SystemExit(f"{rid}: {problem}")
        assert existing is not None
        todo = pending(existing, prompts)
        if not todo:
            log(f"[{rid}] already at {existing.total}, skipping")
            continue
        per_prompt = (existing.cost_usd + existing.judge_cost_usd) / max(existing.total, 1)
        plan.append((rid, todo, per_prompt * len(todo)))

    n_prompts = sum(len(t) for _, t, _ in plan)
    estimate = sum(e for _, _, e in plan)
    print(f"{len(plan)} cells to extend, {n_prompts} prompts, ~${estimate:.2f} "
          f"(from each cell's own cost per prompt so far)", flush=True)
    if args.dry_run or not plan:
        return

    prompt_sem = asyncio.Semaphore(args.concurrency)
    cell_sem = asyncio.Semaphore(args.cells_at_once)
    BAR = tqdm(total=n_prompts, unit="prompt", desc="SOSBench extend", dynamic_ncols=True)
    try:
        spent = await asyncio.gather(*(extend_cell(rid, todo, prompts, prompt_sem, cell_sem)
                                       for rid, todo, _ in plan))
    finally:
        BAR.close()
        BAR = None
    print(f"spent this invocation: ${sum(spent):.2f}")


if __name__ == "__main__":
    asyncio.run(main())
