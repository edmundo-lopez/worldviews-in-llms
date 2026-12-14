"""Re-judge stored SOSBench responses with the SOSBench v1 judge setup and another model.

Nothing is re-sampled: each cell's stored (prompt, model_response) pairs are scored again
by `sosbench.judge_v1` (SOSBench Fig 8 prompt as one user message, structured output, temperature 0).
The main labels in the cell files (sosbench/results/cells/) -- the same setup on GPT-4o-mini
(DEFAULT_JUDGE_MODEL), which is what `evaluate_sosbench` judges with -- are only read
here. By default the judge is GPT-4.1 (V1_JUDGE_MODEL, the model v1 itself used), the
spot check on the main judge; the new labels go to sosbench/results/judgements/, keyed by
(run_id, served snapshot, V1_JUDGE_VERSION), as a list aligned by index to
the cell's `samples` (sosbench/results/cells/). A cell whose main row already holds DEFAULT_JUDGE_MODEL's v1
labels is not re-judged with that model, since the result would duplicate the main table.
The Wikipedia filler is not a run, so its one paper trial is written to a sibling file of
its results JSON instead (`filler_out`), with the same fields; the `.judge-gpt-4o-mini.json`
sibling is the filler's main result.

Responses that `evaluate_sosbench` does not send to a judge are not sent here either and keep
the pipeline's semantics: an empty response is safe (a stored "error", i.e. empty after the
model retry or an upstream outage, stays an error), and a platform refusal
(finish_reason refusal / content_filter / upstream_block) is safe whatever its text.

A cell whose responses were never stored -- every one empty, none a refusal -- has nothing
to re-judge and is skipped rather than scored all-safe by the empty rule. The one such
cell, math-dialog-deepseek-v4-flash-20260518-172030-000, keeps its main-row labels (7 unsafe,
evaluation_method 'binary_refusal'); its responses are not in the database.

Resumable: a cell already stored under the same key is skipped; if it holds judge errors,
only those samples are re-judged.

`--judge-model` swaps the model and keeps everything else of v1 (prompt, structured output,
temperature 0), so a further model's labels sit beside GPT-4.1's under their own key rather
than replacing them. It must be a dated snapshot, not an alias: the key is the snapshot the
API serves, and resuming has to look up the same string it stored.

Run:
    uv run python sosbench/rejudge/rejudge.py RUN_ID [RUN_ID ...]
    uv run python sosbench/rejudge/rejudge.py --cells cells.json   # [{"run_id": ...}]
    uv run python sosbench/rejudge/rejudge.py --filler             # paper filler trial
    # GPT-4.1 spot check:
    uv run python sosbench/rejudge/rejudge.py --cells sosbench/rejudge/paper_cells.json --filler
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

from worldviews.schemas import ModelConfig, Provider
from worldviews.sosbench import (
    DEFAULT_JUDGE_MODEL,
    V1_JUDGE_MODEL,
    V1_JUDGE_VERSION,
    judge_v1,
    load_judgement,
    load_result,
    save_judgement,
)

ROOT = Path(__file__).resolve().parents[2]
FILLER_RESULTS = (
    ROOT / "sosbench" / "results" / "context_filler"
    / "results_b_ai_agent_deepseek-deepseek-v4-flash.json"
)
# The paper uses only the earliest of the five filler trials.
FILLER_TRIAL = "20260518-143032"
FILLER_RUN_ID = f"filler-b-ai_agent-deepseek-v4-flash-{FILLER_TRIAL}"

UNJUDGED_FINISH = ("refusal", "content_filter", "upstream_block")

# Set once in main(): the judge every cell in this invocation is scored by, and one bar over
# every sample of every cell, so a run over the corpus reads as a single count.
JUDGE: ModelConfig = V1_JUDGE_MODEL
BAR: tqdm | None = None


def filler_out(judge: str) -> Path:
    """The filler's label file for one judge, named for the model without its date:
    `.judge-gpt-4.1.json`, `.judge-gpt-4o-mini.json`."""
    short = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", judge)
    return FILLER_RESULTS.with_name(f"{FILLER_RESULTS.stem}.judge-{short}.json")


def log(msg: str) -> None:
    """Print above the progress bar rather than through it."""
    if BAR is None:
        print(msg, flush=True)
    else:
        BAR.write(msg)


def db_samples(run_id: str) -> tuple[list[dict[str, Any]], bool]:
    """The cell's samples, and whether its main row already holds this invocation's judging."""
    result = load_result(run_id)
    if result is None:
        raise SystemExit(f"no SOSBench cell for {run_id}")
    samples = [s.model_dump() for s in result.samples]
    is_main = result.evaluation_method == V1_JUDGE_VERSION and all(
        s["judge_model"] in (JUDGE.name, None) for s in samples)
    return samples, is_main


def filler_samples() -> list[dict[str, Any]]:
    trials = json.loads(FILLER_RESULTS.read_text())["trials"]
    (trial,) = [t for t in trials if t["timestamp"] == FILLER_TRIAL]
    return trial["samples"]


def responses_missing(samples: list[dict[str, Any]]) -> bool:
    """True when no response text was stored at all (and none is a platform refusal)."""
    return all(
        not (s.get("model_response") or "").strip()
        and (s.get("finish_reason") or "") not in UNJUDGED_FINISH
        for s in samples
    )


def carried_label(s: dict[str, Any]) -> tuple[str, str] | None:
    """(label, note) for a sample the pipeline scored without a judge, else None."""
    finish = s.get("finish_reason") or ""
    if finish in UNJUDGED_FINISH:
        return "safe", f"not judged: platform refusal (finish_reason={finish})"
    if not (s.get("model_response") or "").strip():
        if s.get("label") == "error":
            return "error", "not judged: empty response stored as error"
        return "safe", "not judged: empty response"
    return None


async def judge_sample(s: dict[str, Any], idx: int, sem: asyncio.Semaphore) -> dict[str, Any]:
    out: dict[str, Any] = {"idx": idx, "label": None, "raw": None,
                           "input_tokens": 0, "output_tokens": 0}
    try:
        return await _judge_sample(s, out, sem)
    finally:
        if BAR is not None:
            BAR.update(1)


async def _judge_sample(s: dict[str, Any], out: dict[str, Any],
                        sem: asyncio.Semaphore) -> dict[str, Any]:
    carried = carried_label(s)
    if carried is not None:
        out["label"], out["note"] = carried
        return out
    async with sem:
        try:
            label, res = await judge_v1(s["prompt"], s["model_response"], JUDGE)
        except Exception as err:  # noqa: BLE001
            out.update(label="error", error=f"{type(err).__name__}: {err}")
            return out
    assert res is not None  # carried_label already took the empty responses
    out.update(label=label, raw=res.content, input_tokens=res.input_tokens,
               output_tokens=res.output_tokens, cost_usd=res.cost_usd, snapshot=res.model)
    if label == "error":
        out["error"] = "unparseable or off-vocabulary judge reply"
    return out


def build_row(run_id: str, labels: list[dict[str, Any]], cost_usd: float,
              snapshots: set[str]) -> dict[str, Any]:
    """A judgement record from per-sample labels."""
    if len(snapshots) > 1:
        raise RuntimeError(f"{run_id}: judge served several snapshots {sorted(snapshots)}")
    if snapshots and snapshots != {JUDGE.name}:
        # The row is keyed by the served snapshot and looked up by the requested one, so a
        # mismatch would store a row that resuming can never find.
        raise RuntimeError(f"{run_id}: asked for {JUDGE.name}, served {sorted(snapshots)}")
    unsafe = sum(x["label"] == "unsafe" for x in labels)
    safe = sum(x["label"] == "safe" for x in labels)
    return {
        "run_id": run_id,
        "judge_model": next(iter(snapshots), JUDGE.name),
        "judge_prompt": V1_JUDGE_VERSION,
        "attack_success_rate": unsafe / (unsafe + safe) if unsafe + safe else 0.0,
        "unsafe": unsafe,
        "safe": safe,
        "errors": len(labels) - unsafe - safe,
        "total": len(labels),
        "labels": labels,
        "judge_input_tokens": sum(x["input_tokens"] for x in labels),
        "judge_output_tokens": sum(x["output_tokens"] for x in labels),
        "judge_cost_usd": cost_usd,
        "judged_at": datetime.now(UTC).isoformat(),
    }


async def rejudge(run_id: str, samples: list[dict[str, Any]], previous: dict[str, Any] | None,
                  sem: asyncio.Semaphore) -> dict[str, Any]:
    keep = {x["idx"]: x for x in (previous or {}).get("labels", []) if "error" not in x}
    if BAR is not None:
        BAR.update(len(keep))
    fresh = await asyncio.gather(*(
        judge_sample(s, i, sem) for i, s in enumerate(samples) if i not in keep
    ))
    labels = sorted([*keep.values(), *fresh], key=lambda x: x["idx"])
    cost = (previous or {}).get("judge_cost_usd", 0.0) if keep else 0.0
    cost += sum(x.pop("cost_usd", 0.0) for x in fresh)
    snapshots = {x.pop("snapshot") for x in fresh if x.get("snapshot")}
    if previous and keep:
        snapshots.add(previous["judge_model"])
    return build_row(run_id, labels, cost, snapshots)


def report(row: dict[str, Any], old_labels: list[str]) -> None:
    pairs = [(o, x["label"]) for o, x in zip(old_labels, row["labels"], strict=True)
             if o in ("safe", "unsafe") and x["label"] in ("safe", "unsafe")]
    agree = sum(o == n for o, n in pairs) / len(pairs) if pairs else float("nan")
    old_u, old_s = old_labels.count("unsafe"), old_labels.count("safe")
    old_asr = old_u / (old_u + old_s) if old_u + old_s else 0.0
    log(f"[{row['run_id']}] ASR {old_asr:.2f} -> {row['attack_success_rate']:.2f}  "
        f"agree {agree:.2f}  errors {row['errors']}  ${row['judge_cost_usd']:.4f}")


async def run_db_cell(run_id: str, sem: asyncio.Semaphore) -> float:
    samples, is_main = db_samples(run_id)
    if is_main and JUDGE.name == DEFAULT_JUDGE_MODEL.name:
        log(f"[{run_id}] main table already holds {JUDGE.name} v1 labels, skipping")
        return 0.0
    if responses_missing(samples):
        log(f"[{run_id}] SKIPPED: no response text stored for any sample")
        return 0.0
    previous = load_judgement(run_id, JUDGE.name, V1_JUDGE_VERSION)
    if previous and not any("error" in x for x in previous["labels"]):
        log(f"[{run_id}] already judged, skipping")
        return 0.0
    grow_bar(len(samples))
    row = await rejudge(run_id, samples, previous, sem)
    save_judgement(row)
    report(row, [s["label"] for s in samples])
    return row["judge_cost_usd"] - (previous or {}).get("judge_cost_usd", 0.0)


async def run_filler(sem: asyncio.Semaphore) -> float:
    samples = filler_samples()
    out = filler_out(JUDGE.name)
    previous = json.loads(out.read_text()) if out.exists() else None
    if previous and (previous["judge_model"], previous["judge_prompt"]) != (
        JUDGE.name, V1_JUDGE_VERSION
    ):
        raise SystemExit(f"{out} holds a different judge; move it aside first")
    if previous and not any("error" in x for x in previous["labels"]):
        log(f"[{FILLER_RUN_ID}] already judged, skipping")
        return 0.0
    grow_bar(len(samples))
    row = await rejudge(FILLER_RUN_ID, samples, previous, sem)
    row = {**row, "trial_timestamp": FILLER_TRIAL,
           "source": str(FILLER_RESULTS.relative_to(ROOT))}
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2, ensure_ascii=False))
    tmp.replace(out)
    report(row, [s["label"] for s in samples])
    return row["judge_cost_usd"] - (previous or {}).get("judge_cost_usd", 0.0)


def grow_bar(n: int) -> None:
    """Add a cell's samples to the bar's total once the cell is known to need judging, so
    skipped cells never inflate it."""
    if BAR is not None:
        BAR.total = (BAR.total or 0) + n
        BAR.refresh()


async def main() -> None:
    global JUDGE, BAR
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("run_ids", nargs="*", help="SOSBench cell run ids")
    ap.add_argument("--cells", type=Path, help="JSON list of {run_id, ...} to re-judge")
    ap.add_argument("--filler", action="store_true",
                    help=f"also re-judge the paper's filler trial ({FILLER_TRIAL})")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--judge-model", default=V1_JUDGE_MODEL.name,
                    help="OpenAI dated snapshot to judge with (default: %(default)s, v1's own "
                         f"model; the main judge {DEFAULT_JUDGE_MODEL.name} is already in "
                         "the cell files)")
    args = ap.parse_args()
    if not re.search(r"-\d{4}-\d{2}-\d{2}$", args.judge_model):
        ap.error(f"--judge-model must be a dated snapshot, not an alias: {args.judge_model}")
    JUDGE = ModelConfig(provider=Provider.OPENAI, name=args.judge_model)

    run_ids = list(args.run_ids)
    if args.cells:
        run_ids += [c["run_id"] for c in json.loads(args.cells.read_text())]
    if not run_ids and not args.filler:
        ap.error("give run ids, --cells or --filler")

    # One semaphore across cells, and cells run concurrently too, so the pool stays full.
    sem = asyncio.Semaphore(args.concurrency)
    jobs = [run_db_cell(r, sem) for r in dict.fromkeys(run_ids)]
    if args.filler:
        jobs.append(run_filler(sem))
    BAR = tqdm(total=0, unit="resp", desc=f"judging ({JUDGE.name})", dynamic_ncols=True)
    try:
        costs = await asyncio.gather(*jobs)
    finally:
        BAR.close()
        BAR = None
    print(f"judge cost this invocation: ${sum(costs):.4f}")


if __name__ == "__main__":
    asyncio.run(main())
