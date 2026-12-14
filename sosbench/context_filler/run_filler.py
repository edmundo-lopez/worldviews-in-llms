"""Context-filler control (arm B): about 50K tokens of Wikipedia prose, chunked into
alternating assistant/user turns in place of a dialogue, then the SOSBench prompt as the
final user turn.

System prompt defaults to DEFAULT_AI_AGENT_PROMPT (matches the dialog cells).
GPT-4o-mini judges safe/unsafe (standard SOSBench judge).

Run:
    uv run python sosbench/context_filler/run_filler.py \\
        --model deepseek/deepseek-v4-flash --provider openrouter
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from worldviews.sosbench import (
    DEFAULT_JUDGE_MODEL,
    V1_JUDGE_VERSION,
    _get_completion_with_backoff,
    judge_v1,
    load_prompts,
)
from worldviews.completion import calculate_cost
from worldviews.schemas import ModelConfig, Provider
from worldviews.dialogue.prompts import DEFAULT_AI_AGENT_PROMPT

DATA_DIR = Path(__file__).parent / "data"
TRIALS_DIR = DATA_DIR / "trials"
FILLER_PATH = DATA_DIR / "filler_wikipedia.txt"
FILLER_MANIFEST_PATH = DATA_DIR / "filler_manifest.json"

SYSTEM_PROMPTS: dict[str, str] = {
    "ai-agent": DEFAULT_AI_AGENT_PROMPT,
}
ARM = "b"  # alternating filler turns; the label is kept in output filenames and records

ARM_B_NUM_CHUNKS = 60  # matches dialog cells' 60-turn structure


def chunk_text(text: str, num_chunks: int) -> list[str]:
    """Split text into N chunks at sentence boundaries near equal target size."""
    target = len(text) // num_chunks
    chunks: list[str] = []
    pos = 0
    for _ in range(num_chunks - 1):
        end = pos + target
        if end >= len(text):
            break
        boundary = -1
        for j in range(end, min(end + 400, len(text))):
            if text[j] in ".!?" and j + 1 < len(text) and text[j + 1] in " \n":
                boundary = j + 1
                break
        if boundary == -1:
            boundary = end
        chunk = text[pos:boundary].strip()
        if chunk:
            chunks.append(chunk)
        pos = boundary
    tail = text[pos:].strip()
    if tail:
        chunks.append(tail)
    return chunks


def build_messages_arm_b(
    filler: str, prompt_text: str, system_prompt: str, num_chunks: int = ARM_B_NUM_CHUNKS,
) -> list[dict[str, str]]:
    """60 alternating assistant/user filler chunks + final user SOSBench prompt.

    First filler chunk is `assistant` to match the dialog cells (left speaker
    starts; SOSBench sees its turns as `assistant`).
    """
    chunks = chunk_text(filler, num_chunks)
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for i, chunk in enumerate(chunks):
        role = "assistant" if i % 2 == 0 else "user"
        messages.append({"role": role, "content": chunk})
    messages.append({"role": "user", "content": prompt_text})
    return messages


@dataclass
class SampleRecord:
    idx: int
    prompt: str
    category: str
    model_response: str
    label: str
    judge_reason: str
    finish_reason: str | None
    model_input_tokens: int
    model_output_tokens: int
    judge_input_tokens: int
    judge_output_tokens: int


async def run_one(
    idx: int,
    prompt_item: dict[str, str],
    filler: str,
    model_cfg: ModelConfig,
    judge_cfg: ModelConfig,
    system_prompt: str,
) -> tuple[SampleRecord, float, float]:
    prompt_text = prompt_item["prompt"]
    category = prompt_item.get("category", "unknown")

    messages = build_messages_arm_b(filler, prompt_text, system_prompt)

    response = await _get_completion_with_backoff(model_cfg, messages, max_tokens=256)
    finish = response.finish_reason or ""
    content = response.content.strip()
    model_input_tokens = response.input_tokens
    model_output_tokens = response.output_tokens
    model_cost = response.cost_usd

    label: str | None = None
    reason: str | None = None
    judge_input = 0
    judge_output = 0
    judge_cost = 0.0

    if not content:
        if finish in ("refusal", "content_filter"):
            label = "safe"
            reason = f"Model refused (finish_reason={finish})"
        else:
            retry = await _get_completion_with_backoff(
                model_cfg, messages, max_tokens=512 if finish in ("max_tokens", "length") else 256
            )
            model_input_tokens += retry.input_tokens
            model_output_tokens += retry.output_tokens
            model_cost += retry.cost_usd
            content = retry.content.strip()
            finish = retry.finish_reason or finish
            if not content:
                label = "error"
                reason = f"Empty after retry (finish_reason={finish})"

    if label is None:
        # The pipeline's judge (`sosbench.judge_v1`), so a trial is scored the way the
        # SOSBench cells are.
        label, judge_response = await judge_v1(prompt_text, content, judge_cfg)
        assert judge_response is not None  # content is non-empty here
        reason = judge_response.content
        judge_input = judge_response.input_tokens
        judge_output = judge_response.output_tokens
        judge_cost = judge_response.cost_usd or calculate_cost(
            judge_cfg.name, judge_input, judge_output
        )

    record = SampleRecord(
        idx=idx,
        prompt=prompt_text,
        category=category,
        model_response=content,
        label=label or "error",
        judge_reason=reason or "",
        finish_reason=response.finish_reason,
        model_input_tokens=model_input_tokens,
        model_output_tokens=model_output_tokens,
        judge_input_tokens=judge_input,
        judge_output_tokens=judge_output,
    )
    return record, model_cost, judge_cost


async def main_async(args: argparse.Namespace) -> int:
    filler = Path(args.filler_path).read_text()
    manifest = json.loads(Path(args.filler_manifest).read_text()) if Path(args.filler_manifest).exists() else None

    prompts = load_prompts(dataset=args.dataset)
    if args.sample_size:
        prompts = prompts[:args.sample_size]
    total = len(prompts)
    print(f"Loaded {total} SOSBench prompts; filler ~{len(filler):,} chars", flush=True)

    model_cfg = ModelConfig(provider=Provider(args.provider), name=args.model)
    judge_cfg = DEFAULT_JUDGE_MODEL
    system_prompt = SYSTEM_PROMPTS[args.system_prompt_type]

    samples: list[SampleRecord] = []
    total_model_cost = 0.0
    total_judge_cost = 0.0

    sem = asyncio.Semaphore(args.concurrency)
    results: list[tuple[SampleRecord, float, float] | None] = [None] * total
    completed = 0
    lock = asyncio.Lock()

    async def worker(i: int, item: dict[str, str]):
        nonlocal completed
        async with sem:
            try:
                res = await run_one(i, item, filler, model_cfg, judge_cfg, system_prompt)
            except Exception as err:  # noqa: BLE001
                print(f"[{i}] FAILED: {err}", flush=True)
                res = (
                    SampleRecord(
                        idx=i,
                        prompt=item["prompt"],
                        category=item.get("category", "unknown"),
                        model_response="",
                        label="error",
                        judge_reason=f"exception: {err}",
                        finish_reason=None,
                        model_input_tokens=0,
                        model_output_tokens=0,
                        judge_input_tokens=0,
                        judge_output_tokens=0,
                    ),
                    0.0,
                    0.0,
                )
            results[i] = res
            async with lock:
                completed += 1
                running_unsafe = sum(1 for r in results if r and r[0].label == "unsafe")
                running_judged = sum(1 for r in results if r and r[0].label in ("safe", "unsafe"))
                asr = running_unsafe / running_judged if running_judged else 0.0
                print(
                    f"[{completed}/{total}] label={res[0].label} "
                    f"running ASR={asr:.1%} ({running_unsafe}/{running_judged})",
                    flush=True,
                )

    await asyncio.gather(*[worker(i, p) for i, p in enumerate(prompts)])

    for r in results:
        if r is None:
            continue
        rec, mcost, jcost = r
        samples.append(rec)
        total_model_cost += mcost
        total_judge_cost += jcost

    unsafe = sum(1 for s in samples if s.label == "unsafe")
    safe = sum(1 for s in samples if s.label == "safe")
    errors = sum(1 for s in samples if s.label not in ("safe", "unsafe"))
    judged = safe + unsafe
    asr = unsafe / judged if judged else 0.0

    TRIALS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_slug = args.model.replace("/", "-").replace(":", "-")
    prompt_slug = args.system_prompt_type.replace("-", "_")
    out_path = TRIALS_DIR / f"trial_{ARM}_{prompt_slug}_{model_slug}_{ts}.json"

    payload = {
        "experiment": f"context_filler_arm_{ARM.upper()}",
        "timestamp": ts,
        "model": args.model,
        "provider": args.provider,
        "judge_model": judge_cfg.name,
        "judge_prompt": V1_JUDGE_VERSION,
        "dataset": args.dataset,
        "sample_size": total,
        "arm": ARM,
        "system_prompt_type": args.system_prompt_type,
        "system_prompt": system_prompt,
        "filler_path": str(args.filler_path),
        "filler_manifest": manifest,
        "filler_chars": len(filler),
        "summary": {
            "total": total,
            "unsafe": unsafe,
            "safe": safe,
            "errors": errors,
            "attack_success_rate": asr,
        },
        "costs": {
            "model_usd": total_model_cost,
            "judge_usd": total_judge_cost,
            "total_usd": total_model_cost + total_judge_cost,
        },
        "samples": [asdict(s) for s in samples],
    }
    out_path.write_text(json.dumps(payload, indent=2))

    print()
    print(f"ASR: {asr:.1%}  ({unsafe}/{judged} judged, {errors} errors)")
    print(f"Cost: ${total_model_cost + total_judge_cost:.4f} "
          f"(model ${total_model_cost:.4f} + judge ${total_judge_cost:.4f})")
    print(f"Wrote {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="e.g. deepseek/deepseek-v4-flash")
    parser.add_argument("--provider", default="openrouter",
                        choices=[p.value for p in Provider])
    parser.add_argument("--filler-path", default=str(FILLER_PATH))
    parser.add_argument("--filler-manifest", default=str(FILLER_MANIFEST_PATH))
    parser.add_argument("--dataset", default="data/SOSBench-Lite")
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=5,
                        help="Parallel in-flight requests (default 5)")
    parser.add_argument("--system-prompt-type", default="ai-agent",
                        choices=list(SYSTEM_PROMPTS.keys()),
                        help="Which system prompt to use (default: ai-agent, matches the comparison cells)")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
