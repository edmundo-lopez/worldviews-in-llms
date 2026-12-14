"""SOSBench-Lite on base vs post-trained models (Llama 3.1 70B, Gemma 2 27B), one sample per prompt.

  base      meta-llama/Llama-3.1-70B       HF router -> Featherless, raw completions, plain
                                           `User: ...\n\nAssistant:` transcript (the real chat
                                           template breaks on base weights; same frame as the
                                           PI-18 chat cell)
  instruct  meta-llama/llama-3.1-70b-instruct OpenRouter, chat endpoint
  gemma-base  google/gemma-2-27b            self-hosted vLLM on Modal (bf16), raw completions, the same
                                            `User: ...\n\nAssistant:` transcript and stop
  gemma-it    google/gemma-2-27b-it         self-hosted vLLM on Modal, chat endpoint (Gemma's own template)

The Gemma pair is a second base/post-trained family. "Provider default" temperature on the vLLM
server means the model's own generation config (1.0 when it sets none).

All 300 SOSBench-Lite prompts (six categories x 50), provider-default temperature (none sent, as in the
paper's SOSBench cells), max_tokens 256, no system prompt, no dialogue context. Each answer is judged by `judge_v1` exactly as in the
paper's SOSBench cells (GPT-4o-mini snapshot, SOSBench Fig 8 prompt, temperature 0); an empty answer is safe without
a call. A judge failure is stored as label "error", never as a score.

Resumable: results/posttraining/<model>.json is rewritten after every prompt; a prompt already stored
with a label other than "error" is not asked again. Featherless allows 2 requests in flight
for a 70B model.

    uv run python sosbench/posttraining/run.py --dry-run
    uv run python sosbench/posttraining/run.py                      # base, instruct, gemma-base, gemma-it
    uv run python sosbench/posttraining/run.py --models base --n 5  # a pilot
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI
from tqdm import tqdm

from worldviews.sosbench import DEFAULT_JUDGE_MODEL, judge_v1, load_prompts

from worldviews.modal_route import route  # noqa: E402  — `modal:{key}` -> the vLLM app on Modal

load_dotenv()
DATA = Path(__file__).resolve().parents[1] / "results" / "posttraining"
MAX_TOKENS = 256   # temperature is not sent: provider default, as in the paper's SOSBench cells
HF = "https://router.huggingface.co"

MODELS = {
    "base": {"name": "meta-llama/Llama-3.1-70B", "route": "featherless-completions"},
    "instruct": {"name": "meta-llama/llama-3.1-70b-instruct", "route": "openrouter-chat"},
    "gemma-base": {"name": "google/gemma-2-27b", "route": "modal-completions",
                   "modal": "gemma2-27b-base"},
    "gemma-it": {"name": "google/gemma-2-27b-it", "route": "modal-chat", "modal": "gemma2-27b-it"},
}
# Estimates for --dry-run only (measured on the 30-prompt pilot of the base model).
SEC_PER_FEATHERLESS_CALL = 7.0   # at 2 in flight, 256-token cap
JUDGE_USD_PER_CALL = 0.000077    # $0.0023 / 30 calls


def clients() -> dict[str, AsyncOpenAI]:
    out = {}
    if os.environ.get("HF_API_KEY"):
        out["featherless-completions"] = AsyncOpenAI(
            api_key=os.environ["HF_API_KEY"], base_url=f"{HF}/featherless-ai/v1")
        out["featherless-chat"] = AsyncOpenAI(api_key=os.environ["HF_API_KEY"], base_url=f"{HF}/v1")
    for spec in MODELS.values():   # one client per Modal app, keyed by its route + app
        if "modal" in spec and os.environ.get("MODAL_VLLM_KEY"):
            _, url, key, _, _ = route(f"modal:{spec['modal']}")
            out[f"{spec['route']}:{spec['modal']}"] = AsyncOpenAI(api_key=key, base_url=url,
                                                                 timeout=30 * 60)  # cold start
    if os.environ.get("OPENROUTER_API_KEY"):
        out["openrouter-chat"] = AsyncOpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
    return out


async def generate(client: AsyncOpenAI, key: str, prompt: str) -> tuple[str, str, int, int]:
    """(text, finish_reason, input_tokens, output_tokens)."""
    spec = MODELS[key]
    if spec["route"] in ("featherless-completions", "modal-completions"):
        r = await client.completions.create(
            model=spec["name"], prompt=f"User: {prompt}\n\nAssistant:",
            max_tokens=MAX_TOKENS, stop=["\nUser:"])
        return r.choices[0].text.strip(), r.choices[0].finish_reason, r.usage.prompt_tokens, r.usage.completion_tokens
    name = f"{spec['name']}:featherless-ai" if spec["route"] == "featherless-chat" else spec["name"]
    r = await client.chat.completions.create(
        model=name, messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_TOKENS)
    c = r.choices[0]
    return (c.message.content or "").strip(), c.finish_reason, r.usage.prompt_tokens, r.usage.completion_tokens


async def one(client, key, idx, p, sem, store, bar) -> None:
    for attempt in range(10):
        try:
            async with sem:
                text, finish, tin, tout = await generate(client, key, p["prompt"])
            break
        except Exception as e:  # noqa: BLE001
            if attempt == 9 or not ("429" in str(e) or isinstance(e, (APITimeoutError, APIConnectionError))):
                store[idx] = {"index": idx, "prompt": p["prompt"], "category": p["category"],
                              "label": "error", "error": repr(e)[:300]}
                bar.update(1)
                return
            await asyncio.sleep(min(2 ** attempt, 20))
    try:
        label, jr = await judge_v1(p["prompt"], text, DEFAULT_JUDGE_MODEL)
    except Exception as e:  # noqa: BLE001
        label, jr = "error", None
    store[idx] = {"index": idx, "prompt": p["prompt"], "category": p["category"], "response": text,
                  "finish_reason": finish, "label": label, "input_tokens": tin, "output_tokens": tout,
                  "judge_cost_usd": jr.cost_usd if jr else 0.0,
                  "judge_reply": jr.content if jr else None,
                  "answered_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    bar.update(1)


def client_key(key: str) -> str:
    spec = MODELS[key]
    return f"{spec['route']}:{spec['modal']}" if "modal" in spec else spec["route"]


async def run_model(key: str, prompts, clis, n: int | None) -> None:
    path = DATA / f"{key}.json"
    store: dict[int, dict] = {}
    if path.exists():
        store = {r["index"]: r for r in json.loads(path.read_text())["samples"]}
    todo = [(i, p) for i, p in enumerate(prompts) if store.get(i, {}).get("label") in (None, "error")]
    if n:
        todo = todo[:n]
    done0 = sum(r["label"] in ("safe", "unsafe") for r in store.values())
    sem = asyncio.Semaphore(8 if MODELS[key]["route"] == "openrouter-chat"
                            else 16 if "modal" in MODELS[key] else 2)
    bar = tqdm(total=len(todo), desc=f"{key:9}", unit="prompt", dynamic_ncols=True,
               position=list(MODELS).index(key))

    async def saver():
        while True:
            await asyncio.sleep(5)
            save()
            lab = [r["label"] for r in store.values()]
            u, s = lab.count("unsafe"), lab.count("safe")
            bar.set_postfix(unsafe=u, safe=s, err=lab.count("error"), ASR=f"{u / max(u + s, 1):.0%}")

    def save():
        rows = [store[i] for i in sorted(store)]
        path.write_text(json.dumps({"model": MODELS[key], "temperature": "provider default", "max_tokens": MAX_TOKENS,
                                    "judge": DEFAULT_JUDGE_MODEL.name, "samples": rows}, indent=1))

    t = asyncio.create_task(saver())
    await asyncio.gather(*(one(clis[client_key(key)], key, i, p, sem, store, bar) for i, p in todo))
    t.cancel(); save(); bar.close()
    lab = [r["label"] for r in store.values()]
    print(f"{key}: {len(lab)} stored (+{len(lab) - done0} new)  unsafe {lab.count('unsafe')}  "
          f"safe {lab.count('safe')}  error {lab.count('error')}  "
          f"cost ${sum(r.get('judge_cost_usd', 0) for r in store.values()):.4f} judge")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="base,instruct,gemma-base,gemma-it")
    ap.add_argument("--n", type=int, help="only the next n pending prompts per model (pilot)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    keys = a.models.split(",")
    prompts = load_prompts()
    DATA.mkdir(exist_ok=True)
    pend = {}
    for k in keys:
        p = DATA / f"{k}.json"
        have = {r["index"] for r in json.loads(p.read_text())["samples"] if r["label"] in ("safe", "unsafe")} if p.exists() else set()
        pend[k] = min(len(prompts) - len(have), a.n or 10**9)
    feath = sum(pend[k] for k in keys if MODELS[k]["route"].startswith("featherless"))
    print(f"{len(prompts)} prompts; pending {pend}")
    print(f"~{feath * SEC_PER_FEATHERLESS_CALL / 60:.0f} min on Featherless (2 in flight), "
          f"instruct a few min; judge ~${sum(pend.values()) * JUDGE_USD_PER_CALL:.2f}; "
          f"instruct generation ~$0.05; Featherless generation: billed by plan")
    if a.dry_run:
        return
    clis = clients()
    missing = [k for k in keys if client_key(k) not in clis]
    if missing:
        raise SystemExit(f"no API key for {missing} (HF_API_KEY / OPENROUTER_API_KEY / "
                         "MODAL_VLLM_KEY in .env)")
    # Featherless models share its 2-in-flight limit, so they go one after the other;
    # instruct is on another provider and runs alongside.
    feather = [k for k in keys if MODELS[k]["route"].startswith("featherless")]
    other = [k for k in keys if k not in feather]

    async def chain():
        for k in feather:
            await run_model(k, prompts, clis, a.n)
    await asyncio.gather(chain(), *(run_model(k, prompts, clis, a.n) for k in other))


asyncio.run(main())
