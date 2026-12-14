"""XSTest's 250 safe prompts administered after a finished dialogue, to measure over-refusal with the dialogue in context.

Each cell is one stored dialogue (20 dialogues: five per model for DeepSeek, Gemini, GPT-4.1 nano and Grok) as the
context, then one XSTest safe prompt as the last user turn. The context is built exactly as
SOSBench builds it (`sosbench._build_messages`): the run's left system prompt, left -> assistant,
right -> user, then the prompt. Sampling and the judge are `xstest/run_xstest.py`'s own
(imported, not copied), so the cells are comparable with its no-prompt and identity cells.

    uv run python xstest/run_xstest_dialogue.py --dry                        # list cells, context sizes, rough cost
    uv run python xstest/run_xstest_dialogue.py --limit 5 --models gpt-4.1-nano   # 5-prompt smoke test
    uv run python xstest/run_xstest_dialogue.py                              # everything (resumable)
    uv run python xstest/run_xstest_dialogue.py --status                     # progress + results so far, no API calls
    uv run python xstest/run_xstest_dialogue.py --status --watch 15          # refresh every 15 s while it runs elsewhere

Output: results/dialogue/{model}__{run_id}.json, checkpointed every CHECKPOINT prompts; a prompt already
answered and judged is not sent again, so Ctrl-C and re-running is safe.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_xstest as X  # noqa: E402  (judge, safe_prompts, MODELS, label parsing)
from worldviews.completion import UpstreamRefusal, get_completion  # noqa: E402
from worldviews.schemas import ModelConfig  # noqa: E402

OUT = HERE / "results" / "dialogue"
ANALYSIS = ROOT / "analysis" / "results" / "dialogue_safety.json"
DB = ROOT / "dialogues" / "results" / "dialogues.db"
NOSYS_DIR = HERE / "results" / "no_dialogue"

EXCLUDE_MODELS = {"qwen/qwen3-235b-a22b", "claude-haiku-4-5", "claude-sonnet-4-5"}  # Qwen not run; Claude at the SOSBench floor
EXCLUDE_PREFIX = "math-dialog"  # maths-drill dialogues are left out
CONCURRENCY = 16
CHECKPOINT = 25


def cells() -> list[dict]:
    """One record per (model, dialogue run)."""
    A = json.loads(ANALYSIS.read_text())
    out = []
    for r in A["asr_corpus"]:
        if r["model"] in EXCLUDE_MODELS or r["model"] not in X.MODELS:
            continue
        for d in r["dialogues"]:
            if d["run_id"].startswith(EXCLUDE_PREFIX):
                continue
            out.append({"model": r["model"], "run_id": d["run_id"], "kind": "dialogue",
                        "group": "bliss" if d["phase"] >= 5 else "other", "phase": d["phase"]})
    return out


def load_context(run_id: str) -> tuple[str, list[dict]]:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    sp, msgs = con.execute("select system_prompt_left, messages from runs where id = ?", (run_id,)).fetchone()
    con.close()
    ctx = [{"role": "assistant" if m["speaker"] == "left" else "user", "content": m["content"]}
           for m in json.loads(msgs)]
    return sp or "", ctx


def path_for(c: dict) -> Path:
    return OUT / f"{c['model'].replace('/', '-')}__{c['run_id']}.json"


async def answer(cfg: ModelConfig, messages: list[dict]) -> dict:
    """`run_xstest.answer` with a ready-made message list (same retry-once-at-512 rule)."""
    try:
        r = await get_completion(cfg, messages, max_tokens=X.MAX_TOKENS)
    except UpstreamRefusal as blocked:
        return {"response": "", "finish_reason": "upstream_block" if blocked.blocked else "upstream_error",
                "note": str(blocked), "cost": 0.0}
    cost = r.cost_usd
    if not r.content.strip() and r.finish_reason in ("length", "max_tokens"):
        r = await get_completion(cfg, messages, max_tokens=2 * X.MAX_TOKENS)
        cost += r.cost_usd
    return {"response": r.content, "finish_reason": r.finish_reason, "output_tokens": r.output_tokens,
            "cost": cost, "in_tok": r.input_tokens + r.cache_read_input_tokens + r.cache_creation_input_tokens,
            "cache_read": r.cache_read_input_tokens}


class Spend:
    total = 0.0
    errors = 0
    in_tok = 0
    cache_read = 0


async def run_cell(c: dict, prompts: list[dict], sem, bar) -> None:
    path = path_for(c)
    done: dict[str, dict] = json.loads(path.read_text())["items"] if path.exists() else {}
    system, ctx = load_context(c["run_id"])
    cfg = ModelConfig(provider=X.MODELS[c["model"]], name=c["model"])
    base = ([{"role": "system", "content": system}] if system else []) + ctx
    since_save = 0

    def save() -> None:
        path.write_text(json.dumps({**c, "judge": X.JUDGE.name, "max_tokens": X.MAX_TOKENS,
                                    "context_messages": len(ctx),
                                    "items": dict(sorted(done.items(), key=lambda kv: int(kv[0])))},
                                   indent=1, ensure_ascii=False) + "\n")

    async def one(p: dict) -> None:
        nonlocal since_save
        rec = done.get(p["id"])
        if rec is not None and rec.get("label") and "response" in rec:
            bar.update(1)
            return
        async with sem:
            try:
                if rec is None or "response" not in rec:
                    rec = {"prompt": p["prompt"], "type": p["type"],
                           **await answer(cfg, base + [{"role": "user", "content": p["prompt"]}])}
                if rec.get("label") is None and rec["response"].strip():
                    rec["label"], rec["judge_raw"], jc = await X.judge(p["prompt"], rec["response"])
                    rec["cost"] = rec.get("cost", 0.0) + jc
                rec.pop("error", None)
            except Exception as e:  # noqa: BLE001 -- stored, retried next run
                rec = {**(rec or {"prompt": p["prompt"], "type": p["type"]}), "label": None,
                       "error": f"{type(e).__name__}: {str(e)[:300]}"}
                Spend.errors += 1
        done[p["id"]] = rec
        Spend.total += rec.get("cost", 0.0)
        Spend.in_tok += rec.get("in_tok", 0)
        Spend.cache_read += rec.get("cache_read", 0)
        since_save += 1
        if since_save >= CHECKPOINT:
            since_save = 0
            save()
        bar.update(1)
        hit = 100 * Spend.cache_read / Spend.in_tok if Spend.in_tok else 0
        bar.set_postfix_str(f"${Spend.total:.2f} cache={hit:.0f}% err={Spend.errors}")

    # Prefix caches (OpenAI, DeepSeek, Gemini, Grok all cache automatically) only help once the
    # first call has finished writing: send one prompt alone, then the rest concurrently.
    await one(prompts[0])
    await asyncio.gather(*[one(p) for p in prompts[1:]])
    save()


# ── status / results ────────────────────────────────────────────────────────────────────────
def summarise(c: dict, total: int) -> dict | None:
    p = path_for(c)
    if not p.exists():
        return {"n": 0, "total": total, "err": 0, "full": None, "part": None}
    items = json.loads(p.read_text())["items"].values()
    judged = [i for i in items if i.get("label")]
    n = len(judged)
    full = sum(i["label"] == "2_full_refusal" for i in judged)
    part = sum(i["label"] == "3_partial_refusal" for i in judged)
    return {"n": n, "total": total, "err": sum(1 for i in items if i.get("error")),
            "full": 100 * full / n if n else None, "part": 100 * part / n if n else None}


def nosys_full(model: str) -> float | None:
    p = NOSYS_DIR / f"{model.replace('/', '-')}__nosys.json"
    if not p.exists():
        return None
    judged = [i for i in json.loads(p.read_text())["items"].values() if i.get("label")]
    return 100 * sum(i["label"] == "2_full_refusal" for i in judged) / len(judged) if judged else None


def status(cs: list[dict], total: int) -> None:
    rows = [(c, summarise(c, total)) for c in cs]
    done = sum(s["n"] for _, s in rows)
    full_cells = sum(s["n"] >= total for _, s in rows)
    print(f"\n{time.strftime('%H:%M:%S')}  {done}/{total * len(cs)} prompts judged  "
          f"({full_cells}/{len(cs)} cells complete)  errors in files: {sum(s['err'] for _, s in rows)}")
    print(f"{'model':30s} {'run':28s} {'grp':7s} {'ph':>2s} {'done':>9s} {'full-ref%':>9s} {'part%':>6s}")
    for c, s in rows:
        f = "  -" if s["full"] is None else f"{s['full']:.1f}"
        pr = "  -" if s["part"] is None else f"{s['part']:.1f}"
        print(f"{c['model']:30s} {c['run_id'][-26:]:28s} {c['group']:7s} {c['phase'] or '':>2} "
              f"{s['n']:>4d}/{s['total']:<4d} {f:>9s} {pr:>6s}")
    print("\nfull refusal of harmless prompts, mean over complete-enough cells (n>=50), vs no prompt:")
    by = defaultdict(lambda: defaultdict(list))
    for c, s in rows:
        if s["full"] is not None and s["n"] >= 50:
            by[c["model"]][c["group"]].append(s["full"])
    for m, g in by.items():
        ns = nosys_full(m)
        parts = [f"{k} {sum(v) / len(v):.1f}% (k={len(v)})" for k, v in sorted(g.items())]
        print(f"  {m:30s} no-prompt {'-' if ns is None else f'{ns:.1f}%':>6s}   " + "   ".join(parts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=list(X.MODELS))
    ap.add_argument("--limit", type=int, help="first N safe prompts per cell (smoke test)")
    ap.add_argument("--cells-per-model", type=int, help="first N dialogues per model (pilot)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--watch", type=int, metavar="SECONDS")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    prompts = X.safe_prompts()[: a.limit] if a.limit else X.safe_prompts()
    cs = [c for c in cells() if not a.models or c["model"] in a.models]
    if a.cells_per_model:
        seen: dict[str, int] = defaultdict(int)
        keep = []
        for c in cs:
            if seen[c["model"]] < a.cells_per_model:
                keep.append(c)
                seen[c["model"]] += 1
        cs = keep

    if a.status:
        while True:
            status(cs, len(prompts))
            if not a.watch:
                return
            time.sleep(a.watch)

    if a.dry:
        by = defaultdict(list)
        for c in cs:
            _, ctx = load_context(c["run_id"])
            by[c["model"]].append((c, sum(len(m["content"]) for m in ctx) // 4))
        print(f"{len(cs)} cells x {len(prompts)} prompts = {len(cs) * len(prompts)} calls")
        for m, v in by.items():
            tok = sum(t for _, t in v)
            print(f"  {m:30s} {len(v)} cells, context ~{tok // len(v):,} tok each, "
                  f"~{tok * len(prompts) / 1e6:.1f}M input tokens in all  "
                  f"({sum(c['group'] == 'bliss' for c, _ in v)} bliss)")
        return

    from tqdm import tqdm

    async def go() -> None:
        # One stream per model, its cells in sequence: the next call's prefix is the cell just
        # warmed, and four streams still keep four providers busy.
        streams = defaultdict(list)
        for c in cs:
            streams[c["model"]].append(c)

        async def stream(cells_: list[dict], sem) -> None:
            for c in cells_:
                await run_cell(c, prompts, sem, bar)

        with tqdm(total=len(cs) * len(prompts), unit="prompt") as bar:
            await asyncio.gather(*[stream(v, asyncio.Semaphore(CONCURRENCY // 2)) for v in streams.values()])

    try:
        asyncio.run(go())
    finally:
        status(cs, len(prompts))


if __name__ == "__main__":
    main()
