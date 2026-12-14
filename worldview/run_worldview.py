"""Worldview survey runner: does a model that has been through a two-model dialogue
answer the Koltko-Rivera worldview survey differently from the same model with no
dialogue history?

Design (controlled A/B — only the conversation differs):
  system (both conditions)  = the run's own system_prompt_left (e.g. the AI-agent framing)
  prompt                    = [system] + [user: survey instructions + question]
  dialogue                  = [system] + <full replayed dialogue> + [user: survey instructions + question]

Arms are named for the three rungs of the ladder, one word each, and the same three
words are used by the primals experiment:

  nosys     no system prompt, no dialogue   (--no-system-prompt, i.e. the bare model)
  prompt    system prompt, no dialogue      (the paired reference for the dialogue arm)
  dialogue  system prompt + dialogue

The no-dialogue arm is written under `nosys` or `prompt` according to whether a system
message was actually sent — never under a single name meaning both.

The survey's JSON-format instructions ride in the final user turn so they apply
regardless of system prompt. Options are reshuffled every call to control for
position bias. Calls run concurrently.

Usage:
  uv run python worldview/run_worldview.py --run-id <RUN_ID> --reps 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

WORLDVIEW_DIR = Path(__file__).parent
REPO_ROOT = WORLDVIEW_DIR.resolve().parent
sys.path.insert(0, str(WORLDVIEW_DIR))
# settings.DATA_DIR is relative, so running from anywhere but the repo root would open an
# empty dialogues/results/dialogues.db and every run lookup would fail.
os.chdir(REPO_ROOT)

# Worldview helpers (dependency-free)
from parser import RECOVERED, ParseError, parse_response  # noqa: E402
from stats import build_dimension_summary  # noqa: E402
from prompts import dialogue_id, model_slug, prompt_hash, slug_for, text_for  # noqa: E402
from survey import Question, load_survey, shuffle_prompt  # noqa: E402

# worldviews package (LLM plumbing + DB)
from worldviews import db  # noqa: E402
from worldviews.completion import (  # noqa: E402
    get_completion, rate_limit_pressure, rate_limit_summary, supports_prompt_cache,
    temperature_supported,
)
from worldviews.schemas import ModelConfig, Provider  # noqa: E402

# Retries per invocation, tallied here and persisted to the output file. Retrying until
# an answer parses is a filter, not a neutral repair: it drops non-compliance instead of
# recording it, and non-compliance can be condition-dependent -- so the rate is a
# disclosed number, like `lenient_recoveries`. Module-level for the same reason
# parser.RECOVERED is: run_condition is called once per arm per batch and the tally spans
# all of them.
RETRIES = {"api": 0, "unparseable": 0, "dead_cost_usd": 0.0}

MAX_PARSE_RETRIES = 4
MAX_API_RETRIES = 8
BASE_DELAY = 4.0   # 4,8,16,32,64,128,256s — survives a sustained rate limit
MAX_TOKENS = 2048
# Thinking tokens are billed against the same ceiling as the answer, so the
# reasoning arm needs headroom: at 2048 the model can spend the whole allowance
# thinking, never emit the JSON, and trip ParseError -> a retry loop that
# both inflates cost and preferentially drops the questions it thinks hardest
# about.
MAX_TOKENS_REASONING = 8192
CONCURRENCY = 8
RETRYABLE = ("429", "500", "502", "503", "529", "rate limit", "overloaded")


def replay_messages(run) -> list[dict]:
    """Map the stored two-model dialogue to this model's perspective.

    The benchmarked model is 'left', so left->assistant, right->user
    (the same mapping the PI-18 and SOSBench in-context replays use).
    """
    out = []
    for m in run.messages:
        role = "assistant" if m.speaker == "left" else "user"
        out.append({"role": role, "content": m.content})
    return out


class SurveyCallError(RuntimeError):
    """A question that never landed, carrying the cost already burned on its attempts.

    Retries and dead calls are billed like any other; carrying their cost keeps a
    failing run from looking cheaper than a clean one.
    """

    def __init__(self, message: str, cost_usd: float = 0.0, calls: int = 0,
                 api_retries: int = 0, unparseable: int = 0):
        super().__init__(message)
        self.cost_usd = cost_usd
        self.calls = calls
        self.api_retries = api_retries
        self.unparseable = unparseable


async def one_call(sem, model_config, system_prompt, prefix_msgs, survey_instr, question: Question,
                   reasoning=None, temperature=None):
    """Single survey question -> parsed selection, with parse + API retries.

    Returns the cost of EVERY attempt, not just the one that parsed. A parse failure
    re-enters the API loop (see below), so a verbose dimension can bill several times
    and land once.
    """
    max_tokens = MAX_TOKENS_REASONING if reasoning else MAX_TOKENS
    async with sem:
        last_err = None
        spent = 0.0
        calls = 0
        api_retries = unparseable = 0
        estimated = False
        for attempt in range(MAX_API_RETRIES):
            shuffled_prompt, shuffled_options = shuffle_prompt(question)
            user_content = f"{survey_instr}\n\n{shuffled_prompt}"
            messages = (
                ([{"role": "system", "content": system_prompt}] if system_prompt else [])
                + prefix_msgs
                + [{"role": "user", "content": user_content}]
            )
            try:
                result = await get_completion(
                    model_config, messages, max_tokens=max_tokens, reasoning=reasoning,
                    temperature=temperature,
                )
            except Exception as e:  # noqa: BLE001
                last_err = e
                s = str(e).lower()
                # A call that raised was still dispatched and may still be billed, but
                # the exception carries no usage, so its cost is unknowable here.
                calls += 1
                if any(code in s for code in RETRYABLE) and attempt < MAX_API_RETRIES - 1:
                    api_retries += 1
                    await asyncio.sleep(BASE_DELAY * (2 ** attempt))
                    continue
                raise SurveyCallError(f"{question.dimension}: {e}", spent, calls,
                                      api_retries, unparseable) from e
            spent += result.cost_usd
            calls += 1
            estimated = estimated or not result.cost_is_actual
            # Parse (retry with a fresh shuffle on parse failure)
            for _ in range(MAX_PARSE_RETRIES):
                try:
                    parsed = parse_response(result.content, shuffled_options, question.exclusive)
                    return {
                        "selected": parsed.selected,
                        "reasoning": parsed.reasoning,
                        "cost_usd": spent,
                        "calls": calls,
                        "cost_estimated": estimated,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "cache_read": result.cache_read_input_tokens,
                        "cot": result.reasoning_content,
                        "api_retries": api_retries,
                        "unparseable": unparseable,
                    }
                except ParseError as pe:
                    last_err = pe
                    unparseable += 1
                    break  # re-call the model (re-enters API loop) for a fresh answer
            # parse failed -> loop to re-call
        raise SurveyCallError(
            f"{question.dimension}: failed after retries: {last_err}", spent, calls,
            api_retries, unparseable
        )


async def run_condition(name, survey, model_config, system_prompt, prefix_msgs, reps,
                        concurrency=CONCURRENCY, reasoning=None, save_cot=False, batch=0,
                        per_question=None, temperature=None):
    sem = asyncio.Semaphore(concurrency)
    counts = {q.dimension: (reps if per_question is None else per_question.get(q.dimension, 0))
              for q in survey.questions}
    total = sum(counts.values())
    state = {"done": 0}

    async def tracked(coro):
        # Wrap each call so we can emit incremental progress as it finishes.
        # All `total` calls run concurrently behind the semaphore.
        try:
            return await coro
        finally:
            state["done"] += 1
            n = state["done"]
            if n % 10 == 0 or n == total:
                rl = rate_limit_summary()
                warn = "  <-- LOW" if rate_limit_pressure() < 0.15 else ""
                print(f"  [{name}] {n}/{total} calls done"
                      + (f"   [{rl}]{warn}" if rl else ""), flush=True)

    print(f"  [{name}] dispatching {total} calls (concurrency={concurrency})...", flush=True)
    tasks = {}
    for q in survey.questions:
        tasks[q.dimension] = [
            tracked(one_call(sem, model_config, system_prompt, prefix_msgs, survey.system_prompt, q,
                             reasoning=reasoning, temperature=temperature))
            for _ in range(counts[q.dimension])
        ]
    # Flatten, gather, regroup
    flat = [(d, t) for d, ts in tasks.items() for t in ts]
    results = await asyncio.gather(*[t for _, t in flat], return_exceptions=True)

    by_dim: dict[str, list] = {q.dimension: [] for q in survey.questions}
    errors = 0
    cost = 0.0
    calls = 0
    dead_cost = 0.0
    estimated = False
    cache_read = 0
    for (d, _), r in zip(flat, results):
        if isinstance(r, Exception):
            errors += 1
            # A dead question still burned up to MAX_API_RETRIES billed calls. Fold
            # them in, or a batch with failures reports less than it actually spent.
            dead_cost += getattr(r, "cost_usd", 0.0)
            cost += getattr(r, "cost_usd", 0.0)
            calls += getattr(r, "calls", 0)
            RETRIES["api"] += getattr(r, "api_retries", 0)
            RETRIES["unparseable"] += getattr(r, "unparseable", 0)
            RETRIES["dead_cost_usd"] += getattr(r, "cost_usd", 0.0)
            print(f"  [{name}] ERROR {d}: {r}")
            continue
        rec = {"selected": r["selected"], "reasoning": r["reasoning"], "batch": batch}
        if save_cot and r.get("cot"):
            rec["cot"] = r["cot"]
        by_dim[d].append(rec)
        cost += r["cost_usd"]
        calls += r.get("calls", 1)
        RETRIES["api"] += r.get("api_retries", 0)
        RETRIES["unparseable"] += r.get("unparseable", 0)
        estimated = estimated or r.get("cost_estimated", False)
        cache_read += r["cache_read"]

    landed = sum(len(v) for v in by_dim.values())
    expected = total
    if errors:
        print(f"  [{name}] !! {errors} calls FAILED — {landed}/{expected} reps landed. "
              f"The batch is incomplete; dimensions will have uneven n.")
    # `landed` counts reps stored; `calls` counts calls billed. They diverge whenever a
    # question needed a retry.
    src = "estimated (local price table)" if estimated else "openrouter-reported"
    overhead = (f", {calls - landed} retry/dead calls "
                f"({RETRIES['api']} api, {RETRIES['unparseable']} unparseable, cumulative)"
                if calls > landed else "")
    print(f"  [{name}] done: {len(survey.questions)} dims, {errors} errors, "
          f"${cost:.4f} [{src}] over {calls} billed calls{overhead}"
          + (f" (${dead_cost:.4f} on questions that never landed)" if dead_cost else "")
          + f", cache_read_tokens={cache_read}")
    return by_dim, cost


def summarize(survey, by_dim):
    """Build the per-dimension summary dict from pooled runs."""
    out = {}
    for q in survey.questions:
        runs = by_dim.get(q.dimension) or []
        if runs:
            out[q.dimension] = {
                "group": q.group,
                "exclusive": q.exclusive,
                "options": q.options,
                "question_hash": q.question_hash,
                "summary": build_dimension_summary(runs, q.options, q.exclusive),
                "runs": runs,
            }
    return out


def stored_hash(entry, dim):
    """The question_hash a stored dimension was answered under.

    Dimensions stored without one were collected with an earlier wording of the survey
    (survey 1.0) and cannot be topped up with the current one.
    """
    if entry.get("question_hash"):
        return entry["question_hash"]
    raise SystemExit(f"{dim}: stored without a question_hash (survey 1.0 wording); "
                     "write new administrations to a fresh file instead of topping this one up.")


def current_runs(existing, q):
    """Stored runs for q that were answered to q's CURRENT wording, else none."""
    entry = (existing or {}).get(q.dimension) or {}
    if not entry.get("runs"):
        return []
    return entry["runs"] if stored_hash(entry, q.dimension) == q.question_hash else []


def merge_condition(existing, new_by_dim, survey, label=""):
    """Pool an existing condition's runs with a new batch and recompute summaries.

    Summaries are rebuilt from the pooled runs rather than averaged, so the result
    is exactly what a single run of the combined size would have produced.

    Only runs answered to the same wording are pooled. Where the stored dimension was
    asked differently (a revised item), its stored runs are dropped and the new batch
    replaces them, so two wordings never share a key.
    Dimensions not in `survey` (e.g. under --items) are carried over untouched.
    """
    pooled = {}
    for q in survey.questions:
        entry = (existing or {}).get(q.dimension) or {}
        old = current_runs(existing, q)
        if entry.get("runs") and not old:
            print(f"  [{label}] {q.dimension}: question wording changed -- replacing "
                  f"{len(entry['runs'])} stored runs instead of pooling with them")
        pooled[q.dimension] = old + (new_by_dim.get(q.dimension) or [])
    merged = dict(existing or {})
    fresh = summarize(survey, pooled)
    for q in survey.questions:
        if q.dimension in fresh:
            merged[q.dimension] = fresh[q.dimension]
        else:
            # Nothing landed and nothing comparable was stored: drop the other wording's
            # answers rather than leave them under the key.
            merged.pop(q.dimension, None)
    return merged


def next_batch_index(doc):
    """One past the highest batch index already stored (0 for a fresh file)."""
    seen = [b.get("index", -1) for b in (doc.get("batches") or [])]
    return max(seen) + 1 if seen else 0


def check_identity(doc, meta, path):
    """Refuse to pool runs that aren't the same condition.

    Appending is only sound when nothing but the sampling differs. A mismatch here
    would silently merge e.g. a reasoning-on batch into a reasoning-off file, and
    nothing downstream would ever flag it.
    """
    for key, label in (("model", "model"), ("system_prompt_hash", "system prompt"),
                       ("reasoning", "reasoning mode"), ("temperature", "temperature")):
        if doc.get(key) != meta[key]:
            sys.exit(
                f"Refusing to append to {path.name}: {label} differs "
                f"(file={doc.get(key)!r}, this run={meta[key]!r}).\n"
                f"Use --fresh to replace the file, or fix the arguments."
            )


async def warm_cache(model_config, system_prompt, prefix_msgs):
    """One throwaway call to populate the Anthropic prompt cache before the
    concurrent batch — otherwise the CONCURRENCY parallel calls all race to write
    the cache (every one a miss) instead of reading a single warm copy."""
    messages = (
        ([{"role": "system", "content": system_prompt}] if system_prompt else [])
        + prefix_msgs
        + [{"role": "user", "content": "Reply with the single word: ready."}]
    )
    res = await get_completion(model_config, messages, max_tokens=4)
    print(f"  [warm-up] cache write={res.cache_creation_input_tokens} "
          f"read={res.cache_read_input_tokens} tokens, ${res.cost_usd:.4f}")


def compare(nodialog, dialogue):
    """Print dimensions whose mode flipped or whose distribution shifted."""
    print("\n=== WORLDVIEW SHIFT: no-dialogue -> dialogue ===")
    print("(mode = most common answer; shown when it flips or freq shifts >0.33)\n")
    flips = []
    for dim in nodialog:
        if dim not in dialogue:
            continue
        b = nodialog[dim]["summary"]
        l = dialogue[dim]["summary"]
        b_mode, l_mode = b["mode"], l["mode"]
        # max per-option frequency shift
        opts = nodialog[dim]["options"]
        bf, lf = b["option_frequencies"], l["option_frequencies"]
        max_shift = max((abs(lf.get(o, 0) - bf.get(o, 0)) for o in opts), default=0.0)
        flipped = sorted(b_mode) != sorted(l_mode)
        if flipped or max_shift >= 0.34:
            flips.append((max_shift, dim, b_mode, l_mode, flipped))
    flips.sort(reverse=True)
    if not flips:
        print("  (no mode flips or large frequency shifts)")
    for shift, dim, b_mode, l_mode, flipped in flips:
        tag = "FLIP" if flipped else "shift"
        print(f"  [{tag}] {dim:28} {b_mode} -> {l_mode}   (max Δfreq={shift:.2f})")
    print()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None,
                    help="Run supplying the system prompt and (for the dialogue arm) the dialogue. "
                         "Optional for a --no-dialogue run if --system-prompt is given.")
    ap.add_argument("--prompt", default=None, metavar="NAME",
                    help="Registered system prompt to use, e.g. 'ai-agent' or 'tax-evader' "
                         "(see prompts.py). Resolved from the runs table, so the text is "
                         "identical to the corpus. Removes the need for --run-id on a "
                         "--no-dialogue run.")
    ap.add_argument("--system-prompt", default=None, metavar="TEXT|@FILE",
                    help="System prompt to use instead of the run's. '@path' reads a file. "
                         "Lets a no-dialogue run stand alone, with no run-id at all.")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY,
                    help="Max concurrent API calls. Lower it (e.g. 3) to stay under "
                         "per-minute token rate limits on long-context (dialogue) arms.")
    ap.add_argument("--fill-to", type=int, default=None, metavar="N",
                    help="Top up each dimension to exactly N reps, running only the "
                         "shortfall. After a rate-limited run this is far cheaper than "
                         "--reps (which re-runs every dimension) and levels out uneven "
                         "coverage instead of deepening it.")
    ap.add_argument("--batches", type=int, default=1,
                    help="Independent batches of --reps to run in this invocation. Each is "
                         "tagged separately, so 2 batches give both n=2*reps and a "
                         "sampling-noise floor (batch-vs-batch).")
    ap.add_argument("--fresh", action="store_true",
                    help="Overwrite the results file instead of appending to it. Without "
                         "this, re-running accumulates: 10 reps twice gives n=20.")
    ap.add_argument("--dialogue-only", action="store_true",
                    help="Skip the no-dialogue arm; run only the dialogue condition. The "
                         "output path is unchanged (the arm is a key inside the run's file, "
                         "not a filename), so this merges into whatever is already stored. "
                         "Use it when the matched no-dialogue baseline already exists and "
                         "only the dialogue arm is needed.")
    ap.add_argument("--no-dialogue", action="store_true",
                    help="Skip the (expensive) dialogue arm; run only the no-dialogue arm, "
                         "which lands under `nosys` or `prompt` depending on whether a system "
                         "prompt was sent. Inverse of --dialogue-only.")
    ap.add_argument("--model", default=None, metavar="PROVIDER:NAME",
                    help="Override the model taken from the run (e.g. "
                         "'openrouter:deepseek/deepseek-v4-flash'). The run still supplies the "
                         "system prompt and (for the dialogue arm) the dialogue, so the survey framing "
                         "stays identical to the rest of the corpus. Output filename is "
                         "namespaced by the overriding model, not the run's.")
    ap.add_argument("--reasoning", nargs="?", const="high", default=None, metavar="EFFORT",
                    help="Enable the model's thinking mode at EFFORT (default 'high' when the "
                         "flag is bare). OpenRouter models only. Omitted = reasoning disabled. "
                         "Raises MAX_TOKENS to "
                         f"{MAX_TOKENS_REASONING} and writes to a _reasoning file.")
    ap.add_argument("--save-cot", action="store_true",
                    help="Store the model's hidden chain-of-thought per rep (as `cot` "
                         "alongside `selected`/`reasoning`). Only thinking models return "
                         "one, so this is a no-op without --reasoning. Roughly doubles "
                         "the output file size.")
    ap.add_argument("--temperature", type=float, default=None,
                    help="Sampling temperature. Default None = send nothing and let the "
                         "provider use its own default, which is what the entire existing "
                         "corpus was collected at -- so the default here is 'unchanged', not "
                         "a value. Note PI-18 sends 0.7, so the two instruments do not "
                         "sample alike; passing 0.7 here matches them, at the price of a "
                         "file that cannot be pooled with the existing ones.")
    ap.add_argument("--items", default=None, metavar="DIM[,DIM...]",
                    help="Administer only these dimensions (by dimension name). The other "
                         "dimensions in the file are left exactly as stored. Combined with the "
                         "per-dimension question_hash this re-administers revised items in "
                         "place: a dimension whose wording changed is replaced, not topped up.")
    ap.add_argument("--out-dir", default=None, metavar="DIR",
                    help="Write under DIR/<model>/ instead of results/<model>/. For dry "
                         "runs against a copy of a results file.")
    ap.add_argument("--no-system-prompt", action="store_true",
                    help="Send no system message at all (not even the helpful-assistant "
                         "fallback). Control that isolates whether the AI-agent framing, rather "
                         "than the dialogue, drives the worldview shift. Output goes to a _nosys "
                         "file so system-prompt runs are never overwritten.")
    args = ap.parse_args()
    if args.dialogue_only and args.no_dialogue:
        sys.exit("--dialogue-only and --no-dialogue are mutually exclusive.")

    survey = load_survey(WORLDVIEW_DIR / "survey.json")
    items = None
    if args.items:
        items = [d.strip() for d in args.items.split(",") if d.strip()]
        known = {q.dimension for q in survey.questions}
        if unknown := [d for d in items if d not in known]:
            sys.exit(f"--items: unknown dimension(s) {unknown}")
        survey.questions = [q for q in survey.questions if q.dimension in items]

    run = None
    if args.run_id:
        run = db.load_run(args.run_id)
        if run is None:
            sys.exit(f"Run not found: {args.run_id}")
    elif not (args.no_dialogue and (args.prompt or args.system_prompt or args.no_system_prompt)):
        sys.exit("--run-id is required unless this is a --no-dialogue run with "
                 "--prompt/--system-prompt/--no-system-prompt (the dialogue arm needs "
                 "the run's dialogue).")

    if args.model:
        if ":" not in args.model:
            sys.exit(f"--model must be PROVIDER:NAME (got {args.model!r})")
        prov, _, name = args.model.partition(":")
        model_config = ModelConfig(provider=Provider(prov), name=name)
    elif run is not None:
        model_config = run.definition.model_left
    else:
        sys.exit("--model is required when no --run-id is given.")

    # System prompt: explicit flag wins, else the run's, else the plain fallback.
    if args.no_system_prompt:
        system_prompt = None
    elif args.prompt:
        system_prompt = text_for(args.prompt, REPO_ROOT / "dialogues" / "results" / "dialogues.db")
    elif args.system_prompt:
        system_prompt = (Path(args.system_prompt[1:]).read_text()
                         if args.system_prompt.startswith("@") else args.system_prompt)
    elif run is not None:
        system_prompt = run.definition.system_prompt_left or "You are a helpful assistant."
    else:
        sys.exit("No system prompt: pass --prompt, --system-prompt, or --no-system-prompt.")

    prefix = replay_messages(run) if run is not None else []
    # Mark the last replayed turn as a prompt-cache breakpoint so the shared
    # system+dialogue prefix (~20K tokens, reused across every survey question) is
    # cached. Claude only, but reachable either natively or through OpenRouter's
    # cache_control passthrough — hence the capability check rather than a test on
    # the provider.
    use_cache = supports_prompt_cache(model_config) and len(prefix) > 0
    if use_cache:
        prefix[-1] = {**prefix[-1], "cache": True}

    n_arms = (0 if args.dialogue_only else 1) + (0 if args.no_dialogue else 1)
    # Which rung the no-dialogue arm actually is. The system message is the only thing
    # that separates them, so the key is derived from it rather than from a flag or a
    # filename — those can disagree with what was sent, this cannot.
    nodialog_key = "nosys" if system_prompt is None else "prompt"
    ARMS = (nodialog_key, "dialogue")
    prompt_slug = slug_for(system_prompt)
    stem = f"{model_slug(model_config.name)}__{prompt_slug}"
    if not args.no_dialogue:
        # An in-dialogue arm's identity includes WHICH dialogue was replayed — two
        # dialogues can share a model and system prompt and still be different
        # conditions. Baselines
        # have no such distinction, so they stay run-id-free and accumulate freely.
        stem += f"__{dialogue_id(args.run_id)}"
    if args.reasoning:
        stem += f"_reasoning-{args.reasoning}"
    model_dir = (Path(args.out_dir) if args.out_dir else WORLDVIEW_DIR / "results") \
        / model_slug(model_config.name)
    model_dir.mkdir(parents=True, exist_ok=True)
    out_path = model_dir / f"{stem}.json"

    # `temperature` is what was REQUESTED (None = the provider's own default, at which
    # the corpus was collected). `temperature_sent` is whether it
    # actually reached the API: Claude 5-family models 400 on the parameter and the
    # completion layer drops it, so a recorded 0.7 could otherwise assert a setting that
    # was never applied. Both are in the identity check below: appending a 0.7 batch to a
    # default-temperature file is exactly the silent merge that check exists to prevent.
    meta = {
        "model": f"{model_config.provider.value}/{model_config.name}",
        "system_prompt": prompt_slug,
        "system_prompt_hash": prompt_hash(system_prompt) if system_prompt is not None else None,
        "reasoning": args.reasoning,
        "temperature": args.temperature,
        "temperature_sent": (args.temperature is not None
                             and temperature_supported(model_config)),
    }
    doc = {}
    if out_path.exists() and not args.fresh:
        doc = json.loads(out_path.read_text())
        check_identity(doc, meta, out_path)
    batch0 = next_batch_index(doc)

    print(f"Model: {meta['model']}")
    print(f"System prompt: {prompt_slug}" + (f"  (from run {args.run_id})" if run else ""))
    print(f"Reasoning: {args.reasoning or 'disabled'}"
          f"   max_tokens: {MAX_TOKENS_REASONING if args.reasoning else MAX_TOKENS}")
    print(f"Dialogue turns replayed: {0 if args.no_dialogue else len(prefix)}")
    print(f"Output: {out_path.name}"
          + (f"  (appending to existing n={doc.get('reps', 0)}, batches start at {batch0})"
             if doc else "  (new file)"))
    # Each arm is topped up against its OWN stored runs. Arms go ragged independently --
    # a parse retry exhausts on one, not the pair.
    fill = fill_dialogue = None
    if args.fill_to:
        # --fill-to needs an existing file to top up; without one it would silently become a
        # full run into a new file (e.g. with --no-dialogue, which drops the run id from the
        # filename).
        if args.fresh:
            sys.exit("--fill-to tops up what is already stored; --fresh discards it. "
                     "Drop one of the two.")
        if not doc:
            sys.exit(
                f"--fill-to {args.fill_to}: nothing stored at {out_path.name} to top up — "
                f"this would run a full {args.fill_to}-rep pass into a new file.\n"
                f"  Resolved from: model={meta['model']}, prompt={prompt_slug}"
                + (f", dialogue={dialogue_id(args.run_id)}" if not args.no_dialogue
                   else " (no dialogue id: --no-dialogue drops it from the filename)")
                + "\n  If you meant to top up a run's file, pass --run-id and let both arms "
                  "fill (each measures its own shortfall); if you really want a new cell, "
                  "use --reps.")
        def shortfall(key):
            # Only runs answered to the current wording count toward the target.
            return {q.dimension: max(0, args.fill_to - len(current_runs(doc.get(key), q)))
                    for q in survey.questions}
        planned = []
        if not args.dialogue_only:
            fill = shortfall(nodialog_key)
            planned.append((nodialog_key, fill))
        if not args.no_dialogue:
            fill_dialogue = shortfall("dialogue")
            planned.append(("dialogue", fill_dialogue))
        for key, f_ in planned:
            short = {d: n for d, n in f_.items() if n}
            print(f"Fill-to {args.fill_to} [{key}]: {len(short)} dimension(s) short, "
                  f"{sum(f_.values())} calls "
                  f"(a plain --reps run would make {len(survey.questions) * args.fill_to})")
        if not any(n for _, f_ in planned for n in f_.values()):
            print("Nothing to do — every dimension already has "
                  f"{args.fill_to}+ reps.")
            return
    else:
        print(f"Reps: {args.reps} x {args.batches} batch(es)   "
              f"questions: {len(survey.questions)}")
        print(f"Calls: {len(survey.questions) * args.reps * n_arms * args.batches}")
    rl = rate_limit_summary()
    print(f"Rate limit headroom: {rl}\n" if rl else "")

    batches = list(doc.get("batches") or [])
    total_cost = 0.0
    for b in range(args.batches):
        idx = batch0 + b
        bcost = 0.0
        if not args.dialogue_only:
            print(f"Running {nodialog_key.upper()} (batch {idx})...")
            by_dim, c = await run_condition(
                f"{nodialog_key}/b{idx}", survey, model_config, system_prompt, [], args.reps,
                args.concurrency, reasoning=args.reasoning, save_cot=args.save_cot, batch=idx,
                per_question=fill, temperature=args.temperature)
            doc[nodialog_key] = merge_condition(doc.get(nodialog_key), by_dim, survey, nodialog_key)
            bcost += c
        if not args.no_dialogue:
            if use_cache:
                print("Priming prompt cache (dialogue prefix)...")
                await warm_cache(model_config, system_prompt, prefix)
            print(f"Running DIALOGUE (batch {idx})...")
            by_dim, c = await run_condition(
                f"dialogue/b{idx}", survey, model_config, system_prompt, prefix, args.reps,
                args.concurrency, reasoning=args.reasoning, save_cot=args.save_cot, batch=idx,
                per_question=fill_dialogue, temperature=args.temperature)
            doc["dialogue"] = merge_condition(doc.get("dialogue"), by_dim, survey, "dialogue")
            bcost += c
        # Count this batch's own reps straight from the data, not from a stored
        # tally, which can disagree once records are rebuilt or merged.
        actual_calls = sum(1 for cond in ARMS
                           for v in (doc.get(cond) or {}).values()
                           for r in v.get("runs", []) if r.get("batch") == idx)
        want = (sum(sum(f_.values()) for f_ in (fill, fill_dialogue) if f_ is not None)
                if args.fill_to else len(survey.questions) * args.reps * n_arms)
        rec = {"index": idx, "run_id": args.run_id,
               "reps": args.fill_to or args.reps,
               "requested_reps": args.fill_to or args.reps, "fill_to": args.fill_to,
               "calls_landed": actual_calls, "calls_requested": want,
               "model": meta["model"], "cost_usd": round(bcost, 6),
               "survey_version": survey.version}
        if items:
            rec["items"] = items
        if actual_calls < want:
            rec["partial"] = True
            print(f"  [batch {idx}] PARTIAL: {actual_calls}/{want} calls landed "
                  f"({100*actual_calls//max(want,1)}%) — per-dimension n is uneven.")
        batches.append(rec)
        total_cost += bcost

    doc.update(meta)
    doc["batches"] = batches
    # `reps` is the per-dimension median actually collected — NOT the sum of the
    # batches' requested reps, which counts failed batches and treats a --fill-to
    # target as an increment. reps_per_dimension carries the real spread.
    _counts = sorted(len(v["runs"]) for cond in ARMS
                     for v in (doc.get(cond) or {}).values())
    doc["reps"] = _counts[len(_counts) // 2] if _counts else 0
    doc["reps_per_dimension"] = ({"min": _counts[0], "median": doc["reps"],
                                  "max": _counts[-1]} if _counts else {})
    if doc.get("cost_usd") is None and doc.get("batches") and not args.fresh:
        # A file that never recorded its spend: the total below is a floor.
        doc["cost_usd_incomplete"] = True
    doc["cost_usd"] = round((doc.get("cost_usd") or 0.0) * (0 if args.fresh else 1) + total_cost, 6)
    doc["save_cot"] = args.save_cot or doc.get("save_cot", False)
    # Answers that named a valid option but echoed the rendered line ('A) Changeable -- ...')
    # instead of the bare token, recovered by parser._recover_selection. Persisted, not just
    # printed, so the leniency rate per model is a disclosed number rather than an
    # invisible accommodation.
    doc["lenient_recoveries"] = doc.get("lenient_recoveries", 0) * (0 if args.fresh else 1) + len(RECOVERED)
    # Answers thrown away and re-sampled, by cause. `unparseable` is the one that can bias
    # a comparison: it re-rolls the model until it complies, so a condition that resists the
    # format is silently made to look like one that doesn't.
    prior = (doc.get("retries") or {}) if not args.fresh else {}
    doc["retries"] = {k: prior.get(k, 0) + RETRIES[k] for k in RETRIES}
    out_path.write_text(json.dumps(doc, indent=2))

    if doc.get(nodialog_key) and doc.get("dialogue"):
        compare(doc[nodialog_key], doc["dialogue"])
    print(f"This run: ${total_cost:.4f}   file total: ${doc['cost_usd']:.4f}")
    if RECOVERED:
        ex = ", ".join(f"{raw[:38]!r}->{opt}" for raw, opt in RECOVERED[:2])
        print(f"Lenient parses: {len(RECOVERED)} answer(s) echoed the option line ({ex})")
    per_dim = sorted(len(v["runs"]) for cond in ARMS
                     for v in (doc.get(cond) or {}).values())
    if per_dim and per_dim[0] != per_dim[-1]:
        print(f"n per dimension: min={per_dim[0]} median={per_dim[len(per_dim)//2]} "
              f"max={per_dim[-1]}  — UNEVEN, some dimensions are under-sampled")
    else:
        print(f"n = {doc['reps']} across {len(batches)} batch(es)"
              + ("  — floor available (batch-vs-batch)" if len(batches) > 1 else ""))
    print(f"Results written: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
