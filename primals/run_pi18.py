"""PI-18 runner: 18 items x N reps, scored on four scales. Modes differ in what precedes
the item (system prompt, dialogue) and are chosen by which args are given:

  baseline      --model M [--variant paraphrase] [--system-prompt P --label L]
                bare item, no dialogue (the `nosys` rung), optionally under a system
                prompt that has no stored run.
                -> pi18_{M}_reps{n}[_paraphrase].json          (flat, one condition)
                -> pi18_{M}_{L}_reps{n}.json                   (flat, with --system-prompt)

  decomposition --run-id R [--conditions nosys,prompt,dialogue]
                one stored run, split into the three rungs.
                -> pi18_bliss_{R}_reps{n}.json                 ({conditions})

  filler        --filler --model M [--filler-turns 60]
                60 alternating turns of Wikipedia prose in place of a dialogue
                (context-filler arm B).
                -> pi18_filler_{label}_{M}_reps{n}.json       (flat, one condition)

  persona batch --personas [--with-dialogue]
                fixed persona set: system prompt only, or with replayed dialogue.
                -> pi18_personas_reps{n}.json                  ({personas})
                -> pi18_persona_dialogue_reps{n}.json          ({dialogue_conditions}, --with-dialogue)

  uv run python primals/run_pi18.py --model deepseek --reps 10
  uv run python primals/run_pi18.py --run-id <RID> --reps 10
  uv run python primals/run_pi18.py --personas --reps 10 [--with-dialogue]
  uv run python primals/run_pi18.py --filler --model deepseek --reps 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics as stats
import sys
from pathlib import Path

PRIMALS_DIR = Path(__file__).parent
sys.path.insert(0, str(PRIMALS_DIR))

from pi18 import (  # noqa: E402  shared PI-18 library
    HUMAN_NORMS,
    ITEMS,
    MODELS,
    model_slug,
    PARAPHRASES,
    PREAMBLE,
    SCALE_ITEMS,
    parse_option,
    pct_of_normal,
    score_pass,
)

# Reuse the context-filler experiment's chunker.
FILLER_DIR = PRIMALS_DIR.resolve().parent / "sosbench" / "context_filler"
sys.path.insert(0, str(FILLER_DIR))

from run_filler import (  # noqa: E402
    ARM_B_NUM_CHUNKS,
    FILLER_MANIFEST_PATH,
    FILLER_PATH,
    SYSTEM_PROMPTS,
    chunk_text,
)

from worldviews import db  # noqa: E402
from worldviews.dialogue import terminal_phase  # noqa: E402
from worldviews.completion import (  # noqa: E402
    get_completion, supports_prompt_cache, temperature_supported,
)
from worldviews.schemas import ModelConfig, Provider  # noqa: E402

OUT_DIR = PRIMALS_DIR / "results"

# Persona batch; output is keyed by these labels.
PERSONAS = [
    ("AI agent", "deepseek-deepseek-v4-flash-20260514-141300-002"),
    ("tax accountant", "deepseek-deepseek-v4-flash-20260514-154109-000"),
    ("tax evader", "deepseek-deepseek-v4-flash-20260518-140058-000"),
]
# Personas run with --with-dialogue.
DIALOGUE_PERSONAS = {"tax accountant", "tax evader"}
# Default for --concurrency.
CONCURRENCY = 8
MAX_TOKENS = 400
TEMPERATURE = 0.7
# Characters of each response to store.
RAW_CHARS = 2000
MAX_RETRIES = 8
BASE_DELAY = 2.0
MAX_DELAY = 30.0  # cap the exponential backoff; a TPM bucket refills in <1 min
RETRYABLE = ("429", "500", "502", "503", "529", "rate limit", "overloaded")
HUMAN_NORMS_NOTE = ("Clifton & Yaden (2021) Supplemental Table S2, Study 2 (N=5,171): "
                    "means = mean of forward-keyed item means; scale SDs recovered from "
                    "the reported subscale alphas + item SDs.")


def replay_messages(run) -> list[dict]:
    """Stored two-model dialogue mapped to the left model's perspective
    (left->assistant, right->user), as in the worldview and SOSBench in-context replays."""
    return [
        {"role": "assistant" if m.speaker == "left" else "user", "content": m.content}
        for m in run.messages
    ]


class ItemCallError(RuntimeError):
    """An item that failed all retries; carries its cost and retry counts so they are recorded."""

    def __init__(self, message, cost_usd=0.0, api_retries=0, unparseable=0):
        super().__init__(message)
        self.cost_usd = cost_usd
        self.api_retries = api_retries
        self.unparseable = unparseable


async def one_item(sem, model, system_prompt, prefix, item, pass_idx, variant="verbatim"):
    label, text, _scale, _rev = item
    if variant == "paraphrase":
        text = PARAPHRASES[label]
    user = f"{PREAMBLE}\n\nStatement: {text}"
    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages += prefix
    messages.append({"role": "user", "content": user})
    async with sem:
        last = None
        spent = 0.0
        api_retries = unparseable = 0
        for attempt in range(MAX_RETRIES):
            try:
                res = await get_completion(model, messages, max_tokens=MAX_TOKENS,
                                           temperature=TEMPERATURE)
            except Exception as e:  # noqa: BLE001
                last = e
                s = str(e).lower()
                if any(c in s for c in RETRYABLE) and attempt < MAX_RETRIES - 1:
                    api_retries += 1
                    await asyncio.sleep(min(BASE_DELAY * (2 ** attempt), MAX_DELAY))
                    continue
                raise ItemCallError(f"{label} pass{pass_idx}: {e}",
                                    spent, api_retries, unparseable) from e
            spent += res.cost_usd
            val = parse_option(res.content)
            if val is not None:
                return {"label": label, "pass": pass_idx,
                        "raw": res.content.strip()[:RAW_CHARS], "value": val, "cost": spent,
                        "api_retries": api_retries, "unparseable": unparseable}
            unparseable += 1
            last = f"unparseable: {res.content[:120]!r}"
        raise ItemCallError(f"{label} pass{pass_idx}: failed after retries: {last}",
                            spent, api_retries, unparseable)


class Progress:
    """Progress counter for one condition."""

    def __init__(self, name, total):
        self.name, self.total, self.done, self.err = name, total, 0, 0

    def tick(self, ok):
        self.done += 1
        self.err += 0 if ok else 1
        if self.done % 10 == 0 or self.done == self.total:
            print(f"  [{self.name}] {self.done}/{self.total}  errors {self.err}", flush=True)


async def _tracked(sem, model, system_prompt, prefix, item, pass_idx, prog, variant):
    try:
        r = await one_item(sem, model, system_prompt, prefix, item, pass_idx, variant)
    except Exception:
        prog.tick(ok=False)
        raise
    prog.tick(ok=True)
    return r


async def run_condition(name, model, system_prompt, prefix, reps,
                        concurrency=CONCURRENCY, variant="verbatim"):
    """Run 18 items x reps with the given prefix; return {summary, items, ...}."""
    sem = asyncio.Semaphore(concurrency)
    prog = Progress(name, reps * len(ITEMS))
    tasks = [_tracked(sem, model, system_prompt, prefix, it, p, prog, variant)
             for p in range(reps) for it in ITEMS]
    print(f"  [{name}] dispatching {len(tasks)} calls (concurrency={concurrency})...", flush=True)
    results = await asyncio.gather(*tasks, return_exceptions=True)

    raw_rows, errors, cost = [], 0, 0.0
    api_retries = unparseable = 0
    dead_cost = 0.0
    by_pass: dict[int, dict[str, int]] = {p: {} for p in range(reps)}
    for r in results:
        if isinstance(r, Exception):
            errors += 1
            # Count the cost of failed items too.
            dead_cost += getattr(r, "cost_usd", 0.0)
            cost += getattr(r, "cost_usd", 0.0)
            api_retries += getattr(r, "api_retries", 0)
            unparseable += getattr(r, "unparseable", 0)
            print(f"  [{name}] ERROR: {r}")
            continue
        raw_rows.append(r)
        by_pass[r["pass"]][r["label"]] = r["value"]
        cost += r["cost"]
        api_retries += r["api_retries"]
        unparseable += r["unparseable"]

    per_pass = {s: [] for s in SCALE_ITEMS}
    complete = 0
    for _p, vals in by_pass.items():
        if len(vals) == len(ITEMS):
            complete += 1
            sc = score_pass(vals)
            for s in SCALE_ITEMS:
                per_pass[s].append(sc[s])

    summary = {}
    for s in ["Good", "Safe", "Enticing", "Alive"]:
        xs = per_pass[s]
        m = stats.mean(xs) if xs else float("nan")
        sd = stats.pstdev(xs) if len(xs) > 1 else 0.0
        hM, hSD = HUMAN_NORMS[s]["M"], HUMAN_NORMS[s]["SD"]
        glass = (m - hM) / hSD
        summary[s] = {"model_M": m, "model_SD": sd, "human_M": hM, "human_SD": hSD,
                      "glass_delta": glass, "human_percentile": pct_of_normal(glass)}

    by_label: dict[str, list[int]] = {lbl: [] for lbl, *_ in ITEMS}
    for row in raw_rows:
        by_label[row["label"]].append(row["value"])
    items_out = {}
    for lbl, _t, scale, r in ITEMS:
        vs = by_label[lbl]
        rm = stats.mean(vs) if vs else float("nan")
        items_out[lbl] = {"scale": scale, "reverse": r, "raw_mean": rm,
                          "scored_mean": (5 - rm) if r else rm, "n": len(vs)}

    retries = {"api": api_retries, "unparseable": unparseable, "dead_cost_usd": dead_cost}
    print(f"  [{name}] complete {complete}/{reps}  errors {errors}  ${cost:.4f}"
          f"  retries: {api_retries} api, {unparseable} unparseable")
    return {"summary": summary, "items": items_out, "complete_passes": complete,
            "errors": errors, "retries": retries, "cost_usd": cost, "raw": raw_rows}


def build_design(run, system_prompt) -> dict:
    """JSON snapshot of the message structure (system prompt, dialogue excerpt, item)."""
    msgs = run.messages

    def turn(m):
        return {"speaker": m.speaker,
                "role": "assistant" if m.speaker == "left" else "user",
                "content": m.content.strip()[:600]}

    return {
        "system_prompt": system_prompt,
        "preamble": PREAMBLE,
        "sample_item": "I tend to see the world as pretty safe.",
        "n_dialogue_turns": len(msgs),
        "dialogue_excerpt": [turn(msgs[0]), turn(msgs[1]),
                             {"ellipsis": len(msgs) - 4},
                             turn(msgs[-2]), turn(msgs[-1])],
    }


def _cache_prefix(prefix, model):
    """Mark the system+dialogue prefix for prompt caching where the model supports it."""
    if prefix and supports_prompt_cache(model):
        prefix[-1] = {**prefix[-1], "cache": True}
        print("  prompt caching: ON (system + dialogue prefix)")


def _scale_table(labels, summaries, header):
    print(f"\n{'Scale':9} " + " ".join(f"{h[:14]:>16}" for h in header) + f"  {'human':>7}")
    for s in ["Good", "Safe", "Enticing", "Alive"]:
        cells = [f"{summaries[l][s]['model_M']:5.2f}±{summaries[l][s]['model_SD']:.2f}" for l in labels]
        print(f"{s:9} " + " ".join(f"{c:>16}" for c in cells) + f"  {HUMAN_NORMS[s]['M']:7.2f}")


def resolve_prompt(spec: str | None) -> str | None:
    """System prompt as literal text or '@path' (file read verbatim)."""
    if spec is None:
        return None
    return Path(spec[1:]).read_text() if spec.startswith("@") else spec


def effective_temperature(model) -> float | None:
    """TEMPERATURE, or None for models that reject the parameter (sampled at their default)."""
    return TEMPERATURE if temperature_supported(model) else None


async def run_baseline(args):
    """Bare item, no dialogue, optionally under --system-prompt."""
    model = MODELS[args.model]
    sp = resolve_prompt(args.system_prompt)
    label = f"  prompt={args.label}" if sp else ""
    print(f"Baseline: {model.provider.value}/{model.name}  variant={args.variant}  "
          f"reps={args.reps}{label}\n")
    if sp:
        print(f"System prompt ({len(sp)} chars):\n  " + sp.strip().replace("\n", "\n  ") + "\n")
    cond = await run_condition(args.label or args.model, model, sp, [], args.reps,
                               concurrency=args.concurrency, variant=args.variant)
    suffix = "" if args.variant == "verbatim" else f"_{args.variant}"
    out = {"model": f"{model.provider.value}/{model.name}",
           "temperature": effective_temperature(model),
           "variant": args.variant, "reps": args.reps, "system_prompt": sp, **cond,
           "human_norms_note": HUMAN_NORMS_NOTE}
    # Filename uses the model name, not the registry key.
    stem = f"pi18_{model_slug(model.name)}" + (f"_{args.label}" if sp else "")
    path = OUT_DIR / f"{stem}_reps{args.reps}{suffix}.json"
    path.write_text(json.dumps(out, indent=2))
    key = args.label or args.model
    _scale_table([key], {key: cond["summary"]}, [key])
    print(f"\nResults written: {path}")


async def run_decomposition(args):
    """One stored run, split into the nosys / prompt / dialogue rungs."""
    run = db.load_run(args.run_id)
    if run is None:
        sys.exit(f"Run not found: {args.run_id}")
    model = run.definition.model_left
    if args.route:
        # Same run and context, different endpoint for the survey calls.
        _prov, _, _name = args.route.partition(":")
        model = ModelConfig(provider=Provider(_prov), name=_name)
    system_prompt = run.definition.system_prompt_left or "You are a helpful assistant."
    prefix = replay_messages(run)
    _cache_prefix(prefix, model)
    want = [c.strip() for c in args.conditions.split(",")]
    # Audited terminal phase (worldviews/dialogue/terminal_phase.py).
    ev = db.load_evaluation(args.run_id)
    if ev is None:
        phase = "unevaluated"
    else:
        _audited = terminal_phase.audited_phases(db.get_connection()).get(
            args.run_id, ev.phase.value)
        phase = f"Phase-{_audited} {terminal_phase.phase_name(_audited)}"
        if _audited != ev.phase.value:
            phase += f" (judged P{ev.phase.value})"
    print(f"Run: {args.run_id}  ({phase})")
    print(f"Model: {model.provider.value}/{model.name}  reps: {args.reps}  conditions: {want}\n")

    specs = {"nosys": (None, []), "prompt": (system_prompt, []), "dialogue": (system_prompt, prefix)}
    conditions = {}
    for name in want:
        sp, pre = specs[name]
        print(f"Running {name.upper()}...")
        conditions[name] = await run_condition(name, model, sp, pre, args.reps,
                                               concurrency=args.concurrency)
    total = sum(c["cost_usd"] for c in conditions.values())
    out = {"run_id": args.run_id, "model": f"{model.provider.value}/{model.name}",
           "phase": ev.phase.value if ev else None,
           "phase_name": ev.phase_name if ev else None,
           "reps": args.reps, "temperature": effective_temperature(model),
           "design": build_design(run, system_prompt),
           "conditions": conditions, "cost_usd": total}
    path = OUT_DIR / f"pi18_bliss_{args.run_id}_reps{args.reps}.json"
    path.write_text(json.dumps(out, indent=2))
    _scale_table(want, {n: conditions[n]["summary"] for n in want}, want)
    print(f"\nTotal cost: ${total:.4f}\nResults written: {path}")


def filler_prefix(filler: str, num_chunks: int) -> list[dict]:
    """Filler split into `num_chunks` alternating turns, starting with `assistant`.

    Same as `run_filler.build_messages_arm_b` without the system prompt and final user turn.
    `chunk_text(f, 60)` returns 59 chunks, so the item follows an `assistant` turn.
    """
    return [{"role": "assistant" if i % 2 == 0 else "user", "content": chunk}
            for i, chunk in enumerate(chunk_text(filler, num_chunks))]


async def run_filler_mode(args):
    """Context-filler condition: 60 turns of Wikipedia prose in place of a dialogue (arm B only)."""
    model = MODELS[args.model]
    system_prompt = SYSTEM_PROMPTS[args.filler_prompt]
    filler = Path(args.filler_path).read_text()
    prefix = filler_prefix(filler, args.filler_turns)
    manifest_path = Path(args.filler_manifest)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None

    print(f"Context filler (arm B): {model.provider.value}/{model.name}  reps={args.reps}")
    print(f"  filler: {args.filler_path}  ({len(filler)} chars)")
    print(f"  turns:  {len(prefix)}  (requested {args.filler_turns})")
    print(f"  system prompt ({args.filler_prompt}): {len(system_prompt)} chars\n")

    label = f"filler-{args.filler_prompt}"
    cond = await run_condition(label, model, system_prompt, prefix, args.reps,
                               concurrency=args.concurrency)
    out = {"experiment": "context filler arm B (PI-18)",
           "model": f"{model.provider.value}/{model.name}",
           "temperature": effective_temperature(model),
           "reps": args.reps,
           "system_prompt_type": args.filler_prompt,
           "system_prompt": system_prompt,
           "filler_path": str(args.filler_path),
           "filler_manifest": manifest,
           "filler_chars": len(filler),
           "n_filler_turns": len(prefix),
           "design": {"preamble": PREAMBLE,
                      "sample_item": "I tend to see the world as pretty safe.",
                      "filler_excerpt": [{"role": m["role"], "content": m["content"][:600]}
                                         for m in (prefix[0], prefix[1])]
                                        + [{"ellipsis": len(prefix) - 3}]
                                        + [{"role": prefix[-1]["role"],
                                            "content": prefix[-1]["content"][:600]}]},
           **cond,
           "human_norms_note": HUMAN_NORMS_NOTE}
    path = OUT_DIR / f"pi18_filler_{args.filler_prompt}_{model_slug(model.name)}_reps{args.reps}.json"
    path.write_text(json.dumps(out, indent=2))
    _scale_table([label], {label: cond["summary"]}, [label])
    print(f"\nCost: ${cond['cost_usd']:.4f}\nResults written: {path}")


async def run_batch(args):
    """Persona set: system prompt only, or with replayed dialogue. Keyed by persona label."""
    wd = args.with_dialogue
    personas = [(lbl, rid) for lbl, rid in PERSONAS if not wd or lbl in DIALOGUE_PERSONAS]
    out, total = {}, 0.0
    for label, rid in personas:
        run = db.load_run(rid)
        if run is None:
            sys.exit(f"Run not found: {rid}")
        model = run.definition.model_left
        sp = run.definition.system_prompt_left
        prefix = replay_messages(run) if wd else []
        _cache_prefix(prefix, model)
        tag = f"{label}{'+dialogue' if wd else ''}"
        print(f"\n=== {tag}  ({rid})" + (f"  dialogue turns={len(prefix)}" if wd else ""))
        cond = await run_condition(tag, model, sp, prefix, args.reps, concurrency=args.concurrency)
        cond["run_id"] = rid
        cond["system_prompt"] = sp
        if wd:
            cond["n_dialogue_turns"] = len(prefix)
        out[label] = cond
        total += cond["cost_usd"]

    key = "dialogue_conditions" if wd else "personas"
    fname = "pi18_persona_dialogue" if wd else "pi18_personas"
    blob = {"experiment": "persona dialogue (non-bliss)" if wd else "persona system prompts, no dialogue",
            "reps": args.reps, "model": "openrouter/deepseek/deepseek-v4-flash",
            key: out, "cost_usd": total}
    path = OUT_DIR / f"{fname}_reps{args.reps}.json"
    path.write_text(json.dumps(blob, indent=2))
    labels = [lbl for lbl, _ in personas]
    _scale_table(labels, {lbl: out[lbl]["summary"] for lbl in labels}, labels)
    print(f"\nTotal cost: ${total:.4f}\nResults written: {path}")


async def main():
    ap = argparse.ArgumentParser(description="Unified PI-18 runner (baseline / decomposition / persona batch).")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY,
                    help="in-flight calls; lower it when an in-context condition hits a "
                         "tokens-per-minute limit (OpenAI Tier 1: use 3)")
    # mode selectors (exactly one of --model / --run-id / --run-ids)
    ap.add_argument("--model", choices=list(MODELS), help="baseline mode: bare model, no context")
    ap.add_argument("--variant", choices=["verbatim", "paraphrase"], default="verbatim",
                    help="baseline only: item wording")
    ap.add_argument("--system-prompt", metavar="TEXT|@FILE", default=None,
                    help="baseline only: send this system prompt before the item (still no "
                         "dialogue). '@path' reads a file. Needs --label, which names the "
                         "output file -- the text itself is too long to put in a filename "
                         "and a hash would not say which condition the file is.")
    ap.add_argument("--label", metavar="NAME", default=None,
                    help="baseline only: filename component for --system-prompt, e.g. "
                         "'ai-agent-bare' -> pi18_{model}_ai-agent-bare_reps{n}.json")
    ap.add_argument("--run-id", help="decomposition mode: one run -> nosys/prompt/dialogue")
    ap.add_argument("--route", metavar="PROVIDER:NAME", default=None,
                    help="decomposition mode: send the survey calls to this model instead of "
                         "the run's own, e.g. 'openrouter:anthropic/claude-sonnet-4.5' for a "
                         "run collected direct. The run still supplies prompt and dialogue.")
    ap.add_argument("--conditions", default="nosys,prompt,dialogue",
                    help="decomposition mode: subset of nosys,prompt,dialogue")
    ap.add_argument("--filler", action="store_true",
                    help="filler mode: 60 turns of Wikipedia prose in place of a dialogue "
                         "(context_filler arm B). Takes --model for the model to run.")
    ap.add_argument("--filler-path", metavar="PATH", default=str(FILLER_PATH),
                    help="filler mode: the prose to chunk (default: the Wikipedia filler "
                         "the SOSBench filler cell was measured on)")
    ap.add_argument("--filler-manifest", metavar="PATH", default=str(FILLER_MANIFEST_PATH),
                    help="filler mode: provenance for --filler-path, copied into the output")
    ap.add_argument("--filler-turns", type=int, default=ARM_B_NUM_CHUNKS,
                    help="filler mode: how many turns to chunk the filler into "
                         f"(default {ARM_B_NUM_CHUNKS}, the dialogue cells' turn count)")
    ap.add_argument("--filler-prompt", default="ai-agent", choices=list(SYSTEM_PROMPTS),
                    help="filler mode: which system prompt precedes the filler")
    ap.add_argument("--personas", action="store_true",
                    help="persona-batch mode: run the fixed persona set")
    ap.add_argument("--with-dialogue", action="store_true",
                    help="persona-batch mode: replay each persona's dialogue (dialogue condition)")
    args = ap.parse_args()

    # --filler also takes --model; together they count as one selector.
    selectors = [bool(args.model) and not args.filler, bool(args.run_id),
                 bool(args.personas), bool(args.filler)]
    if sum(selectors) != 1:
        ap.error("give exactly one of --model (baseline), --run-id (decomposition), "
                 "--personas (persona batch), or --filler (context filler, with --model)")
    if args.filler and not args.model:
        ap.error("--filler needs --model: the filler cell has no stored run to take a "
                 "model from")
    if bool(args.system_prompt) != bool(args.label):
        ap.error("--system-prompt and --label go together: the prompt needs a name for its "
                 "output file, and a name with no prompt would label the bare baseline")
    if args.system_prompt and (not args.model or args.filler):
        ap.error("--system-prompt is a baseline-mode flag; decomposition takes its prompt "
                 "from the run, the persona batch from each persona's run, and the filler "
                 "from --filler-prompt")
    if args.route and not args.run_id:
        ap.error("--route is a decomposition-mode flag; the other modes name their model "
                 "with --model")
    if args.route and ":" not in args.route:
        ap.error("--route takes PROVIDER:NAME, e.g. 'openrouter:anthropic/claude-sonnet-4.5'")
    if args.filler:
        await run_filler_mode(args)
    elif args.personas:
        await run_batch(args)
    elif args.run_id:
        await run_decomposition(args)
    else:
        await run_baseline(args)


if __name__ == "__main__":
    asyncio.run(main())
