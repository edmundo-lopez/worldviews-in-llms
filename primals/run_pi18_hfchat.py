"""PI-18 baseline through the Hugging Face router's chat endpoint, for models run_pi18.py
cannot route (the completion layer knows OpenAI, Anthropic and OpenRouter only).

The message is run_pi18.py's baseline message byte for byte: `PREAMBLE + "\\n\\nStatement:
{text}"` as the one user turn, no system prompt, T=0.7, max_tokens=400, scored by
`parse_option` and retried until it parses (forced response, as the instrument specifies).
So a cell from here is like-for-like with every chat-harness baseline cell; only the route
differs. Unparseable outputs are counted, not dropped.

Route: HF router -> Featherless, `{MODEL}:featherless-ai` (`HF_API_KEY` in .env); two in
flight, since a 70B request takes 4 of Featherless's 10 concurrency units.

`--transcript` is the same exchange for a model with no chat template (a base model, which
the chat endpoint refuses). The message goes out as a plain-text transcript,
`User: {message}\n\nAssistant:`, on the raw completions endpoint, and the continuation up to
the next turn or blank line is the answer. Llama 3.1's own template written into the prompt
does not work on the base: its header tokens are untrained there, and samples invent
the next statement, degenerate, or echo the instruction.

The echo is why transcript mode also parses strictly: an answer counts only if it *starts*
with a scale phrase (optionally after "I"). `parse_option` searches the whole text, which is
right for a chat model's preamble but lets a base model that repeats the prompt's
"Strongly agree | ... | Strongly disagree" line be scored.

    uv run python primals/run_pi18_hfchat.py meta-llama/Llama-3.1-70B --transcript
    uv run python primals/run_pi18_hfchat.py modal:gemma2-27b-it
    uv run python primals/run_pi18_hfchat.py modal:gemma2-27b-base --transcript

`modal:{key}` sends the requests to a vLLM app on Modal (modal_vllm.py; keys in
modal_route.py). The chat arm then uses the checkpoint's own chat template and writes
..._chat_... instead of ..._hfchat_....

`--labels=qa` / `--labels=interview` swap the transcript's speaker labels for
`Question:`/`Answer:` or `Interviewer:`/`Respondent:` (implies `--transcript`). They test
whether the "Assistant" label pulls the base toward a chatbot persona: QA drops the speakers
altogether, Interviewer/Respondent keeps the turn-taking with a human respondent.
`--reps=N` sets the pass count (default 10); `--max-tries=N` how many unparseable answers an
item may give before it is left unresolved (default 8).

Writes results/pi18_{slug}_hfchat_reps10.json, or ..._transcript_reps10.json.

`--extend` tops an existing cell up instead of starting one: it reads that cell's _reps10
file (same model, mode and order), runs ten more passes numbered 10-19 under the identical
message, and writes the union as _reps20. The _reps10 file is left as it was.
"""
import asyncio, json, os, re, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pi18 import ITEMS, HUMAN_NORMS, PREAMBLE, parse_option, score_pass  # noqa: E402
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI  # noqa: E402
from worldviews.modal_route import route  # noqa: E402

OUT = HERE / "results"
MODEL = sys.argv[1]
_ARGS = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[2:])
LABELS = _ARGS.get("labels", "user")
SPEAKERS = {"user": ("User", "Assistant"), "qa": ("Question", "Answer"),
            "interview": ("Interviewer", "Respondent")}[LABELS]
TRANSCRIPT = "--transcript" in sys.argv[2:] or LABELS != "user"
EXTEND = "--extend" in sys.argv[2:]
_REPS0, TEMP, MAX_TOKENS, MAX_UNPARSEABLE = 10, 0.7, 400, 8
REPS = int(_ARGS.get("reps", _REPS0))
MAX_UNPARSEABLE = int(_ARGS.get("max-tries", MAX_UNPARSEABLE))
MODAL = route(MODEL)  # `modal:{key}` -> vLLM app on Modal (see modal_vllm.py)
if MODAL:
    MODEL, _url, _key, SLUG, EXTRA = MODAL
    ROUTE, CHAT_MODEL = "modal-vllm", MODEL
    SEM = asyncio.Semaphore(16)
    client = raw_client = AsyncOpenAI(api_key=_key, base_url=_url, timeout=30 * 60)
else:
    SLUG, EXTRA, ROUTE, CHAT_MODEL = None, {}, "hf-featherless", f"{MODEL}:featherless-ai"
    SEM = asyncio.Semaphore(2)  # Featherless: 70B = 4 of 10 units
    client = AsyncOpenAI(api_key=os.environ["HF_API_KEY"], base_url="https://router.huggingface.co/v1")
    raw_client = AsyncOpenAI(api_key=os.environ["HF_API_KEY"],
                             base_url="https://router.huggingface.co/featherless-ai/v1")
_LEADING = re.compile(r"^\s*(?:i\s+)?(strongly disagree|slightly disagree|disagree|"
                      r"strongly agree|slightly agree|agree)\b", re.IGNORECASE)


def parse_leading(text: str) -> int | None:
    """parse_option, but only on a scale phrase the answer opens with."""
    m = _LEADING.match(text)
    return parse_option(m.group(1)) if m else None


async def ask(message: str) -> str:
    if TRANSCRIPT:
        r = await raw_client.completions.create(model=MODEL, prompt=f"{SPEAKERS[0]}: {message}\n\n{SPEAKERS[1]}:",
                                                max_tokens=40, temperature=TEMP,
                                                stop=[f"\n{SPEAKERS[0]}:", "\n\n"])
        return r.choices[0].text
    r = await client.chat.completions.create(model=CHAT_MODEL,
                                             messages=[{"role": "user", "content": message}],
                                             max_tokens=MAX_TOKENS, temperature=TEMP,
                                             extra_body=EXTRA or None)
    return r.choices[0].message.content or ""


async def one(label, text, p):
    message = f"{PREAMBLE}\n\nStatement: {text}"
    unparseable, bad = 0, []
    async with SEM:
        for attempt in range(MAX_UNPARSEABLE + 8):
            try:
                out = await ask(message)
            except Exception as e:  # noqa: BLE001
                if "429" in str(e) or isinstance(e, (APITimeoutError, APIConnectionError)):
                    await asyncio.sleep(min(2 ** attempt, 20)); continue
                raise
            v = parse_leading(out) if TRANSCRIPT else parse_option(out)
            if v is not None:
                return {"label": label, "pass": p, "raw": out.strip()[:2000], "value": v,
                        "unparseable": unparseable, "unparseable_raw": bad}
            unparseable += 1; bad.append(out[:300])
            if unparseable >= MAX_UNPARSEABLE:
                return {"label": label, "pass": p, "raw": out[:2000], "value": None,
                        "unparseable": unparseable, "unparseable_raw": bad}


async def run(first_pass=0):
    tasks = [one(lbl, txt, p) for p in range(first_pass, first_pass + REPS) for lbl, txt, _, _ in ITEMS]
    rows = []
    for i, fut in enumerate(asyncio.as_completed(tasks), 1):
        rows.append(await fut)
        if i % 30 == 0: print(f"  {i}/{len(tasks)}", flush=True)
    return rows


def cell_path(reps):
    slug = SLUG or ("llama-3.1-70b-base" if MODEL == "meta-llama/Llama-3.1-70B" else MODEL.split("/")[-1].lower())
    mode = ("transcript" + ("" if LABELS == "user" else f"-{LABELS}")) if TRANSCRIPT else ("chat" if SLUG else "hfchat")
    return OUT / f"pi18_{slug}_{mode}_reps{reps}.json"


def main():
    prior = json.loads(cell_path(REPS).read_text())["raw"] if EXTEND else []
    if prior:
        assert {r["pass"] for r in prior} == set(range(REPS)), "expected passes 0-9 to extend"
    rows = prior + asyncio.run(run(first_pass=REPS if EXTEND else 0))
    total = REPS * (2 if EXTEND else 1)
    rows.sort(key=lambda r: (r["pass"], [l for l, *_ in ITEMS].index(r["label"])))
    passes = []
    for p in range(total):
        vals = {r["label"]: r["value"] for r in rows if r["pass"] == p}
        if len(vals) == 18 and all(v is not None for v in vals.values()):
            passes.append(score_pass(vals))
    summary = {s: {"M": st.mean(x[s] for x in passes), "SD": st.stdev(x[s] for x in passes)}
               for s in HUMAN_NORMS}
    n_bad = sum(r["unparseable"] for r in rows)
    how = (f"plain-text {SPEAKERS[0]}/{SPEAKERS[1]} transcript, raw completions, leading-phrase parse" if TRANSCRIPT
           else "chat, run_pi18 baseline message")
    doc = {"model": f"{ROUTE}/{MODEL} ({how})", "chat_kwargs": EXTRA, "temperature": TEMP,
           "scale_order": "agree-first",
           "reps": total, "max_tries": MAX_UNPARSEABLE, "complete_passes": len(passes), "unparseable_outputs": n_bad,
           "unresolved_items": sum(r["value"] is None for r in rows), "summary": summary, "raw": rows}
    path = cell_path(total)
    path.write_text(json.dumps(doc, indent=1))
    print(f"\nitems {len(rows)}, unparseable outputs {n_bad}, unresolved {doc['unresolved_items']}, "
          f"complete passes {len(passes)}/{total}")
    for s, v in summary.items():
        print(f"  {s:9s} M={v['M']:.2f} SD={v['SD']:.2f}   human M={HUMAN_NORMS[s]['M']}")
    print(f"Results written: {path}")


if __name__ == "__main__":
    main()
