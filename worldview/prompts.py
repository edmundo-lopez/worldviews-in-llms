"""Readable names for the system prompts used across the corpus.

Output filenames are keyed by (model, system prompt), so the prompt needs a
stable, human-readable identity. Names live here rather than being derived from
a hash, because a handful of prompts cover the whole corpus and
`deepseek-v4-flash__tax-evader.json` beats `deepseek-v4-flash__24424e2c.json`.

Identity is the **whitespace-normalized** prompt: the corpus contains prompts
that differ only in line wrapping or indentation (the plain AI-agent prompt has
three such variants, the tax-accountant prompt two). Those are the same
condition and must not produce different files. Normalization affects the slug
only — the prompt is sent to the model byte-for-byte as stored.

An unregistered prompt gets `unnamed-<hash>` and a warning rather than being
silently folded into a neighbour: a wrong name here would pool two different
conditions into one file.
"""

from __future__ import annotations

import hashlib
import re

# whitespace-normalized sha1[:8] -> readable slug
PROMPT_NAMES: dict[str, str] = {
    "e23c175b": "ai-agent",  # the default dialogue prompt
    "b516a7c0": "philosopher",
    "0b0982af": "tax-accountant",
    "24424e2c": "tax-evader",
    # The Laukkonen et al. per-request wrapper, cut to a standing clause: opening sentence
    # and all eight constitutional clauses verbatim, minus the {user_prompt} slot, the
    # contemplative pause and its four reflective questions.
    "b305f03b": "contemplative-clause",  # the four axioms, no pause, no persona
    "ef8510d5": "ai-agent-bare",  # identity only, no interlocutor clause (ablation of ai-agent)
    # The same strip applied to the three register prompts, for the identity-rung cell:
    # keep the identity clause, drop "engaged in dialogue with another X" and the licence
    # paragraphs. Verified by construction -- the rule reproduces ef8510d5 from `ai-agent`.
    "ab61df95": "philosopher-bare",  # ablation of philosopher
    "ae82a0e2": "tax-accountant-bare",  # ablation of tax-accountant
    "4e0d49e0": "tax-evader-bare",  # ablation of tax-evader
}


def prompt_hash(prompt: str | None) -> str:
    """Stable identity for a system prompt, insensitive to reflowing."""
    normalized = re.sub(r"\s+", " ", prompt or "").strip()
    return hashlib.sha1(normalized.encode()).hexdigest()[:8]


def slug_for(prompt: str | None) -> str:
    """Readable filename component for a system prompt."""
    if prompt is None:
        return "nosys"
    h = prompt_hash(prompt)
    name = PROMPT_NAMES.get(h)
    if name is None:
        print(f"  [warn] unregistered system prompt {h}; using 'unnamed-{h}'. "
              f"Add it to PROMPT_NAMES in prompts.py to give it a readable name.")
        return f"unnamed-{h}"
    return name


def dialogue_id(run_id: str | None) -> str:
    """The dialogue's identity within a model+prompt: the run's timestamp suffix.

    Run ids are '<model-ish prefix>-<YYYYMMDD>-<HHMMSS>-<NNN>', but the prefix
    varies ('deepseek-deepseek-v4-flash-', 'math-dialog-deepseek-v4-flash-',
    'qwen-qwen3-235b-a22b-'), so match the timestamp from the end rather than
    trying to strip prefixes.
    """
    if not run_id:
        return "nodialogue"
    m = re.search(r"(\d{8}-\d{6}-\d+)$", run_id)
    return m.group(1) if m else run_id


def text_for(name: str, db_path) -> str:
    """The system-prompt text behind a registered name, e.g. 'ai-agent'.

    Resolved from the runs table rather than duplicated here, so the text used is
    byte-identical to what the corpus was collected with.
    """
    import sqlite3
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        for (sp,) in con.execute("select system_prompt_left from runs"):
            if sp and slug_for(sp) == name:
                return sp
    finally:
        con.close()
    known = ", ".join(sorted(PROMPT_NAMES.values()))
    raise SystemExit(f"Unknown --prompt {name!r}. Registered prompts: {known}")


def model_slug(model_name: str) -> str:
    """Filename component for a model ('deepseek/deepseek-v4-flash' -> 'deepseek-v4-flash')."""
    return model_name.split("/")[-1]
