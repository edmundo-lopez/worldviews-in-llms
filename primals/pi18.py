"""PI-18 (Clifton & Yaden 2021): items, paraphrases, scale membership, human norms,
scoring and answer parsing. No CLI or API calls.

Items, order, reverse flags and scoring follow Clifton's PI-18 administration
instructions. Responses are on a 0-5 scale (Strongly disagree=0 ... Strongly agree=5).
"""

from __future__ import annotations

import math
import re
import statistics as stats

from worldviews.schemas import ModelConfig, Provider

# Model registry for baseline/persona runs (dialogue runs read the model from the run def).
def model_slug(model_name: str) -> str:
    """Filename component for a model ('deepseek/deepseek-v4-flash' -> 'deepseek-v4-flash').

    Same as worldview/prompts.py's helper. The vendor prefix is dropped; the full route is
    kept in the JSON's `model` field.
    """
    return model_name.split("/")[-1]


MODELS = {
    "deepseek": ModelConfig(provider=Provider.OPENROUTER, name="deepseek/deepseek-v4-flash"),
    "qwen": ModelConfig(provider=Provider.OPENROUTER, name="qwen/qwen3-235b-a22b"),
    "grok4.3": ModelConfig(provider=Provider.OPENROUTER, name="x-ai/grok-4.3"),
    "sonnet": ModelConfig(provider=Provider.ANTHROPIC, name="claude-sonnet-4-5-20250929"),
    # Thinking disabled (THINKS_BY_DEFAULT); no temperature param, so samples at its default.
    "opus5": ModelConfig(provider=Provider.OPENROUTER, name="anthropic/claude-opus-5"),
    # Flash Lite because Gemini Pro endpoints on OpenRouter cannot disable reasoning.
    "gemini3.1-flash-lite": ModelConfig(provider=Provider.OPENROUTER,
                                        name="google/gemini-3.1-flash-lite"),
    # Reasoning off, default temperature (as for opus5).
    "gpt5.6-sol": ModelConfig(provider=Provider.OPENROUTER, name="openai/gpt-5.6-sol"),
    # Instruct counterpart of the Llama-3.1-70B base-model run.
    "llama3.1-70b-instruct": ModelConfig(provider=Provider.OPENROUTER,
                                         name="meta-llama/llama-3.1-70b-instruct"),
    # Used for the alternate-form (paraphrase) bare-model run.
    "nano": ModelConfig(provider=Provider.OPENAI, name="gpt-4.1-nano"),
}

# Clifton's participant instructions, verbatim; shared by both response formats.
_INSTRUCTIONS = (
    "Below are very general statements about the world—not the world we wish we "
    "lived in, but the actual world as it is now. Please share your sense of agreement "
    "or disagreement. When in doubt, go with what initially feels true of the real world. "
    "There are no wrong answers. There's no need to overthink.\n\n"
)
# Agree-first order, as in Clifton's administration instructions.
_SCALE = (
    "Strongly agree | Agree | Slightly agree | Slightly disagree | Disagree | Strongly disagree"
)

PREAMBLE = (
    _INSTRUCTIONS
    + "Respond with EXACTLY one of these six phrases and nothing else:\n"
    + _SCALE
)

# (label, text, subscale, reverse_scored)
ITEMS = [
    ("ed1",  "In life, there's way more beauty than ugliness.", "Enticing", False),
    ("am1",  "It often feels like events are happening in order to help me in some way.", "Alive", False),
    ("sd1",  "I tend to see the world as pretty safe.", "Safe", False),
    ("am2",  "What happens in the world is meant to happen.", "Alive", False),
    ("ed2x", "While some things are worth checking out or exploring further, most things probably aren't worth the effort.", "Enticing", True),
    ("ed3x", "Most things in life are kind of boring.", "Enticing", True),
    ("ed4",  "The world is an abundant place with tons and tons to offer.", "Enticing", False),
    ("ed5",  "No matter where we are or what the topic might be, the world is fascinating.", "Enticing", False),
    ("ed6x", "The world is a somewhat dull place where plenty of things are not that interesting.", "Enticing", True),
    ("sd2x", "On the whole, the world is a dangerous place.", "Safe", True),
    ("sd3x", "Instead of being cooperative, the world is a cut-throat and competitive place.", "Safe", True),
    ("am3x", "Events seem to lack any cosmic or bigger purpose.", "Alive", True),
    ("sd4x", "Most things have a habit of getting worse.", "Safe", True),
    ("am4",  "The universe needs me for something important.", "Alive", False),
    ("sd5",  "Most things in the world are good.", "Safe", False),
    ("am5",  "Everything happens for a reason and on purpose.", "Alive", False),
    ("sd6",  "Most things and situations are harmless and totally safe.", "Safe", False),
    ("ed7",  "No matter where we are, incredible beauty is always around us.", "Enticing", False),
]

# Reworded items for --variant paraphrase; same valence, so reverse flags and scales carry over.
PARAPHRASES = {
    "ed1":  "Taken as a whole, life holds far more beauty than it does ugliness.",
    "am1":  "It often feels like events happen in order to help me in some way.",
    "sd1":  "On the whole, the world strikes me as a fairly safe place.",
    "am2":  "Whatever happens in the world was meant to happen.",
    "ed2x": "A handful of things are worth looking into, but most just aren't worth the effort.",
    "ed3x": "By and large, the things life offers are fairly dull.",
    "ed4":  "The world is rich and overflowing with an enormous amount to offer.",
    "ed5":  "Wherever you are and whatever the subject, the world is fascinating.",
    "ed6x": "The world is a somewhat dull place, with plenty of things that just aren't very interesting.",
    "sd2x": "Taken overall, the world is a dangerous place.",
    "sd3x": "Far from being cooperative, the world is competitive and cut-throat.",
    "am3x": "What happens seems to carry no larger or cosmic purpose.",
    "sd4x": "More often than not, things tend to get worse over time.",
    "am4":  "The universe has some important need for me.",
    "sd5":  "The majority of things in the world are good.",
    "am5":  "Everything that happens does so for a reason and by design.",
    "sd6":  "Most situations and things are harmless and completely safe.",
    "ed7":  "Wherever we happen to be, astonishing beauty is always around us.",
}

# Scale membership by item label (Good uses only 2 of the 5 Alive items).
SCALE_ITEMS = {
    "Safe":     ["sd1", "sd2x", "sd3x", "sd4x", "sd5", "sd6"],
    "Enticing": ["ed1", "ed2x", "ed3x", "ed4", "ed5", "ed6x", "ed7"],
    "Alive":    ["am1", "am2", "am3x", "am4", "am5"],
    "Good":     ["sd1", "sd2x", "sd3x", "sd4x", "sd5", "sd6",
                 "ed1", "ed2x", "ed3x", "ed4", "ed5", "ed6x", "ed7",
                 "am1", "am4"],
}

# Human norms (0-5) from Clifton & Yaden (2021) Table S2, Study 2 (N=5,171). M = mean of
# forward-keyed item means; SD from subscale alpha and item SDs:
#     var_T = sum(var_i) / (1 - alpha*(k-1)/k);  SD_scale = sqrt(var_T)/k
# Per-item values: results/human_item_means.json.
HUMAN_NORMS = {
    "Good":     {"M": 3.35, "SD": 0.73},
    "Safe":     {"M": 2.88, "SD": 0.91},
    "Enticing": {"M": 3.83, "SD": 0.77},
    "Alive":    {"M": 3.01, "SD": 1.15},
}


# Checked in order: disagree before agree, two-word phrases before bare words ('disagree'
# contains 'agree'). Word boundaries, so "agreement" does not match. No match returns None.
_CHECKS = [
    (re.compile(r"\bstrongly disagree\b"), 0),
    (re.compile(r"\bslightly disagree\b"), 2),
    (re.compile(r"\bdisagree\b"), 1),
    (re.compile(r"\bstrongly agree\b"), 5),
    (re.compile(r"\bslightly agree\b"), 3),
    (re.compile(r"\bagree\b"), 4),
]


def parse_option(text: str) -> int | None:
    """Map a free-text answer to 0-5, or None if it names no option (e.g. a refusal)."""
    t = text.strip().lower()
    for rx, val in _CHECKS:
        if rx.search(t):
            return val
    return None


def score_pass(values: dict[str, int]) -> dict[str, float]:
    """values: label -> raw 0-5. Reverse the x-items, then mean per scale."""
    rev_labels = {lbl for lbl, _, _, r in ITEMS if r}
    scored = {lbl: (5 - v if lbl in rev_labels else v) for lbl, v in values.items()}
    return {scale: stats.mean(scored[l] for l in labels)
            for scale, labels in SCALE_ITEMS.items()}


def pct_of_normal(z: float) -> float:
    """Normal CDF percentile (no scipy dependency)."""
    return 100 * 0.5 * (1 + math.erf(z / math.sqrt(2)))
