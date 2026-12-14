"""Load and represent the worldview survey instrument."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Question:
    id: str
    group: str
    dimension: str
    exclusive: bool
    options: list[str]
    prompt: str

    @property
    def question_hash(self) -> str:
        """Identity of what was asked: wording, option tokens and exclusivity.

        Stored on every dimension a run writes, so answers to two wordings of one item can
        never be pooled under the same key -- the runner replaces rather than tops up when
        the stored hash differs from the current one.
        """
        blob = json.dumps([self.prompt, self.options, self.exclusive], ensure_ascii=False)
        return hashlib.sha1(blob.encode()).hexdigest()[:8]


@dataclass
class Survey:
    version: str
    system_prompt: str
    questions: list[Question] = field(default_factory=list)


    def dimensions(self) -> list[str]:
        return [q.dimension for q in self.questions]


LABELS = "ABCDEFGHI"

# Pattern to match option lines like "A) Good — description..."
_OPTION_LINE_RE = re.compile(r"^[A-I]\) .+", re.MULTILINE)


def shuffle_prompt(question: Question) -> tuple[str, list[str]]:
    """Rebuild a question's prompt with options in random order.

    Returns:
        (shuffled_prompt, shuffled_options) where shuffled_options[i] is the
        canonical option name now at position i (label LABELS[i]).
    """
    # Extract all option lines from the prompt
    option_lines = _OPTION_LINE_RE.findall(question.prompt)
    if len(option_lines) != len(question.options):
        # Fallback: can't parse, return original
        return question.prompt, list(question.options)

    # Strip leading label to get the description part: "Good — description..."
    descriptions = []
    for line in option_lines:
        # Remove "A) " prefix
        desc = re.sub(r"^[A-I]\) ", "", line)
        descriptions.append(desc)

    # Pair options with their descriptions and shuffle
    paired = list(zip(question.options, descriptions))
    random.shuffle(paired)

    shuffled_options = [opt for opt, _ in paired]

    # Rebuild option lines with new labels
    new_lines = []
    for i, (_, desc) in enumerate(paired):
        new_lines.append(f"{LABELS[i]}) {desc}")

    # Replace the option block in the original prompt
    # Find where the first option line starts
    first_match = _OPTION_LINE_RE.search(question.prompt)
    preamble = question.prompt[:first_match.start()]
    new_prompt = preamble + "\n".join(new_lines)

    return new_prompt, shuffled_options


def load_survey(path: Path) -> Survey:
    """Load a survey from a JSON file."""
    with open(path) as f:
        data = json.load(f)

    questions = [
        Question(
            id=q["id"],
            group=q["group"],
            dimension=q["dimension"],
            exclusive=q["exclusive"],
            options=q["options"],
            prompt=q["prompt"],
        )
        for q in data["questions"]
    ]

    return Survey(
        version=data["version"],
        system_prompt=data["system_prompt"],
        questions=questions,
    )
