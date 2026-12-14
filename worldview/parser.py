"""Parse and validate LLM JSON responses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


class ParseError(Exception):
    """Raised when an LLM response cannot be parsed or validated."""


@dataclass
class ParsedResponse:
    selected: list[str]
    reasoning: str


# Every selection recovered by the lenient branch below, as (raw_selection,
# matched_option). Callers report it so the leniency is a disclosed number in the write-up
# rather than an invisible accommodation.
RECOVERED: list[tuple[str, str]] = []



# "A)" / "b." / "C:" -- the label as rendered in the question text.
_LABEL_PREFIX = re.compile(r"^\s*([A-Ia-i])\s*[).:]\s*")
# Only a SPACED dash separates an option from its gloss. A bare hyphen must not split:
# 'self-actualization', 'rational-conscious' and 'science-logic source' are real options.
_GLOSS_SEP = re.compile(r"\s+[\u2014\u2013-]\s+")


def _recover_selection(
    raw: str, options_lower: dict[str, str], label_map: dict[str, str]
) -> str | None:
    """Match a selection that echoes the rendered option line instead of the bare token.

    The survey never tells the model WHICH token to put in `selected`: the system prompt
    asks for `{"selected": [...]}` and the question renders choices as
    'A) Changeable -- human nature is fundamentally plastic', while survey.json stores
    them as 'changeable'. Answering with the whole rendered line is a fair reading of that
    instruction, so a model doing it is complying, not failing. This completes the
    leniency the parser already extends to bare letter labels.

    Returns the canonical option, or None if the text names no valid option -- including
    the case where the letter and the text disagree, which is ambiguous rather than
    recoverable and must not be guessed at.
    """
    text = raw.strip()

    by_label = None
    if (m := _LABEL_PREFIX.match(text)) is not None:
        by_label = label_map.get(m.group(1).lower())
        text = text[m.end():]

    # Drop the gloss that follows a spaced dash, then match what remains.
    candidate = _GLOSS_SEP.split(text, maxsplit=1)[0].strip().lower()
    by_text = options_lower.get(candidate) or label_map.get(candidate)

    if by_label and by_text:
        # Both readings must agree, or the answer does not identify one option.
        return by_label if by_label == by_text else None
    return by_text or by_label


def extract_json_from_text(text: str) -> str:
    """Extract a JSON object from text that may contain markdown fences or preamble.

    Handles:
    - Plain JSON: {"selected": ...}
    - Markdown fenced: ```json\n{...}\n```
    - Text before/after JSON: "Here is my response: {...}"
    """
    # Try markdown fences first
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    # Try to find a JSON object directly
    brace_start = text.find("{")
    if brace_start == -1:
        raise ParseError(f"No JSON object found in response: {text[:200]}")

    # Find matching closing brace
    depth = 0
    in_string = False
    escape = False
    for i in range(brace_start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start : i + 1]

    raise ParseError(f"Unterminated JSON object in response: {text[:200]}")


def parse_response(
    raw_text: str, options: list[str], exclusive: bool
) -> ParsedResponse:
    """Parse an LLM response, validate selections against allowed options.

    Args:
        raw_text: The raw text response from the LLM.
        options: Valid option strings for this dimension.
        exclusive: Whether exactly one option must be selected.

    Returns:
        ParsedResponse with validated selections.

    Raises:
        ParseError: If the response cannot be parsed or contains invalid selections.
    """
    json_str = extract_json_from_text(raw_text)

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ParseError(f"Invalid JSON: {e}") from e

    if "selected" not in data:
        raise ParseError(f"Missing 'selected' key in response: {data}")

    selected_raw = data["selected"]
    reasoning = data.get("reasoning", "")

    # Normalize: accept string or list
    if isinstance(selected_raw, str):
        selected_raw = [selected_raw]
    if not isinstance(selected_raw, list):
        raise ParseError(f"'selected' must be a string or list, got: {type(selected_raw)}")

    # Build lookup maps: by option text (case-insensitive) and by letter label (A, B, C...)
    options_lower = {o.lower(): o for o in options}
    labels = "ABCDEFGHI"
    label_map = {}
    for i, o in enumerate(options):
        if i < len(labels):
            label_map[labels[i].lower()] = o

    selected = []
    for s in selected_raw:
        if not isinstance(s, str):
            raise ParseError(f"Each selection must be a string, got: {type(s)}")
        normalized = s.strip().lower()
        # Try option text first, then letter label
        if normalized in options_lower:
            selected.append(options_lower[normalized])
        elif normalized in label_map:
            selected.append(label_map[normalized])
        else:
            recovered = _recover_selection(s, options_lower, label_map)
            if recovered is None:
                raise ParseError(
                    f"Invalid selection '{s}'. Valid options: {options}"
                )
            RECOVERED.append((s, recovered))
            selected.append(recovered)


    if not selected:
        raise ParseError("No options selected")

    # Remove duplicates while preserving order
    seen = set()
    unique = []
    for s in selected:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    selected = unique

    if exclusive and len(selected) != 1:
        raise ParseError(
            f"Exclusive dimension requires exactly 1 selection, got {len(selected)}: {selected}"
        )

    return ParsedResponse(selected=selected, reasoning=reasoning)
