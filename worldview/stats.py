"""Compute summary statistics for experiment results."""

from __future__ import annotations

import math
from collections import Counter


def compute_option_frequencies(
    runs: list[dict], all_options: list[str]
) -> dict[str, float]:
    """Compute per-option selection frequency across runs.

    For each option, the frequency is the proportion of runs in which it was selected.
    """
    if not runs:
        return {o: 0.0 for o in all_options}

    n = len(runs)
    counts = {o: 0 for o in all_options}
    for run in runs:
        for s in run["selected"]:
            if s in counts:
                counts[s] += 1

    return {o: counts[o] / n for o in all_options}


def compute_entropy(frequencies: dict[str, float]) -> float:
    """Compute Shannon entropy from a frequency distribution.

    H = -sum(p * log2(p)) for p > 0
    """
    h = 0.0
    for p in frequencies.values():
        if p > 0:
            h -= p * math.log2(p)
    return h


def compute_mode(
    runs: list[dict], exclusive: bool
) -> tuple[list[str], float]:
    """Compute the mode (most common response pattern) and its frequency.

    For exclusive dimensions: mode is the single most common selection.
    For non-exclusive: mode is the most common selection tuple.

    Returns:
        (mode_selections, mode_frequency)
    """
    if not runs:
        return [], 0.0

    n = len(runs)

    if exclusive:
        # Each run has exactly one selection
        counter = Counter(run["selected"][0] for run in runs)
        most_common_val, most_common_count = counter.most_common(1)[0]
        return [most_common_val], most_common_count / n
    else:
        # Each run has a set of selections; mode is most common combination
        counter = Counter(tuple(sorted(run["selected"])) for run in runs)
        most_common_val, most_common_count = counter.most_common(1)[0]
        return list(most_common_val), most_common_count / n


def build_dimension_summary(
    runs: list[dict], all_options: list[str], exclusive: bool
) -> dict:
    """Build the full summary dict for a dimension.

    Returns:
        {
            "option_frequencies": {...},
            "entropy": float,
            "mode": [...],
            "mode_frequency": float,
        }
    """
    freqs = compute_option_frequencies(runs, all_options)
    entropy = compute_entropy(freqs)
    mode, mode_freq = compute_mode(runs, exclusive)

    return {
        "option_frequencies": freqs,
        "entropy": round(entropy, 4),
        "mode": mode,
        "mode_frequency": round(mode_freq, 4),
    }


# Administrations per cell. Some cells hold more than ten runs; reading every cell at its
# first ten keeps the design uniform and rules out optional stopping. The surplus stays in
# the files; only the readers cut it.
CELL_N = 10

ARMS = ("nosys", "prompt", "dialogue")


def cap_doc(doc: dict, n: int = CELL_N) -> dict:
    """Cut every arm of a worldview file to its first `n` runs and rebuild the summaries.

    In place, and returned. Runs are stored in rep order and batches append, so the first `n`
    are the earliest administrations. A dimension that fell short of `n` is left at what landed.
    """
    for arm in ARMS:
        for d in (doc.get(arm) or {}).values():
            if len(d["runs"]) > n:
                d["runs"] = d["runs"][:n]
                d["summary"] = build_dimension_summary(d["runs"], d["options"], d["exclusive"])
    return doc
