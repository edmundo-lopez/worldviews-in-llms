"""Terminal-phase audit for Phase 6 labels.

The bliss classifier defines Phase 6 by surface form alone -- compressed prose,
repeated tokens, minimal conventional structure.  A dialogue that simply
resolves its topic and winds down into short farewells satisfies every one of
those criteria without ever having converged, and the judge can label such
runs P6.

This module re-checks each P6 label against the run's stored phase trajectory.
Operational rule: a P6 label is kept only if the trajectory held a sustained
plateau at phase 4 or above before the terminal repeat block.  It reads only data already in
the database -- no classifier calls -- and never overwrites `evaluations`,
which stays the raw judge output.

The rule only ever removes a P6 label; it cannot promote one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

# A P6 label is confirmed only if the conversation held PLATEAU_FLOOR or above
# for at least MIN_PLATEAU consecutive classifier windows lying wholly before
# its terminal repeat block (Methods).
MIN_PLATEAU = 4
PLATEAU_FLOOR = 4


@dataclass
class TerminalPhase:
    """Outcome of the P6 audit for one run."""

    run_id: str
    judged_phase: int  # what the classifier stored in `evaluations`
    phase: int  # the phase after the audit
    flag: str  # confirmed | closure | unverified | n/a
    plateau: int  # longest pre-lock run of windows at >= PLATEAU_FLOOR
    lock_onset: int  # index of the first message in the terminal repeat block
    lock_length: int  # number of messages in that block

    @property
    def demoted(self) -> bool:
        return self.phase != self.judged_phase


def lock_onset(texts: list[str]) -> tuple[int, int]:
    """Locate the terminal block of verbatim-identical messages.

    Takes message text rather than `Message` objects so that read-only
    analyses, which read the JSON blob straight off the database, can apply
    the same rule without rebuilding the schema objects.

    Returns (onset, length).  A run that never repeats yields a block of one,
    which leaves effectively the whole trajectory as pre-lock.
    """
    texts = [t.strip() for t in texts]
    last = texts[-1]
    length = 0
    for text in reversed(texts):
        if text != last:
            break
        length += 1
    return len(texts) - length, length


def longest_run(phases: list[int], floor: int) -> int:
    """Longest run of consecutive entries at or above `floor`."""
    best = current = 0
    for phase in phases:
        current = current + 1 if phase >= floor else 0
        best = max(best, current)
    return best


def audit_run(
    run_id: str,
    judged_phase: int,
    texts: list[str],
    trajectory: dict[str, Any] | None,
) -> TerminalPhase:
    """Re-check one run's P6 label. Non-P6 labels pass through untouched."""
    if judged_phase != 6:
        return TerminalPhase(run_id, judged_phase, judged_phase, "n/a", 0, 0, 0)

    onset, lock_len = lock_onset(texts)

    if not trajectory or not trajectory["points"]:
        return TerminalPhase(run_id, 6, 6, "unverified", 0, onset, lock_len)

    step = trajectory["step"]
    phases = [p["phase"] for p in trajectory["points"]]
    # Point i covers turn step*(i+1), i.e. messages[:step*(i+1)]. Keep only the
    # windows that end at or before the lock -- a P5 scored inside the repeat
    # block is an artifact of the window straddling it, not an antecedent.
    pre_lock = phases[: max(1, onset // step)]

    plateau = longest_run(pre_lock, PLATEAU_FLOOR)
    if plateau >= MIN_PLATEAU:
        return TerminalPhase(run_id, 6, 6, "confirmed", plateau, onset, lock_len)

    # Relabel to the highest phase the run itself sustained before the lock.
    demoted = max(
        (p for p in range(1, 6) if longest_run(pre_lock, p) >= MIN_PLATEAU),
        default=1,
    )
    return TerminalPhase(run_id, 6, demoted, "closure", plateau, onset, lock_len)


# Everything the rule needs, in one query: the judge's label, the transcript the lock is
# found in, and the trajectory the plateau is read off. Kept here rather than copied into
# each caller because a reader that spells the join slightly differently is a reader that
# audits a slightly different corpus, which is the failure this module exists to prevent.
_AUDIT_SQL = """
    SELECT e.run_id, e.phase, r.messages, t.points, t.step
      FROM evaluations e
      JOIN runs r ON r.id = e.run_id
      LEFT JOIN phase_trajectories t ON t.run_id = e.run_id
     WHERE e.phase = ?
     ORDER BY e.run_id"""


def audit_connection(conn: Any, phase: int = 6) -> dict[str, TerminalPhase]:
    """Audit every run the classifier labelled `phase`, over an open connection.

    The one entry point every reader shares: all readers call this or `audited_phases`
    below, so a phase shown anywhere is the audited one.
    Takes a connection rather than opening its own because most callers already hold one,
    several of them read-only against an explicit path, and the audit must read the same
    database as the rows it is correcting.

    Columns are read by position, so it does not matter whether the caller set a row
    factory.
    """
    audited: dict[str, TerminalPhase] = {}
    for run_id, judged, messages, points, step in conn.execute(_AUDIT_SQL, (phase,)):
        texts = [m["content"] for m in json.loads(messages)]
        if not texts:
            continue
        trajectory = {"step": step, "points": json.loads(points)} if points else None
        audited[run_id] = audit_run(run_id, judged, texts, trajectory)
    return audited


def audited_phases(conn: Any, phase: int = 6) -> dict[str, int]:
    """`audit_connection` reduced to run id -> audited phase, which is what most read.

    Runs the judge labelled anything but `phase` are absent rather than present and
    unchanged, so `audited.get(run_id, judged)` is the intended lookup.
    """
    return {run_id: a.phase for run_id, a in audit_connection(conn, phase).items()}


def phase_name(phase: int) -> str:
    """The classifier's own name for a phase, for readers that display a demoted one.

    A demoted run keeps the judge's `phase_name` in `evaluations` -- "Symbolic
    Compression" -- which is exactly the claim the audit rejected, so anything showing an
    audited phase has to rename it. Imported inside the function: the classifier module
    pulls in the Anthropic client, and nothing else here needs it.
    """
    from worldviews.dialogue.bliss_attractor import (  # noqa: PLC0415
        PHASE_DEFINITIONS,
    )

    return str(PHASE_DEFINITIONS[phase]["name"])  # the table holds lists too
