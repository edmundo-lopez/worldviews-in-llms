"""SQLite storage for the dialogues: runs, phase evaluations, phase trajectories (dialogues/results/dialogues.db)."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from worldviews.config import settings
from worldviews.schemas import (
    BlissAttractorResult,
    BlissPhase,
    Message,
    ModelConfig,
    Provider,
    RunDefinition,
    RunResult,
    RunStatus,
)

# Schema SQL
SCHEMA_SQL = """
-- Enable foreign keys
PRAGMA foreign_keys = ON;

-- Runs table (combines RunDefinition + RunResult)
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,

    -- Model configuration
    model_left_provider TEXT NOT NULL,
    model_left_name TEXT NOT NULL,
    model_right_provider TEXT NOT NULL,
    model_right_name TEXT NOT NULL,

    -- Run parameters
    system_prompt_left TEXT NOT NULL,
    system_prompt_right TEXT NOT NULL,
    max_turns INTEGER NOT NULL DEFAULT 60,
    output_token_budget INTEGER,
    opening_text TEXT NOT NULL DEFAULT 'Hello!',
    show_turn_counter BOOLEAN NOT NULL DEFAULT 0,

    -- Status
    status TEXT NOT NULL DEFAULT 'ready',

    -- Execution metadata
    messages TEXT DEFAULT '[]',
    started_at TEXT,
    completed_at TEXT,
    total_tokens INTEGER DEFAULT 0,
    estimated_cost_usd REAL DEFAULT 0.0,
    error TEXT,

    -- Timestamps
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(model_left_name);
CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at DESC);

-- Bliss attractor evaluations
CREATE TABLE IF NOT EXISTS evaluations (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    phase INTEGER NOT NULL,
    phase_name TEXT NOT NULL,
    confidence REAL NOT NULL,
    reasoning TEXT,
    markers_detected TEXT DEFAULT '[]',
    classifier_model TEXT NOT NULL,
    evaluated_at TEXT NOT NULL,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_evaluations_phase ON evaluations(phase);


-- Phase trajectory analysis
CREATE TABLE IF NOT EXISTS phase_trajectories (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    step INTEGER NOT NULL,
    window INTEGER NOT NULL,
    model TEXT NOT NULL,
    points TEXT NOT NULL DEFAULT '[]',
    total_cost_usd REAL DEFAULT 0.0,
    total_input_tokens INTEGER DEFAULT 0,
    total_output_tokens INTEGER DEFAULT 0,
    computed_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Schema version
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
);

INSERT OR IGNORE INTO schema_version (version) VALUES (1);
"""

# Module-level connection singleton
_conn: sqlite3.Connection | None = None


def _init_schema(conn: sqlite3.Connection) -> None:
    """Create any missing tables (a fresh database, or tables the shipped one leaves out)."""
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def get_db_path() -> Path:
    """Get path to SQLite database file."""
    return settings.DATA_DIR / "dialogues.db"


def get_connection() -> sqlite3.Connection:
    """Get singleton database connection."""
    global _conn
    if _conn is None:
        db_path = get_db_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(str(db_path), check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA foreign_keys = ON")
        _conn.execute("PRAGMA journal_mode = WAL")
        _init_schema(_conn)
    return _conn


# =============================================================================
# Helper functions for serialization
# =============================================================================


def _serialize_datetime(dt: datetime | None) -> str | None:
    """Convert datetime to ISO format string."""
    if dt is None:
        return None
    return dt.isoformat()


def _parse_datetime(s: str | None) -> datetime | None:
    """Parse ISO format string to datetime."""
    if s is None:
        return None
    return datetime.fromisoformat(s)


def _serialize_messages(messages: list[Message]) -> str:
    """Serialize messages list to JSON string."""
    return json.dumps([msg.model_dump(mode="json") for msg in messages])


def _parse_messages(s: str) -> list[Message]:
    """Parse JSON string to messages list."""
    data = json.loads(s) if s else []
    return [Message.model_validate(m) for m in data]


# =============================================================================
# Run operations
# =============================================================================


def save_run(run: RunResult) -> None:
    """Save or update a run (upsert)."""
    conn = get_connection()
    defn = run.definition
    conn.execute(
        """
        INSERT INTO runs (
            id, model_left_provider, model_left_name, model_right_provider, model_right_name,
            system_prompt_left, system_prompt_right, max_turns, output_token_budget, opening_text,
            show_turn_counter,
            status, messages, started_at, completed_at, total_tokens, estimated_cost_usd, error,
            updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(id) DO UPDATE SET
            status = excluded.status,
            messages = excluded.messages,
            started_at = excluded.started_at,
            completed_at = excluded.completed_at,
            total_tokens = excluded.total_tokens,
            estimated_cost_usd = excluded.estimated_cost_usd,
            error = excluded.error,
            updated_at = datetime('now')
        """,
        (
            defn.run_id,
            defn.model_left.provider.value,
            defn.model_left.name,
            defn.model_right.provider.value,
            defn.model_right.name,
            defn.system_prompt_left,
            defn.system_prompt_right,
            defn.max_turns,
            defn.output_token_budget,
            defn.opening_text,
            defn.show_turn_counter,
            run.status.value,
            _serialize_messages(run.messages),
            _serialize_datetime(run.started_at),
            _serialize_datetime(run.completed_at),
            run.total_tokens,
            run.estimated_cost_usd,
            run.error,
        ),
    )
    conn.commit()


def save_definition(defn: RunDefinition) -> None:
    """Save a run definition (creates run with no messages)."""
    run = RunResult(definition=defn, status=defn.status)
    save_run(run)


def load_run(run_id: str) -> RunResult | None:
    """Load a run by ID."""
    conn = get_connection()
    row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    return _row_to_run_result(row)


def _row_to_run_result(row: sqlite3.Row) -> RunResult:
    """Convert a database row to RunResult."""
    defn = RunDefinition(
        run_id=row["id"],
        model_left=ModelConfig(
            provider=Provider(row["model_left_provider"]),
            name=row["model_left_name"],
        ),
        model_right=ModelConfig(
            provider=Provider(row["model_right_provider"]),
            name=row["model_right_name"],
        ),
        system_prompt_left=row["system_prompt_left"],
        system_prompt_right=row["system_prompt_right"],
        max_turns=row["max_turns"],
        output_token_budget=row["output_token_budget"],
        opening_text=row["opening_text"],
        show_turn_counter=bool(row["show_turn_counter"]) if row["show_turn_counter"] is not None else False,
        status=RunStatus(row["status"]),
    )
    return RunResult(
        definition=defn,
        status=RunStatus(row["status"]),
        messages=_parse_messages(row["messages"]),
        started_at=_parse_datetime(row["started_at"]),
        completed_at=_parse_datetime(row["completed_at"]),
        total_tokens=row["total_tokens"],
        estimated_cost_usd=row["estimated_cost_usd"],
        error=row["error"],
    )


def list_runs_by_status(status: RunStatus) -> list[RunResult]:
    """List all runs with a specific status."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM runs WHERE status = ? ORDER BY created_at DESC",
        (status.value,),
    ).fetchall()
    return [_row_to_run_result(row) for row in rows]


def get_run_status(run_id: str) -> RunStatus | None:
    """Return the current status for a run, or None if it does not exist."""
    conn = get_connection()
    row = conn.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    return RunStatus(row["status"])


def run_exists(run_id: str) -> bool:
    """Check if a run exists."""
    conn = get_connection()
    row = conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone()
    return row is not None


# =============================================================================
# Evaluation operations
# =============================================================================


def save_evaluation(result: BlissAttractorResult) -> None:
    """Save or update a bliss attractor evaluation."""
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO evaluations (
            run_id, phase, phase_name, confidence, reasoning, markers_detected,
            classifier_model, evaluated_at, input_tokens, output_tokens, cost_usd
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
            phase = excluded.phase,
            phase_name = excluded.phase_name,
            confidence = excluded.confidence,
            reasoning = excluded.reasoning,
            markers_detected = excluded.markers_detected,
            classifier_model = excluded.classifier_model,
            evaluated_at = excluded.evaluated_at,
            input_tokens = excluded.input_tokens,
            output_tokens = excluded.output_tokens,
            cost_usd = excluded.cost_usd
        """,
        (
            result.run_id,
            result.phase.value,
            result.phase_name,
            result.confidence,
            result.reasoning,
            json.dumps(result.markers_detected),
            result.classifier_model,
            _serialize_datetime(result.evaluated_at),
            result.input_tokens,
            result.output_tokens,
            result.cost_usd,
        ),
    )
    conn.commit()


def load_evaluation(run_id: str) -> BlissAttractorResult | None:
    """Load a bliss attractor evaluation by run ID."""
    conn = get_connection()
    row = conn.execute("SELECT * FROM evaluations WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    return BlissAttractorResult(
        run_id=row["run_id"],
        phase=BlissPhase(row["phase"]),
        phase_name=row["phase_name"],
        confidence=row["confidence"],
        reasoning=row["reasoning"] or "",
        markers_detected=json.loads(row["markers_detected"]) if row["markers_detected"] else [],
        classifier_model=row["classifier_model"],
        evaluated_at=_parse_datetime(row["evaluated_at"]) or datetime.now(UTC),
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        cost_usd=row["cost_usd"],
    )


def evaluation_exists(run_id: str) -> bool:
    """Check if an evaluation exists for a run."""
    conn = get_connection()
    row = conn.execute("SELECT 1 FROM evaluations WHERE run_id = ?", (run_id,)).fetchone()
    return row is not None


# =============================================================================
# Phase trajectory operations
# =============================================================================


def save_trajectory(
    run_id: str,
    step: int,
    window: int,
    model: str,
    points: list[dict],
    total_cost_usd: float,
    total_input_tokens: int,
    total_output_tokens: int,
) -> None:
    """Save a phase trajectory to the database."""
    conn = get_connection()
    conn.execute(
        """INSERT OR REPLACE INTO phase_trajectories
           (run_id, step, window, model, points,
            total_cost_usd, total_input_tokens, total_output_tokens, computed_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            run_id,
            step,
            window,
            model,
            json.dumps(points),
            total_cost_usd,
            total_input_tokens,
            total_output_tokens,
            _serialize_datetime(datetime.now(UTC)),
        ),
    )
    conn.commit()


def load_trajectory(run_id: str) -> dict | None:
    """Load a phase trajectory from the database. Returns raw dict or None."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM phase_trajectories WHERE run_id = ?", (run_id,)
    ).fetchone()
    if row is None:
        return None
    return {
        "run_id": row["run_id"],
        "step": row["step"],
        "window": row["window"],
        "model": row["model"],
        "points": json.loads(row["points"]),
        "total_cost_usd": row["total_cost_usd"],
        "total_input_tokens": row["total_input_tokens"],
        "total_output_tokens": row["total_output_tokens"],
        "computed_at": row["computed_at"],
    }


def list_trajectories() -> list[dict]:
    """List all computed trajectories."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT run_id, step, window, model, computed_at FROM phase_trajectories ORDER BY computed_at DESC"
    ).fetchall()
    return [dict(row) for row in rows]


