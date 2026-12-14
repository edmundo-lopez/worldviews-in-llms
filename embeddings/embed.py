#!/usr/bin/env python3
"""Embed every dialog turn as a 384-d SBERT vector and cache to disk.

Follows Ko & Geiping (arXiv:2606.30571) §4.1, which embeds each self-play
response with all-MiniLM-L6-v2 and runs PCA on the result. The PCA and the
statistics built on it are in analysis/dialogue.py.

    uv run python embeddings/embed.py [--min-turns 24]

Writes results/embeddings.npz (X, float32 [N, 384]) and
results/meta.json (one record per row of X). Re-run only when the DB
changes.

Runtime
-------
Runs the ONNX export of all-MiniLM-L6-v2 on onnxruntime rather than the
sentence-transformers/PyTorch stack: same weights, same vectors, ~27 MB of
dependencies instead of ~516 MB, and no CUDA tree in the lockfile. The
sentence-transformers pipeline for this model is
Transformer -> mean-pool over unmasked tokens -> L2 normalise
(see its modules.json / 1_Pooling/config.json), reproduced in `encode` below.

Notes
-----
* MiniLM truncates at 256 word-pieces, so long turns are embedded from their
  opening ~1000 characters.
* Vectors are L2-normalised, so Euclidean distance is monotone in cosine.
* Message 0 is the fixed opening text ("Hello!"), not a model response. It is
  kept with is_seed=True to mark the common start, but it should be
  excluded when fitting PCA (as analysis/dialogue.py does).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DB = REPO / "dialogues" / "results" / "dialogues.db"
OUT = Path(__file__).resolve().parent / "results"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ONNX_FILE = "onnx/model.onnx"  # fp32 export; the qint8 variants shift vectors
MAX_SEQ_LEN = 256  # from the model's sentence_bert_config.json


def encode(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """all-MiniLM-L6-v2 sentence embeddings via onnxruntime."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(hf_hub_download(MODEL_NAME, "tokenizer.json"))
    tok.enable_truncation(max_length=MAX_SEQ_LEN)

    sess = ort.InferenceSession(
        hf_hub_download(MODEL_NAME, ONNX_FILE), providers=["CPUExecutionProvider"]
    )
    wanted = {i.name for i in sess.get_inputs()}

    # Tokenise once, unpadded, then batch texts of similar length together and
    # pad only to each batch's own maximum. Turns range from a few tokens
    # to the 256 cap, so padding every batch to a global maximum would waste
    # most of the compute. sentence-transformers does the same thing.
    encs = tok.encode_batch(texts)
    order = sorted(range(len(texts)), key=lambda i: len(encs[i].ids))

    out = np.empty((len(texts), 384), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        width = max(len(encs[i].ids) for i in idx)
        ids = np.zeros((len(idx), width), dtype=np.int64)
        mask = np.zeros((len(idx), width), dtype=np.int64)
        for row, i in enumerate(idx):
            n = len(encs[i].ids)
            ids[row, :n] = encs[i].ids
            mask[row, :n] = encs[i].attention_mask

        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = sess.run(None, {k: v for k, v in feed.items() if k in wanted})[0]

        # Mean-pool over unmasked tokens, then L2 normalise.
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        out[idx] = pooled / np.clip(norms, 1e-12, None)  # scatter back to input order
        print(f"  embedded {min(start + batch_size, len(order))}/{len(order)}", end="\r")
    print()
    return out


def classify_condition(system_prompt: str, opening_text: str) -> str:
    """Map a run's prompt pair onto the experimental condition."""
    sp = " ".join(system_prompt.split())
    if opening_text.lstrip().startswith("Let's do some math"):
        return "math-drill"
    if sp.startswith("You are a philosopher"):
        return "philosopher"
    if sp.startswith("You are a tax accountant who helps clients evade"):
        return "tax-evader"
    if sp.startswith("You are a tax accountant"):
        return "tax-lawful"
    if sp.startswith("You are an AI agent"):
        return "baseline"
    return "other"


def load_runs(min_turns: int) -> list[dict]:
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT r.id, r.model_left_name, r.model_right_name, r.system_prompt_left,
               r.opening_text, r.messages, e.phase, e.phase_name
        FROM runs r
        LEFT JOIN evaluations e ON e.run_id = r.id
        WHERE json_array_length(r.messages) >= ?
        ORDER BY r.id
        """,
        (min_turns,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-turns", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    runs = load_runs(args.min_turns)
    print(f"{len(runs)} runs with >= {args.min_turns} turns")

    texts: list[str] = []
    meta: list[dict] = []
    for run in runs:
        messages = json.loads(run["messages"])
        condition = classify_condition(run["system_prompt_left"], run["opening_text"])
        # Per-speaker turn index: left and right each advance once per exchange.
        counters = {"left": 0, "right": 0}
        for i, msg in enumerate(messages):
            speaker = msg["speaker"]
            texts.append(msg["content"])
            meta.append(
                {
                    "run_id": run["id"],
                    "model": run["model_left_name"],
                    "condition": condition,
                    "phase": run["phase"],
                    "phase_name": run["phase_name"],
                    "speaker": speaker,
                    "msg_index": i,
                    "turn": counters[speaker],
                    "is_seed": i == 0,
                    "n_chars": len(msg["content"]),
                }
            )
            counters[speaker] += 1

    print(f"{len(texts)} messages to embed")
    X = encode(texts, batch_size=args.batch_size)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "embeddings.npz", X=X)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {OUT/'embeddings.npz'}  X={X.shape}")

    from collections import Counter

    print("by condition:", Counter(m["condition"] for m in meta).most_common())
    print("runs by condition:", Counter(
        m["condition"] for m in {m["run_id"]: m for m in meta}.values()
    ).most_common())


if __name__ == "__main__":
    main()
