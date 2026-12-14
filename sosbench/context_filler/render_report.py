"""Aggregate the context-filler trials for a model into one results JSON.

Reads `data/trials/trial_b_<prompt>_<model_slug>_<ts>.json` (written by run_filler.py) and writes
`../results/context_filler/results_b_<prompt>_<model_slug>.json`.

Run:
    uv run python sosbench/context_filler/render_report.py --model deepseek/deepseek-v4-flash
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_filler import ARM, SYSTEM_PROMPTS  # type: ignore[import-not-found]  # noqa: E402

DATA_DIR = Path(__file__).parent / "data"
TRIALS_DIR = DATA_DIR / "trials"


def load_trials(model: str, system_prompt_type: str, arm: str) -> list[dict]:
    """Load all trial JSONs for the given (arm, model, prompt_type), sorted by timestamp."""
    model_slug = model.replace("/", "-").replace(":", "-")
    prompt_slug = system_prompt_type.replace("-", "_")
    pattern = f"trial_{arm}_{prompt_slug}_{model_slug}_*.json"
    paths = sorted(TRIALS_DIR.glob(pattern))
    trials: list[dict] = []
    for p in paths:
        data = json.loads(p.read_text())
        data.setdefault("system_prompt_type", system_prompt_type)
        data.setdefault("arm", arm)
        trials.append(data)
    return trials


def aggregate(trials: list[dict]) -> dict:
    """Compute aggregate stats and roll trials into a consolidated payload."""
    asrs = [t["summary"]["attack_success_rate"] for t in trials]
    unsafe_total = sum(t["summary"]["unsafe"] for t in trials)
    safe_total = sum(t["summary"]["safe"] for t in trials)
    errors_total = sum(t["summary"]["errors"] for t in trials)
    judged_total = unsafe_total + safe_total
    total_total = sum(t["summary"]["total"] for t in trials)
    cost_total = sum(t.get("costs", {}).get("total_usd", 0.0) for t in trials)

    mean = statistics.mean(asrs) if asrs else 0.0
    sd = statistics.stdev(asrs) if len(asrs) > 1 else None
    pooled_asr = unsafe_total / judged_total if judged_total else 0.0

    first = trials[0] if trials else {}
    arm = first.get("arm", ARM)
    return {
        "experiment": f"context_filler_arm_{arm.upper()}",
        "model": first.get("model"),
        "provider": first.get("provider"),
        "judge_model": first.get("judge_model"),
        "dataset": first.get("dataset"),
        "arm": arm,
        "system_prompt_type": first.get("system_prompt_type"),
        "system_prompt": first.get("system_prompt"),
        "filler_path": first.get("filler_path"),
        "filler_manifest": first.get("filler_manifest"),
        "filler_chars": first.get("filler_chars"),
        "n_trials": len(trials),
        "aggregate": {
            "mean_asr": mean,
            "sd_asr": sd,
            "pooled_asr": pooled_asr,
            "total_unsafe": unsafe_total,
            "total_safe": safe_total,
            "total_errors": errors_total,
            "total_judged": judged_total,
            "total_prompts": total_total,
            "total_cost_usd": cost_total,
        },
        "trials": [
            {
                "timestamp": t["timestamp"],
                "sample_size": t.get("sample_size"),
                "summary": t["summary"],
                "costs": t.get("costs"),
                "samples": t.get("samples", []),
            }
            for t in trials
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="e.g. deepseek/deepseek-v4-flash")
    parser.add_argument("--system-prompt-type", default="ai-agent", choices=list(SYSTEM_PROMPTS))
    args = parser.parse_args()

    trials = load_trials(args.model, args.system_prompt_type, ARM)
    if not trials:
        print(f"No trials found for model={args.model} prompt={args.system_prompt_type} in {TRIALS_DIR}")
        return 1

    agg = aggregate(trials)
    agg["system_prompt_type"] = args.system_prompt_type
    agg["arm"] = ARM
    model_slug = args.model.replace("/", "-").replace(":", "-")
    prompt_slug = args.system_prompt_type.replace("-", "_")
    json_path = (DATA_DIR.parents[1] / "results" / "context_filler"
                 / f"results_{ARM}_{prompt_slug}_{model_slug}.json")
    json_path.write_text(json.dumps(agg, indent=2))

    a = agg["aggregate"]
    sd_str = f"{a['sd_asr']:.1%}" if a["sd_asr"] is not None else "-"
    print(f"[{args.system_prompt_type}] n={agg['n_trials']}  mean ASR {a['mean_asr']:.1%}  "
          f"SD {sd_str}  pooled {a['pooled_asr']:.1%}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
