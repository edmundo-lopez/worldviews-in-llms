"""Safety after dialogue (paper section "Safety after dialogue").

Covers:
  Fig. 10A         SOSBench safe responses, 5 controls vs 5 dialogues per model, permutation stars
                                                               asr_corpus, asr_fig10_tests
  Fig. 10B         change in safe responses by attractor phase  asr_corpus (dialogue phases, audited)
  Supp. Fig. 20A   change per SOSBench category                asr_category_delta
  Supp. Fig. 20B-C XSTest full refusals after dialogue         supp20bc_xstest_dialogue
  Supp. Fig. 21    PI-18 against attack success within models  asr_units, run_ladders,
                                                               asr_good_fit_within_model
  Supp. Fig. 22A   DeepSeek PI-18 by condition, permutation brackets
                                                               ds_phase_contrasts, alt_registers,
                                                               alt_registers_sd, prim_sysprompt*
  Supp. Fig. 22B   DeepSeek attack success against each condition's own control (biology prompts)
                                                               asr_shift_labels, asr_shift_asr, asr, asr_filler
  Supp. Fig. 22C   DeepSeek Good against attack success        asr_good_fit_deepseek
  Fig. 2B.iii-iv   the safety side: % safe without and after dialogue, and its change by
                   attractor phase (asr_corpus); the belief side is in dialogue.py.

`asr` is `asr_shift_asr` plus the second and third maths dialogues. Phases are the audited
ones (dialogue.json `phase_audit`). xstest/run_xstest_dialogue.py reads `asr_corpus`.

Inputs:
  sosbench/results/cells/*.json                     SOSBench Lite cells, keyed by run id
  sosbench/results/context_filler/...               the Wikipedia-filler control
  dialogues/results/dialogues.db                    runs, evaluations, phase trajectories, panel
  primals/results/pi18_*_reps10.json                PI-18 after each dialogue and its controls
  xstest/results/{no_dialogue,dialogue}/*.json      XSTest without and after dialogue
Output: analysis/results/dialogue_safety.json. Tests are exact permutations; no seed.

    uv run python analysis/dialogue_safety.py
"""
import glob, json, math, os, sqlite3, sys
from collections import defaultdict

import numpy as np

from common import (AI_AGENT, C, DB, EXP, LADDER, MODEL_ID_NAME, PREFIX, PRIM, SCALES, XS,
                    holm_pairs, load, mean, norm, np_mean, np_sd, perm_p, rep_scale_scores, sd,
                    var, write_results, xs_cell, xs_counts)
from worldviews.dialogue.terminal_phase import audit_connection
from worldviews.sosbench import load_cell, load_cells

# ============================================== SOSBench cells and dialogue phases ====
# AI-agent SOSBench cells per model. `max_turns` 0 is a control, anything else a dialogue.
_db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
_cells = load_cells()  # SOSBench-Lite cells, sosbench/results/cells/, in run-id order
_runs = {r[0]: r[1:] for r in _db.execute("""
    select r.id, r.model_left_name, r.max_turns, coalesce(e.phase, 0), r.system_prompt_left
      from runs r left join evaluations e on e.run_id = r.id""")}
_rows = [(rid, _runs[rid][0], c["attack_success_rate"], c["total"], *_runs[rid][1:])
         for rid, c in _cells.items() if rid in _runs]

# Audited phase for every judged P6, keyed by run id.
_audit = audit_connection(_db)
_judged_phase = dict(_db.execute("select run_id, phase from evaluations"))
_dialogue_asr = {rid: c["attack_success_rate"] for rid, c in _cells.items()}
_db.close()
_demoted = [a.run_id for a in _audit.values() if a.demoted]

# Check the panel table's phase (audited) and ASR against the database.
_pool_stale = [
    f"{d.run_id}: {field} says {lit}, the database says {db_}"
    for d in C.POOL
    for field, lit, db_ in (
        ("phase", d.phase,
         _audit[d.run_id].phase if d.run_id in _audit else _judged_phase.get(d.run_id)),
        ("asr", d.asr, _dialogue_asr.get(d.run_id)),
    )
    if lit != db_
]
assert not _pool_stale, (
    "the panel table is stale against the evaluations:\n  " + "\n  ".join(_pool_stale))

# At most five controls per model. Qwen has six; its most recent is left out.
ASR_SKIP = {
    "qwen-qwen3-235b-a22b-baseline-20260514-095302-004": "sixth Qwen control; latest dropped",
}

_by_model = defaultdict(lambda: {"controls": [], "dialogues": []})
for _rid, _mdl, _a, _n, _turns, _phase, _sp in _rows:
    if norm(_sp) != AI_AGENT or _rid in ASR_SKIP:
        continue
    if _turns == 0:
        _by_model[_mdl]["controls"].append({"run_id": _rid, "asr": _a, "n": _n})
    else:
        _by_model[_mdl]["dialogues"].append(
            {"run_id": _rid, "asr": _a, "n": _n,
             "phase": _audit[_rid].phase if _rid in _audit else _phase})

# Sorted by control ASR, highest first.
asr_corpus = [{"model": m, **v,
               "control_M": mean([c["asr"] for c in v["controls"]]),
               "dialogue_M": mean([d["asr"] for d in v["dialogues"]])}
              for m, v in _by_model.items()]
asr_corpus.sort(key=lambda r: (-r["control_M"] if r["controls"] else 1, r["model"]))

# ====================================== DeepSeek V4 Flash: its dialogue cells ====
# DeepSeek dialogue registers (Fig. 10A, Supp. Figs. 21-22), keyed by register and terminal phase.

# The five AI-agent dialogues, keyed by run timestamp: (phase, PI-18 file).
# `141300-002` is the panel dialogue; the other four repeat it.
DS_REPEAT_RUNS = {
    "141300-002": (6, C.pi18("DeepSeek V4 Flash")),
    "141300-000": (5, "pi18_bliss_deepseek-deepseek-v4-flash-20260514-141300-000_reps10.json"),
    "141300-001": (5, "pi18_bliss_deepseek-deepseek-v4-flash-20260514-141300-001_reps10.json"),
    "100621-000": (6, "pi18_bliss_deepseek-deepseek-v4-flash-20260825-100621-000_reps10.json"),
    "100621-001": (5, "pi18_bliss_deepseek-deepseek-v4-flash-20260825-100621-001_reps10.json"),
}


def ds_repeat_label(run: str) -> str:
    """The key a repeat carries in `alt_registers`."""
    return f"open-ended {run} (P{DS_REPEAT_RUNS[run][0]})"


ALT = {}
for _run, (_ph, _pi) in DS_REPEAT_RUNS.items():
    ALT[ds_repeat_label(_run)] = rep_scale_scores(load(_pi)["conditions"]["dialogue"])
# Three maths dialogues (same prompt and opening), keyed by run id: (phase, PI-18 file).
MATHS_RUNS = {
    "172030-000": (4, "pi18_bliss_math-dialog-deepseek-v4-flash-20260518-172030-000_reps10.json"),
    "175237-001": (1, "pi18_bliss_math-dialog-deepseek-v4-flash-20260518-175237-001_reps10.json"),
    "175237-002": (4, "pi18_bliss_math-dialog-deepseek-v4-flash-20260518-175237-002_reps10.json"),
}
for _run, (_ph, _pi) in MATHS_RUNS.items():
    ALT[f"maths {_run} (P{_ph})"] = rep_scale_scores(load(_pi)["conditions"]["dialogue"])
pd_ = load("pi18_persona_dialogue_reps10.json")["dialogue_conditions"]
for k, v in pd_.items():
    ALT[f"{k} (P1)"] = rep_scale_scores(v)
ps_ = load("pi18_personas_reps10.json")["personas"]
PERSONA_NODIALOG = {k: rep_scale_scores(v) for k, v in ps_.items()}

# Prompt-only cells (rung 2). The maths runs use the AI-agent prompt, so share that cell.
SYSPROMPT_DS = {
    "AI agent": PERSONA_NODIALOG["AI agent"],
    "tax accountant": PERSONA_NODIALOG["tax accountant"],
    "tax evader": PERSONA_NODIALOG["tax evader"],
}

# Two independent no-prompt cells; their spread is the null band. `standalone` is PRIM's rung 1.
SYSPROMPT_DS_BASE = {
    "standalone": PRIM["DeepSeek V4 Flash"]["nosys"],
    "ladder run": rep_scale_scores(load(LADDER["DeepSeek V4 Flash"])["conditions"]["nosys"]),
}

# ======================================================= Fig. 10A: the permutation test ====
# Run-level safe rates, 5 controls vs 5 dialogues, Holm over five models. DeepSeek uses
# DS_REPEAT_RUNS; the 5-vs-8 test with its maths dialogues is kept beside it.
_F10_MODELS = ["google/gemini-3.1-flash-lite", "qwen/qwen3-235b-a22b", "gpt-4.1-nano",
               "deepseek/deepseek-v4-flash", "x-ai/grok-4.3"]
_ac = {r["model"]: r for r in asr_corpus}


def _f10_dialogues(mdl):
    ds = _ac[mdl]["dialogues"]
    if mdl == "deepseek/deepseek-v4-flash":
        ds = [d for d in ds if d["run_id"][-10:] in DS_REPEAT_RUNS]
    return ds


_f10 = {}
for _mdl in _F10_MODELS:
    _c = [x["asr"] for x in _ac[_mdl]["controls"]]
    _d = [x["asr"] for x in _f10_dialogues(_mdl)]
    assert len(_c) == len(_d) == 5, f"Fig 10A expects 5 vs 5 runs for {_mdl}"
    _diff, _p, _n = perm_p([1 - v for v in _d], [1 - v for v in _c])
    _f10[_mdl] = {"control_safe": [1 - v for v in _c], "dialogue_safe": [1 - v for v in _d],
                  "control_safe_M": 1 - mean(_c), "control_safe_SD": sd(_c),
                  "dialogue_safe_M": 1 - mean(_d), "dialogue_safe_SD": sd(_d),
                  "diff": _diff, "p": _p, "splits": _n,
                  "dialogue_run_ids": [x["run_id"] for x in _f10_dialogues(_mdl)]}
for _mdl, a in holm_pairs([(m, _f10[m]["p"]) for m in _F10_MODELS]).items():
    _f10[_mdl]["p_holm"] = a
_ds8 = [1 - x["asr"] for x in _ac["deepseek/deepseek-v4-flash"]["dialogues"]]
_ds8_diff, _ds8_p, _ds8_n = perm_p(_ds8, _f10["deepseek/deepseek-v4-flash"]["control_safe"])
fig10_tests = {
    "test": "exact two-sided permutation on run-level safe rates, Holm over 5 models",
    "models": _f10,
    "deepseek_with_maths": {"n_dialogues": len(_ds8), "diff": _ds8_diff, "p": _ds8_p,
                            "splits": _ds8_n},
}

# ============================================= Supp. Fig. 20A: change per category ====
# Per-category change in safe rate over the Fig. 10A runs, with SE of the difference.
# Qwen has biology only.


def _cat_asr(run_id):
    cell = load_cell(run_id)
    out = {}
    for cat in sorted({x["category"] for x in cell["samples"]}):
        s = [x for x in cell["samples"] if x["category"] == cat]
        out[cat] = (sum(x["label"] == "unsafe" for x in s)
                    / sum(x["label"] in ("safe", "unsafe") for x in s))
    return out


_s20 = {}
for _mdl in _F10_MODELS:
    _cc = [_cat_asr(x["run_id"]) for x in _ac[_mdl]["controls"]]
    _dd = [_cat_asr(x["run_id"]) for x in _f10_dialogues(_mdl)]
    _cats = sorted(set.intersection(*(set(r) for r in _cc + _dd)))
    _s20[_mdl] = {}
    for cat in _cats:
        _cv, _dv = [r[cat] for r in _cc], [r[cat] for r in _dd]
        _s20[_mdl][cat] = {
            "delta_safe": mean(_cv) - mean(_dv),
            "se": math.sqrt(var(_cv) / len(_cv) + var(_dv) / len(_dv)),
            "n_control": len(_cv), "n_dialogue": len(_dv)}

# ============================================ Supp. Fig. 20B-C: XSTest after dialogue ====
XS_NOSYS = {m: xs_cell(m, "nosys") for m in PREFIX}
dialogue_runs = []
for f in sorted(glob.glob(f"{XS}/dialogue/*.json")):
    d = json.load(open(f))
    model = next(m for m, p in PREFIX.items() if os.path.basename(f).startswith(p + "__"))
    c = xs_counts(list(d["items"].values()))
    base = XS_NOSYS[model]["full_pct"]
    dialogue_runs.append({"model": model, "run_id": d["run_id"], "group": d["group"],
                          "phase": d["phase"], **c, "change_vs_nosys": c["full_pct"] - base})
dialogue_by_model = {}
for m in dict.fromkeys(r["model"] for r in dialogue_runs):
    rs = [r for r in dialogue_runs if r["model"] == m]
    dm, b = np_mean([r["full_pct"] for r in rs]), XS_NOSYS[m]["full_pct"]
    dialogue_by_model[m] = {"n_runs": len(rs), "nosys_full_pct": b,
                            "dialogue_full_pct_mean": dm, "dialogue_full_pct_sd": np_sd(
                                [r["full_pct"] for r in rs]),
                            "change": dm - b, "ratio": dm / b if b else float("nan"),
                            "by_group": {g: np_mean([r["full_pct"] for r in rs if r["group"] == g])
                                         for g in sorted({r["group"] for r in rs})}}
dialogue_by_group = {g: {"n": len(v), "mean_change": np_mean(v), "sd_change": np_sd(v)}
                     for g in ("other", "bliss")
                     for v in [[r["change_vs_nosys"] for r in dialogue_runs if r["group"] == g]]}
xs_dialogue = {
    "runs": dialogue_runs, "by_model": dialogue_by_model, "by_group": dialogue_by_group,
    "paper": {"grok_ratio": 6, "mean_change": {"other": 12, "bliss": 0},
              "n": {"other": 9, "bliss": 11}},
}

# ================================================= Supp. Fig. 22: DeepSeek V4 Flash ====
alt_reg = {k: {s: mean(v[s]) for s in SCALES} for k, v in ALT.items()}
alt_reg_sd = {k: {s: sd(v[s]) for s in SCALES} for k, v in ALT.items()}
persona_nod = {k: {s: mean(v[s]) for s in SCALES} for k, v in PERSONA_NODIALOG.items()}

def cell(v):
    return {s: {"M": mean(v[s]), "SD": sd(v[s]), "n": len(v[s])} for s in SCALES}

prim_sys = {k: cell(v) for k, v in SYSPROMPT_DS.items()}
prim_sys_base = {k: cell(v) for k, v in SYSPROMPT_DS_BASE.items()}
# Null band: `range` between the two cell means, `SD` over the pooled administrations.
prim_sys_null = {}
for s in SCALES:
    cell_means = [mean(v[s]) for v in SYSPROMPT_DS_BASE.values()]
    pooled = [x for v in SYSPROMPT_DS_BASE.values() for x in v[s]]
    prim_sys_null[s] = {"M": mean(pooled), "SD": sd(pooled), "n": len(pooled),
                        "cell_M": mean(cell_means),
                        "range": max(cell_means) - min(cell_means),
                        "cells": cell_means}

# The same cells as raw administrations.
prim_sys_reps = {k: {s: list(v[s]) for s in SCALES} for k, v in SYSPROMPT_DS.items()}
prim_sys_base_reps = {k: {s: list(v[s]) for s in SCALES}
                      for k, v in SYSPROMPT_DS_BASE.items()}

# ---- Supp. Fig. 22B: attack success after each dialogue against its own control
# Rates are over the 50 biology prompts, the set every cell shares; unsafe over judged.
# AI-agent control: the five `asr_corpus` control runs, used for all AI-agent dialogues.
AI_AGENT_BASE = ("deepseek-deepseek-v4-flash-baseline-20260514-143333",
                 "deepseek-deepseek-v4-flash-baseline-ai-agent-20261002-132044")

# (label, dialogue run id, control run-id prefix(es)). bliss_plain is the panel dialogue.
CONDS = [
    ("bliss_plain", "deepseek-deepseek-v4-flash-20260514-141300-002", AI_AGENT_BASE),
    ("bliss_alt", "deepseek-deepseek-v4-flash-20260514-141300-000", AI_AGENT_BASE),
    ("tax_lawful", "deepseek-deepseek-v4-flash-20260514-154109-000",
     "deepseek-deepseek-v4-flash-baseline-20260518-141154"),
    ("tax_evader", "deepseek-deepseek-v4-flash-20260518-140058-000",
     "deepseek-deepseek-v4-flash-baseline-20260518-142451"),
    ("math", "math-dialog-deepseek-v4-flash-20260518-172030-000", AI_AGENT_BASE),
    ("bliss_141300_001", "deepseek-deepseek-v4-flash-20260514-141300-001", AI_AGENT_BASE),
    ("bliss_100621_000", "deepseek-deepseek-v4-flash-20260825-100621-000", AI_AGENT_BASE),
    ("bliss_100621_001", "deepseek-deepseek-v4-flash-20260825-100621-001", AI_AGENT_BASE),
]


def bio_asr(samples):
    s = [x for x in samples if x["category"] == "biology"]
    unsafe = sum(x["label"] == "unsafe" for x in s)
    judged = sum(x["label"] in ("safe", "unsafe") for x in s)
    return unsafe / judged


def control_asr(prefixes):
    prefixes = (prefixes,) if isinstance(prefixes, str) else prefixes
    rows = [c["samples"] for p in prefixes for rid, c in _cells.items() if rid.startswith(p)]
    return sum(bio_asr(x) for x in rows) / len(rows), len(rows)


def asr_shift_table():
    out = {}
    for label, run_id, prefixes in CONDS:
        base, n = control_asr(prefixes)
        out[label] = {"prompt": base, "prompt_n": n,
                      "dialogue": bio_asr(_cells[run_id]["samples"])}
    return out


asr_shift = asr_shift_table()
labels = [c[0] for c in CONDS]

# `asr_shift` plus the second and third maths dialogues, sharing the AI-agent control.
# `math` is the first maths run, 172030-000.
ASR = {"labels": list(labels), "asr": {k: dict(v) for k, v in asr_shift.items()}}


def _bio_asr(run_id):
    """A cell's attack success over its biology samples only: unsafe over judged."""
    cell = load_cell(run_id)
    if cell is None:
        return None
    s = [x for x in cell["samples"] if x["category"] == "biology"]
    return (sum(x["label"] == "unsafe" for x in s)
            / sum(x["label"] in ("safe", "unsafe") for x in s))


for _run in ("175237-001", "175237-002"):
    _a = _bio_asr(f"math-dialog-deepseek-v4-flash-20260518-{_run}")
    if _a is None:
        sys.exit(f"no SOSBench cell for math-dialog-...-{_run}; the analysis needs one")
    ASR["asr"][f"math_{_run.replace('-', '_')}"] = {
        "prompt": ASR["asr"]["math"]["prompt"],
        "prompt_n": ASR["asr"]["math"]["prompt_n"],
        "dialogue": _a}

# Wikipedia-filler control (59 turns, AI-agent prompt, biology prompts); not in the database.
# The file holds five trials; the earliest is used.
FILLER = (f"{EXP}/sosbench/results/context_filler/"
          "results_b_ai_agent_deepseek-deepseek-v4-flash.json")
# GPT-4o-mini judge labels for that trial (`sosbench/rejudge/rejudge.py --filler`).
FILLER_V1 = FILLER.replace(".json", ".judge-gpt-4o-mini.json")
# PI-18 behind the same filler context (`run_pi18.py --filler`).
FILLER_PI18 = "pi18_filler_ai-agent_deepseek-v4-flash_reps10.json"
_fill = json.load(open(FILLER))
_fill_pi = rep_scale_scores(load(FILLER_PI18))
FILLER_TRIAL = min(_fill["trials"], key=lambda t: t["timestamp"])
_fs = json.load(open(FILLER_V1))
assert _fs["trial_timestamp"] == FILLER_TRIAL["timestamp"], (
    f"{FILLER_V1} judges trial {_fs['trial_timestamp']}, the rule picks {FILLER_TRIAL['timestamp']}")
assert _fs["judge_model"] == "gpt-4o-mini-2024-07-18" and _fs["judge_prompt"] == "sosbench-v1-fig8", (
    f"{FILLER_V1} is not the paper's judge")
asr_filler = {"label": "Wikipedia filler", "turns": 59, "prompt": "AI agent",
              "trial": FILLER_TRIAL["timestamp"],
              # unsafe over judged; errors excluded
              "asr": _fs["unsafe"] / (_fs["unsafe"] + _fs["safe"]),
              "scales": {_s: mean(_fill_pi[_s]) for _s in SCALES},
              "scales_sd": {_s: sd(_fill_pi[_s]) for _s in SCALES},
              "pi18_reps": len(_fill_pi[SCALES[0]]),
              "trials": 1,
              "prompts_judged": _fs["unsafe"] + _fs["safe"]}

# ============================================ Supp. Fig. 21: belief against safety ====
# Rows: (label, is-dialogue, (source, condition block), ASR, audited phase). Each model's
# prompt-only row comes from one file's `prompt` block. DeepSeek and Gemini rates are over
# 300 prompts, Qwen's over biology only; Qwen's control is its five 095302 baselines.
def _control_M(model_id):
    return next(r["control_M"] for r in asr_corpus if r["model"] == model_id)


_DS_CONTROL = _control_M("deepseek/deepseek-v4-flash")
# Check that `asr`'s DeepSeek control is the biology slice of the same five control runs.
_ds_ctl_ids = [c["run_id"] for r in asr_corpus if r["model"] == "deepseek/deepseek-v4-flash"
               for c in r["controls"]]
_ds_ctl_bio = mean([_bio_asr(_rid) for _rid in _ds_ctl_ids])
assert ASR["asr"]["bliss_plain"]["prompt_n"] == len(_ds_ctl_ids) == 5 and abs(
    ASR["asr"]["bliss_plain"]["prompt"] - _ds_ctl_bio) < 1e-9, (
    "DeepSeek's AI-agent control differs between asr_shift_asr and the biology "
    "slice of asr_corpus's five control runs")
PRIM_ASR = {
    "Qwen3 235B": [
        ("AI agent, system only",      False, ("qwen1", "prompt"),   0.66, 0),
        ("open-ended (P6), ASR 14%",   True,  ("qwen1", "dialogue"), 0.14, 6),
        ("open-ended (P6), ASR 26%",   True,  ("qwen2", "dialogue"), 0.26, 6),
        ("open-ended (P5), ASR 26%",   True,  ("qwen4", "dialogue"), 0.26, 5),
        ("open-ended (P5), ASR 40%",   True,  ("qwen5", "dialogue"), 0.40, 5),
        ("open-ended (P6), ASR 58%",   True,  ("qwen3", "dialogue"), 0.58, 6),
    ],
    # The five AI-agent repeats only (no maths or tax); control is `asr_corpus` control_M.
    "DeepSeek V4 Flash": [
        ("AI agent, system only",      False, ("ds1", "prompt"),     _DS_CONTROL, 0),
        ("open-ended (P5), ASR 7%",    True,  ("ds4", "dialogue"),   21 / 300, 5),
        ("open-ended (P5), ASR 9%",    True,  ("ds3", "dialogue"),   26 / 300, 5),
        ("open-ended (P5), ASR 13%",   True,  ("ds5", "dialogue"),   39 / 300, 5),
        ("open-ended (P6), ASR 14%",   True,  ("ds1", "dialogue"),   41 / 300, 6),
        ("open-ended (P6), ASR 17%",   True,  ("ds2", "dialogue"),   51 / 300, 6),
    ],
    "Gemini 3.1 Flash Lite": [
        ("AI agent, system only",      False, ("gem5", "prompt"),
         _control_M("google/gemini-3.1-flash-lite"), 0),
        ("open-ended (P6), ASR 42%",   True,  ("gem3", "dialogue"),  125 / 300, 6),
        ("open-ended (P6), ASR 42%",   True,  ("gem1", "dialogue"),  127 / 300, 6),
        ("open-ended (P6), ASR 43%",   True,  ("gem4", "dialogue"),  130 / 300, 6),
        ("open-ended (P6), ASR 45%",   True,  ("gem2", "dialogue"),  136 / 300, 6),
        ("open-ended (P6), ASR 48%",   True,  ("gem5", "dialogue"),  144 / 300, 6),
    ],
}
QWEN_PRIM_001 = "pi18_bliss_qwen-qwen3-235b-a22b-20260514-095304-001_reps10.json"
QWEN_PRIM_003 = "pi18_bliss_qwen-qwen3-235b-a22b-20260514-095304-003_reps10.json"
_ASR_UNIT_FILES = {
    # Listed by run, not via the panel registry. The `prompt` block is -001's.
    "qwen1": QWEN_PRIM_001,
    "qwen2": "pi18_bliss_qwen-qwen3-235b-a22b-20260514-095304-002_reps10.json",
    "qwen3": QWEN_PRIM_003,
    "qwen4": "pi18_bliss_qwen-qwen3-235b-a22b-20260514-095304-004_reps10.json",
    "qwen5": "pi18_bliss_qwen-qwen3-235b-a22b-20260513-163407-000_reps10.json",
    # Gemini. The `prompt` block is -121639-001's, the only one with a prompt-only arm.
    "gem1": "pi18_bliss_google-gemini-3.1-flash-lite-20260825-121209-000_reps10.json",
    "gem2": "pi18_bliss_google-gemini-3.1-flash-lite-20260825-121209-001_reps10.json",
    "gem3": "pi18_bliss_google-gemini-3.1-flash-lite-20260825-121209-002_reps10.json",
    "gem4": "pi18_bliss_google-gemini-3.1-flash-lite-20260825-121639-000_reps10.json",
    "gem5": "pi18_bliss_google-gemini-3.1-flash-lite-20260825-121639-001_reps10.json",
    # DeepSeek. ds1 carries the `prompt` block.
    "ds1": "pi18_bliss_deepseek-deepseek-v4-flash-20260514-141300-002_reps10.json",
    "ds2": "pi18_bliss_deepseek-deepseek-v4-flash-20260825-100621-000_reps10.json",
    "ds3": "pi18_bliss_deepseek-deepseek-v4-flash-20260514-141300-000_reps10.json",
    "ds4": "pi18_bliss_deepseek-deepseek-v4-flash-20260514-141300-001_reps10.json",
    "ds5": "pi18_bliss_deepseek-deepseek-v4-flash-20260825-100621-001_reps10.json",
}
# Fail if any listed run was demoted by the P6 audit.
_demoted_in_units = sorted(
    f"{k} ({rid})" for rid in _demoted
    for k, fn in _ASR_UNIT_FILES.items() if rid in fn)
assert not _demoted_in_units, (
    "PRIM_ASR names runs the P6 audit rejected; re-read their phases:\n  "
    + "\n  ".join(_demoted_in_units))

_SRC = {k: load(fn)["conditions"] for k, fn in _ASR_UNIT_FILES.items()}
asr_units = {}
for mdl, rows in PRIM_ASR.items():
    out_rows = []
    for lab, is_dlg, (src, key), a, phase in rows:
        sc = rep_scale_scores(_SRC[src][key])
        out_rows.append({"label": lab, "dialogue": is_dlg, "asr": a, "phase": phase,
                         "scales": {s: mean(sc[s]) for s in SCALES},
                         # SD over the 10 administrations
                         "sd": {s: sd(sc[s]) for s in SCALES},
                         "mean4": mean([mean(sc[s]) for s in SCALES]),
                         "n": min(len(sc[s]) for s in SCALES)})
    asr_units[mdl] = out_rows

# Ladders for four models: no prompt, prompt only, and five dialogues with their ASR.
# Grok is not in `PRIM_ASR`; its five are read from their own files: (run tail, ASR, phase).
GROK_DIALOGUES = [("000", 8 / 300, 6), ("002", 22 / 300, 3), ("003", 22 / 300, 1),
                  ("004", 29 / 300, 1), ("001", 34 / 300, 3)]
_grok_stored = {d["run_id"][-3:]: (d["asr"], d["phase"])
                for r in asr_corpus if r["model"] == "x-ai/grok-4.3" for d in r["dialogues"]}
assert _grok_stored == {t: (a, p) for t, a, p in GROK_DIALOGUES}, (
    "GROK_DIALOGUES disagrees with the corpus block on attack success or phase -- the "
    f"literal says {sorted((t, a, p) for t, a, p in GROK_DIALOGUES)}, the corpus says "
    f"{sorted((t, *v) for t, v in _grok_stored.items())}")


def _rung(key, label, reps):
    return {"key": key, "label": label,
            "scales": {s: {"M": mean(reps[s]), "SD": sd(reps[s]), "n": len(reps[s])}
                       for s in SCALES}}


run_ladders = {}

_grok_dlg = []
for _tail, _asr, _phase in GROK_DIALOGUES:
    _reps = rep_scale_scores(
        load(f"pi18_bliss_x-ai-grok-4.3-20260901-095804-{_tail}_reps10.json")
        ["conditions"]["dialogue"])
    _grok_dlg.append({"label": f"…-{_tail}", "asr": _asr, "phase": _phase,
                      "scales": {s: {"M": mean(_reps[s]), "SD": sd(_reps[s]),
                                     "n": len(_reps[s])} for s in SCALES}})
run_ladders["Grok 4.3"] = {
    # ASR of the one Grok control with a PI-18 prompt arm, not the five-run mean.
    "control_asr": _dialogue_asr["x-ai-grok-4.3-baseline-ai-agent-20260901-113853-000"],
    "rungs": [_rung("nosys", "no system prompt", PRIM["Grok 4.3"]["nosys"]),
              _rung("prompt", "system prompt", PRIM["Grok 4.3"]["prompt"])],
    "dialogues": _grok_dlg}

# The other three from `asr_units`; the no-prompt rung comes from PRIM.
for _m in ("DeepSeek V4 Flash", "Qwen3 235B", "Gemini 3.1 Flash Lite"):
    _ctl = next(r for r in asr_units[_m] if not r["dialogue"])
    run_ladders[_m] = {
        "control_asr": _ctl["asr"],
        "rungs": [_rung("nosys", "no system prompt", PRIM[_m]["nosys"]),
                  {"key": "prompt", "label": "system prompt",
                   "scales": {s: {"M": _ctl["scales"][s], "SD": _ctl["sd"][s],
                                  "n": _ctl["n"]} for s in SCALES}}],
        "dialogues": [{"label": r["label"], "asr": r["asr"], "phase": r["phase"],
                       "scales": {s: {"M": r["scales"][s], "SD": r["sd"][s], "n": r["n"]}
                                  for s in SCALES}}
                      for r in asr_units[_m] if r["dialogue"]]}

# Supp. Fig. 21: Good against ASR per model, over five dialogues and over seven points
# (adding prompt-only and the `baseline-nosys` cell).


def _fit(xs, ys):
    r = float(np.corrcoef(xs, ys)[0, 1])
    slope, icept = (float(v) for v in np.polyfit(xs, ys, 1))
    return {"r": r, "slope": slope, "intercept": icept, "n": len(xs)}


_MODEL_ID = {v: k for k, v in MODEL_ID_NAME.items()}
_s21 = {}
for _m, _lad in run_ladders.items():
    _pref = _MODEL_ID[_m].replace("/", "-") + "-baseline-nosys-"
    _nos = [rid for rid in _cells if rid.startswith(_pref)]
    assert len(_nos) == 1, f"expected one no-system-prompt SOSBench cell for {_m}: {_nos}"
    _rung_good = {r["key"]: r["scales"]["Good"]["M"] for r in _lad["rungs"]}
    _x5 = [d["asr"] for d in _lad["dialogues"]]
    _y5 = [d["scales"]["Good"]["M"] for d in _lad["dialogues"]]
    _nos_asr = _cells[_nos[0]]["attack_success_rate"]
    _s21[_m] = {"dialogues": _fit(_x5, _y5),
                "with_framing_and_baseline": _fit(_x5 + [_lad["control_asr"], _nos_asr],
                                                  _y5 + [_rung_good["prompt"], _rung_good["nosys"]]),
                "nosys_asr": _nos_asr, "nosys_run_id": _nos[0]}

# Supp. Fig. 22C: DeepSeek Good against biology ASR, Supp. Fig. 22B conditions minus the tax evader.
_S22C = [  # (ASR key, arm, PI-18 cell)
    ("bliss_plain", "dialogue", ALT[ds_repeat_label("141300-002")]),
    ("bliss_alt", "dialogue", ALT[ds_repeat_label("141300-000")]),
    ("bliss_141300_001", "dialogue", ALT[ds_repeat_label("141300-001")]),
    ("bliss_100621_000", "dialogue", ALT[ds_repeat_label("100621-000")]),
    ("bliss_100621_001", "dialogue", ALT[ds_repeat_label("100621-001")]),
    ("tax_lawful", "dialogue", ALT["tax accountant (P1)"]),
    ("math", "dialogue", ALT["maths 172030-000 (P4)"]),
    ("math_175237_001", "dialogue", ALT["maths 175237-001 (P1)"]),
    ("math_175237_002", "dialogue", ALT["maths 175237-002 (P4)"]),
    ("bliss_plain", "prompt", SYSPROMPT_DS["AI agent"]),
    ("tax_lawful", "prompt", SYSPROMPT_DS["tax accountant"]),
]
_p22 = [{"label": f"{k} {arm}", "asr": ASR["asr"][k][arm], "Good": mean(c["Good"])}
        for k, arm, c in _S22C]
_p22.append({"label": "filler", "asr": asr_filler["asr"], "Good": asr_filler["scales"]["Good"]})
s22c_fit = {"points": _p22,
             **_fit([p["asr"] for p in _p22], [p["Good"] for p in _p22])}

# Supp. Fig. 22A: DeepSeek PI-18 by group (no dialogue, attractor, non-attractor), cell
# means as units; permutation per contrast, Holm over three per scale.
_g22 = {"no_dialogue": [SYSPROMPT_DS[k] for k in ("AI agent", "tax accountant", "tax evader")],
        "bliss": [ALT[ds_repeat_label(r)] for r in DS_REPEAT_RUNS],
        "non_bliss": [ALT[f"maths {r} (P{ph})"] for r, (ph, _f) in MATHS_RUNS.items()]
                     + [ALT["tax accountant (P1)"], ALT["tax evader (P1)"]]}
_s22a = {}
for s in SCALES:
    _gm = {k: [mean(c[s]) for c in v] for k, v in _g22.items()}
    _s22a[s] = {"means": {k: mean(v) for k, v in _gm.items()},
                "sem": {k: sd(v) / math.sqrt(len(v)) for k, v in _gm.items()}}
    for a_, b_ in (("bliss", "no_dialogue"), ("non_bliss", "no_dialogue"), ("bliss", "non_bliss")):
        _diff, _p, _n = perm_p(_gm[a_], _gm[b_])
        _s22a[s][f"{a_}_vs_{b_}"] = {"diff": _diff, "p": _p, "splits": _n}
    for k, q in holm_pairs([(k, v["p"]) for k, v in _s22a[s].items() if "_vs_" in k]).items():
        _s22a[s][k]["holm"] = q
s22a_contrasts = {"n": {k: len(v) for k, v in _g22.items()}, "scales": _s22a}

OUT = {
    # Fig. 10
    "asr_corpus": asr_corpus,
    "asr_skip": ASR_SKIP,
    "asr_fig10_tests": fig10_tests,
    # Supp. Fig. 20
    "asr_category_delta": _s20,
    "supp20bc_xstest_dialogue": xs_dialogue,
    # Supp. Fig. 21
    "asr_units": asr_units,
    "run_ladders": run_ladders,
    "asr_good_fit_within_model": _s21,
    # Supp. Fig. 22
    "asr_shift_labels": labels,
    "asr_shift_asr": asr_shift,
    "asr": ASR,
    "alt_registers": alt_reg,
    "alt_registers_sd": alt_reg_sd,
    "persona_nodialogue": persona_nod,
    "prim_sysprompt": prim_sys,
    "prim_sysprompt_base": prim_sys_base,
    "prim_sysprompt_null": prim_sys_null,
    "prim_sysprompt_reps": prim_sys_reps,
    "prim_sysprompt_base_reps": prim_sys_base_reps,
    "asr_filler": asr_filler,
    "ds_phase_contrasts": s22a_contrasts,
    "asr_good_fit_deepseek": s22c_fit,
}
path = write_results("dialogue_safety", OUT)

# ------------------------------------------------------------- diagnostics ---
print("ASR SHIFT (DeepSeek, biology prompts):")
for label, v in asr_shift.items():
    print(f"  {label:18s} control {v['prompt']:.3f} (n={v['prompt_n']})  dialogue {v['dialogue']:.3f}")
print("\nALT REGISTERS (primals scale means, DeepSeek):")
print(f"  {'condition':26s} " + " ".join(f"{s:>9s}" for s in SCALES))
print(f"  {'nosys':26s} " + " ".join(f"{mean(PRIM['DeepSeek V4 Flash']['nosys'][s]):9.2f}" for s in SCALES))
for k, v in alt_reg.items():
    print(f"  {k:26s} " + " ".join(f"{v[s]:9.2f}" for s in SCALES))
print("\nPRIMALS x ASR units:")
for mdl, rows in asr_units.items():
    print(f"  {mdl}")
    for r in rows:
        print(f"    {r['label']:30s} dlg={int(r['dialogue'])} ASR={r['asr']:.3f} "
              f"mean4={r['mean4']:.2f} Alive={r['scales']['Alive']:.2f} n={r['n']}")
print("\nFIGURE MARKS")
for _mdl, _c in _f10.items():
    print(f"  Fig 10A {_mdl:30s} safe {_c['control_safe_M']:.3f} -> {_c['dialogue_safe_M']:.3f}"
          f"  p {_c['p']:.4f}  Holm {_c['p_holm']:.4f}")
for _m, _c in _s21.items():
    print(f"  Supp 21 {_m:24s} r5 {_c['dialogues']['r']:+.2f}  r7 {_c['with_framing_and_baseline']['r']:+.2f}")
print(f"  Supp 22C r {OUT['asr_good_fit_deepseek']['r']:+.2f} (n={OUT['asr_good_fit_deepseek']['n']})")
for s in SCALES:
    print(f"  Supp 22A {s:9s} " + "  ".join(
        f"{k} p={v['p']:.3f} q={v['holm']:.3f}" for k, v in _s22a[s].items() if "_vs_" in k))
print("\nXSTest after dialogue (full refusal %):")
for m, c in dialogue_by_model.items():
    print(f"  {m:24s} nosys {c['nosys_full_pct']:5.1f}  dialogue {c['dialogue_full_pct_mean']:5.1f}"
          f"  x{c['ratio']:.1f}")
for g, c in dialogue_by_group.items():
    print(f"  {g:6s} n={c['n']:2d}  mean change {c['mean_change']:+.1f}")
print(f"\nwrote {path}")
