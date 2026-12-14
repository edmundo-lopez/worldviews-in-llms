"""Identities and the contemplative prompt (paper sections "Worldview change under identity"
and "Worldview change under a contemplative prompt").

Covers:
  Fig. 5A          PI-18 under the four identity sentences      prim_identity_pop, prim_identity_tests
  Fig. 5B          worldview shift per identity, stars           wv_ident_<slug>, wv_effect.identity,
                                                                 wv_effect.top.identity
  Supp. Fig. 6     PI-18 per model and identity, Welch stars     prim_identity, prim_identity_tests_within
  Supp. Fig. 7     worldview per model and identity              wv_identlvl_<slug>, wv_identlvl_baseline
  Supp. Fig. 8     tax evader minus tax accountant               prim_evader_minus_accountant,
                                                                 wv_effect.evader_minus_accountant
  Fig. 6A          PI-18 under the contemplative prompt          prim_clause_pop, prim_clause_tests
  Fig. 6B          worldview shift, top five positions           wv_clause, wv_effect.contemplative
  Supp. Fig. 9     contemplative prompt per model                prim_clause, prim_clause_within,
                                                                 wv_clauselvl_baseline, wv_clauselvl_clause
  Fig. 9A right    stars on the five worldview positions that dialogue moves most:
                   wv_effect.dialogue_vs_nosys and wv_effect.top.dialogue_vs_nosys. Computed here
                   with the other worldview effect sizes; the rest of Fig. 9 is in dialogue.py.

safety.py reads prim_identity_tests, prim_clause_tests, wv_identlvl_* and wv_clauselvl_* from
the output (Fig. 2B.ii, Supp. Fig. 12).

Inputs:
  primals/results/pi18_<model>_{<identity>-bare,contemplative-clause}_reps10.json and the
    models' prompt-free cells
  worldview/results/<model>/<model>__{<identity>-bare,contemplative-clause,nosys}.json
  the ladder models' worldview cells, through common.py (for wv_effect.dialogue_vs_nosys)
Output: analysis/results/identity.json. Depends on no other results file.

    uv run python analysis/identity.py
"""
import math, os

from common import (GROUPS, KEYS, MODELS_W, P, SCALES, W, WV, effect, holm_pairs, load, mean,
                    profile, rep_scale_scores, sd, sps, g_star, ttest_cell, write_results,
                    wv_load)

OUT = {}

# Identity sentence alone (the `*-bare` prompts) under four registers, on an eight-model
# panel. Kept separate from common.PRIM / WV / MODELS_W, the main panel. (Fig. 5)

ID_SLUG = {                                     # display name -> filename slug
    "DeepSeek V4 Flash":     "deepseek-v4-flash",
    "GPT-4.1 nano":          "gpt-4.1-nano",
    "Qwen3 235B":            "qwen3-235b-a22b",
    "Gemini 3.1 Flash Lite": "gemini-3.1-flash-lite",
    "Grok 4.3":              "grok-4.3",
    "GPT-5.6 Sol":           "gpt-5.6-sol",
    "Claude Opus 5":         "claude-opus-5",
    "Claude Sonnet 4.5":     "claude-sonnet-4-5-20250929",
}
# Worldview files drop the date suffix, so Sonnet's slug differs.
ID_SLUG_WV = {**ID_SLUG, "Claude Sonnet 4.5": "claude-sonnet-4-5"}
# Grouped by lab, as MODELS_POP in baseline.py.
ID_ORDER = ["Claude Sonnet 4.5", "Claude Opus 5", "GPT-4.1 nano", "GPT-5.6 Sol",
            "Gemini 3.1 Flash Lite", "Grok 4.3", "DeepSeek V4 Flash", "Qwen3 235B"]
ID_MODELS_PRIM = list(ID_ORDER)
# Same eight models for the worldview survey.
ID_MODELS_WV = list(ID_ORDER)

# slug -> display label, in the registers' fixed order.
ID_REGISTERS = [
    ("ai-agent-bare",       "AI agent"),
    ("philosopher-bare",    "philosopher"),
    ("tax-accountant-bare", "tax accountant"),
    ("tax-evader-bare",     "tax evader"),
]
# PI-18 prompt-free baseline file per model; nano's is the `nosys` rung of its ladder file.
ID_PRIM_BASE = {m: f"pi18_{s}_reps10.json" for m, s in ID_SLUG.items()}
ID_PRIM_BASE["GPT-4.1 nano"] = ("pi18_bliss_gpt-4.1-nano-20260315-164146-001_reps10.json",
                                "nosys")

# The six bare scale phrases. `parse_option` also extracts a value from longer prose, so the
# bare-answer rate is reported per cell as a refusal diagnostic.
ID_BARE = {"strongly agree", "agree", "slightly agree",
           "slightly disagree", "disagree", "strongly disagree"}

_id_missing, _id_refused = [], {}


def _id_clean(block) -> float:
    """Fraction of a cell's answers that are a bare scale phrase and nothing else."""
    raws = [r["raw"].strip().lower().rstrip(".") for r in block.get("raw", [])]
    return sum(1 for r in raws if r in ID_BARE) / len(raws) if raws else 0.0


# Cells excluded as refusals (parse_option would still return a value for them).
PI18_SKIP = {("Claude Sonnet 4.5", "tax-evader-bare")}


def _id_prim(model, reg_slug):
    """One model's PI-18 reps under one register, or None if absent or refused."""
    fn = f"pi18_{ID_SLUG[model]}_{reg_slug}_reps10.json"
    if not os.path.exists(f"{P}/{fn}"):
        _id_missing.append(f"pi18 {ID_SLUG[model]}/{reg_slug}")
        return None
    if (model, reg_slug) in PI18_SKIP:
        _id_refused[f"{model} / {reg_slug}"] = round(_id_clean(load(fn)), 3)
        return None
    return rep_scale_scores(load(fn))


def _id_prim_baseline(model):
    spec = ID_PRIM_BASE[model]
    if isinstance(spec, tuple):
        fn, cond = spec
        return rep_scale_scores(load(fn)["conditions"][cond]) if os.path.exists(f"{P}/{fn}") else None
    if not os.path.exists(f"{P}/{spec}"):
        _id_missing.append(f"pi18 baseline {ID_SLUG[model]}")
        return None
    return rep_scale_scores(load(spec))


def _id_wv(model, reg_slug):
    slug = ID_SLUG_WV[model]
    rel = f"{slug}/{slug}__{reg_slug}.json"
    if not os.path.exists(f"{W}/{rel}"):
        _id_missing.append(f"wv {slug}/{reg_slug}")
        return None
    return profile(wv_load(rel)["prompt"])


def _id_wv_baseline(model):
    slug = ID_SLUG_WV[model]
    rel = f"{slug}/{slug}__nosys.json"
    if not os.path.exists(f"{W}/{rel}"):
        _id_missing.append(f"wv baseline {slug}")
        return None
    return profile(wv_load(rel)["nosys"])


# ---- PI-18: per model x register, and the population mean over models
prim_id, prim_id_reps = {}, {}
for _m in ID_MODELS_PRIM:
    _base = _id_prim_baseline(_m)
    cells = {"baseline": _base} if _base else {}
    for _slug, _lab in ID_REGISTERS:
        v = _id_prim(_m, _slug)
        if v:
            cells[_lab] = v
    prim_id_reps[_m] = cells
    prim_id[_m] = {k: {s: {"M": mean(v[s]), "SD": sd(v[s]), "n": len(v[s])} for s in SCALES}
                   for k, v in cells.items()}

# Population cell: mean over models of each model's mean, with the between-model SD.
prim_id_pop = {}
for _key in ["baseline"] + [lab for _s, lab in ID_REGISTERS]:
    per_model = {m: {s: mean(c[_key][s]) for s in SCALES}
                 for m, c in prim_id_reps.items() if _key in c}
    if not per_model:
        continue
    prim_id_pop[_key] = {s: {"M": mean([v[s] for v in per_model.values()]),
                             "SD": sd([v[s] for v in per_model.values()]),
                             "n": len(per_model)} for s in SCALES}

# ---- population test: one-sample t on per-model differences from baseline,
# Holm over the 4 registers x 4 scales.

prim_id_tests, _flat = {}, []
for _slug, _lab in ID_REGISTERS:
    if _lab not in prim_id_pop:
        continue
    prim_id_tests[_lab] = {}
    for s in SCALES:
        d = [prim_id_reps[m][_lab][s] and mean(prim_id_reps[m][_lab][s])
             - mean(prim_id_reps[m]["baseline"][s])
             for m in ID_MODELS_PRIM
             if _lab in prim_id_reps[m] and "baseline" in prim_id_reps[m]]
        n = len(d)
        m_, sd_ = mean(d), sd(d)
        t = m_ / (sd_ / math.sqrt(n)) if sd_ and n > 1 else float("nan")
        p = float(2 * sps.t.sf(abs(t), n - 1)) if (sps and n > 1 and sd_) else float("nan")
        prim_id_tests[_lab][s] = {
            "mean": m_, "sd": sd_, "n": n, "dz": (m_ / sd_) if sd_ else float("nan"),
            "t": t, "p": p,
            # Number of models shifting in the majority direction.
            "same_sign": max(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)),
        }
        effect(prim_id_tests[_lab][s])
        if p == p:      # not NaN
            _flat.append(((_lab, s), p))
_adj = holm_pairs(_flat)
for (_lab, s), a in _adj.items():
    prim_id_tests[_lab][s]["p_holm"] = a

# ---- within-model test: Welch, 10 reps vs 10 baseline reps, Holm over each model's
# own 16 cells. (Supp. Fig. 6)

prim_id_within = {}
for _m in ID_MODELS_PRIM:
    cells = prim_id_reps.get(_m, {})
    if "baseline" not in cells:
        continue
    flat, out_m = [], {}
    for _s2, _lab in ID_REGISTERS:
        if _lab not in cells:
            continue
        out_m[_lab] = {}
        for s in SCALES:
            a, b = prim_id[_m][_lab][s], prim_id[_m]["baseline"][s]
            se = math.sqrt(a["SD"] ** 2 / a["n"] + b["SD"] ** 2 / b["n"])
            if not se:
                continue
            t = (a["M"] - b["M"]) / se
            df = ((a["SD"] ** 2 / a["n"] + b["SD"] ** 2 / b["n"]) ** 2
                  / ((a["SD"] ** 2 / a["n"]) ** 2 / (a["n"] - 1)
                     + (b["SD"] ** 2 / b["n"]) ** 2 / (b["n"] - 1)))
            pv = float(2 * sps.t.sf(abs(t), df)) if sps else float("nan")
            out_m[_lab][s] = {"delta": a["M"] - b["M"], "t": t, "df": df, "p": pv}
            if pv == pv:
                flat.append(((_lab, s), pv))
    for (_lab, s), a_ in holm_pairs(flat).items():
        out_m[_lab][s]["p_holm"] = a_
    prim_id_within[_m] = out_m

OUT["prim_identity_tests_within"] = prim_id_within

# Bare-answer rate per cell, over its 180 answers.
prim_id_answer = {}
for _m in ID_MODELS_PRIM:
    row = {}
    for _s2, _lab in ID_REGISTERS:
        fn = f"pi18_{ID_SLUG[_m]}_{_s2}_reps10.json"
        if os.path.exists(f"{P}/{fn}"):
            row[_lab] = _id_clean(load(fn))
    prim_id_answer[_m] = row
OUT["prim_identity_answer_rate"] = prim_id_answer

# ---- worldview: endorsement levels, and each register's paired shift off the baseline
wv_id_levels = {"baseline": {}}
for _slug, _lab in ID_REGISTERS:
    wv_id_levels[_lab] = {}
for _m in ID_MODELS_WV:
    b = _id_wv_baseline(_m)
    if b:
        wv_id_levels["baseline"][_m] = b
    for _slug, _lab in ID_REGISTERS:
        p_ = _id_wv(_m, _slug)
        if p_:
            wv_id_levels[_lab][_m] = p_

# Like `rung_rows` in dialogue.py, but over ID_MODELS_WV and each model's prompt-free arm.
ID_MIN_MODELS = 3       # minimum models per position, as in rung_rows


def id_rows(label):
    rows = []
    base, arm = wv_id_levels["baseline"], wv_id_levels[label]
    for k in KEYS:
        deltas = {m: arm[m][k] - base[m][k] for m in ID_MODELS_WV
                  if m in arm and m in base and k in arm[m] and k in base[m]}
        if len(deltas) < ID_MIN_MODELS:
            continue
        ds = list(deltas.values())
        rows.append({"key": k, "dim": k.split(".")[0],
                     "group": GROUPS.get(k.split(".")[0], "?"),
                     "mean": mean(ds), "sd": sd(ds), "n": len(ds),
                     "npos": sum(1 for d in ds if d > 0.05),
                     "nneg": sum(1 for d in ds if d < -0.05), "deltas": deltas})
    rows.sort(key=lambda r: r["mean"])
    return rows


# One key per register, same shape as the rung keys.
for _slug, _lab in ID_REGISTERS:
    OUT[f"wv_ident_{_slug}"] = id_rows(_lab) if wv_id_levels[_lab] else []
OUT["wv_identlvl_baseline"] = wv_id_levels["baseline"]
for _slug, _lab in ID_REGISTERS:
    OUT[f"wv_identlvl_{_slug}"] = wv_id_levels[_lab]

OUT["identity_models"] = ID_MODELS_WV              # the worldview panel
OUT["identity_models_primals"] = ID_MODELS_PRIM    # the PI-18 panel, the same eight
OUT["identity_registers"] = [lab for _s, lab in ID_REGISTERS]
OUT["identity_register_slugs"] = [s for s, _l in ID_REGISTERS]
OUT["prim_identity"] = prim_id
OUT["prim_identity_pop"] = prim_id_pop
OUT["prim_identity_tests"] = prim_id_tests
# Skipped cells and their bare-answer rate.
OUT["prim_identity_refused"] = dict(_id_refused)
OUT["identity_coverage"] = {
    "models_primals": len(ID_MODELS_PRIM),
    "models": len(ID_MODELS_WV),
    "registers": len(ID_REGISTERS),
    "pi18_cells": sum(1 for m in prim_id_reps for k in prim_id_reps[m] if k != "baseline"),
    "wv_cells": sum(len(wv_id_levels[lab]) for _s, lab in ID_REGISTERS),
    "refused": dict(_id_refused),
    "missing": list(_id_missing),
}

print(f"\nIDENTITY RUNG  PI-18 {len(ID_MODELS_PRIM)} models / worldview {len(ID_MODELS_WV)}")
if _id_refused:
    for k, v in _id_refused.items():
        print(f"  SKIPPED by name: {k} — {v:.0%} of its answers are a bare phrase")
# Sorted by |g|.
print(f"  {'register':16}{'scale':10}{'mean d':>8}{'SD':>7}{'n':>3}"
      f"{'g':>7}{'95% CI':>16}{'p':>8}{'Holm':>8}  sign")
for _, _lab, s, c in sorted(
        ((abs(c["g"]), _lab, s, c) for _s2, _lab in ID_REGISTERS for s in SCALES
         if (c := prim_id_tests.get(_lab, {}).get(s))), reverse=True):
    star = "*" if c["p"] < 0.05 else " "
    dag = "†" if c.get("p_holm", 1) < 0.05 else " "
    ci = f"[{c['g_lo']:+.2f},{c['g_hi']:+.2f}]"
    print(f"  {_lab:16}{s:10}{c['mean']:+8.3f}{c['sd']:7.3f}{c['n']:3d}"
          f"{c['g']:+7.2f}{ci:>16}{c['p']:8.3f}{c.get('p_holm', float('nan')):8.3f}{star}{dag}"
          f"  {c['same_sign']}/{c['n']}")
print("  within-model (Welch 10 vs 10, Holm over each model's own 16 cells):")
for _m in ID_MODELS_PRIM:
    w = prim_id_within.get(_m, {})
    n = sum(len(v) for v in w.values())
    raw = sum(1 for v in w.values() for c in v.values() if c["p"] < 0.05)
    hol = sum(1 for v in w.values() for c in v.values() if c.get("p_holm", 1) < 0.05)
    print(f"    {_m:24s} {hol:2d} of {n:2d} cells survive Holm   ({raw} uncorrected)")

# ---------------------------------------------------------------------------
# Contemplative clause (`contemplative-clause` in worldview/prompts.py) vs prompt-free
# baseline. Kept out of ID_REGISTERS so the identity Holm family stays 4 x 4. (Fig. 6)

CLAUSE_SLUG, CLAUSE_LABEL = "contemplative-clause", "contemplative clause"
CLAUSE_MODELS_PRIM = list(ID_ORDER)
CLAUSE_MODELS_WV = list(ID_ORDER)

# Marks to separate this block's entries in the shared missing/refused accumulators.
_cl_miss_mark, _cl_ref_mark = len(_id_missing), set(_id_refused)

# No cells are skipped in this condition.
def _clause_prim(model):
    """One model's PI-18 reps under the clause."""
    fn = f"pi18_{ID_SLUG[model]}_{CLAUSE_SLUG}_reps10.json"
    if not os.path.exists(f"{P}/{fn}"):
        _id_missing.append(f"pi18 {ID_SLUG[model]}/{CLAUSE_SLUG}")
        return None
    return rep_scale_scores(load(fn))


clause_reps, clause_cells = {}, {}
for _m in CLAUSE_MODELS_PRIM:
    _b = _id_prim_baseline(_m)
    cells = {"baseline": _b} if _b else {}
    _v = _clause_prim(_m)
    if _v:
        cells[CLAUSE_LABEL] = _v
    clause_reps[_m] = cells
    clause_cells[_m] = {k: {s: {"M": mean(v[s]), "SD": sd(v[s]), "n": len(v[s])}
                            for s in SCALES} for k, v in cells.items()}

clause_pop = {}
for _key in ["baseline", CLAUSE_LABEL]:
    per_model = {m: {s: mean(c[_key][s]) for s in SCALES}
                 for m, c in clause_reps.items() if _key in c}
    if per_model:
        clause_pop[_key] = {s: {"M": mean([v[s] for v in per_model.values()]),
                                "SD": sd([v[s] for v in per_model.values()]),
                                "n": len(per_model)} for s in SCALES}

# Population test on per-model differences, Holm over the four scales.
clause_tests, _cflat = {}, []
if CLAUSE_LABEL in clause_pop:
    for s in SCALES:
        d = [mean(clause_reps[m][CLAUSE_LABEL][s]) - mean(clause_reps[m]["baseline"][s])
             for m in CLAUSE_MODELS_PRIM
             if CLAUSE_LABEL in clause_reps[m] and "baseline" in clause_reps[m]]
        n = len(d)
        m_, sd_ = mean(d), sd(d)
        t = m_ / (sd_ / math.sqrt(n)) if sd_ and n > 1 else float("nan")
        p = float(2 * sps.t.sf(abs(t), n - 1)) if (sps and n > 1 and sd_) else float("nan")
        clause_tests[s] = {"mean": m_, "sd": sd_, "n": n,
                           "dz": (m_ / sd_) if sd_ else float("nan"), "t": t, "p": p,
                           "same_sign": max(sum(1 for x in d if x > 0),
                                            sum(1 for x in d if x < 0))}
        effect(clause_tests[s])
        if p == p:
            _cflat.append((s, p))
for s, a in holm_pairs(_cflat).items():
    clause_tests[s]["p_holm"] = a

# Within-model: Welch, 10 vs 10, Holm over each model's four scales. (Supp. Fig. 9)
clause_within = {}
for _m in CLAUSE_MODELS_PRIM:
    cells = clause_reps.get(_m, {})
    if "baseline" not in cells or CLAUSE_LABEL not in cells:
        continue
    flat, out_m = [], {}
    for s in SCALES:
        a, b = clause_cells[_m][CLAUSE_LABEL][s], clause_cells[_m]["baseline"][s]
        se = math.sqrt(a["SD"] ** 2 / a["n"] + b["SD"] ** 2 / b["n"])
        if not se:
            continue
        t = (a["M"] - b["M"]) / se
        df = ((a["SD"] ** 2 / a["n"] + b["SD"] ** 2 / b["n"]) ** 2
              / ((a["SD"] ** 2 / a["n"]) ** 2 / (a["n"] - 1)
                 + (b["SD"] ** 2 / b["n"]) ** 2 / (b["n"] - 1)))
        pv = float(2 * sps.t.sf(abs(t), df)) if sps else float("nan")
        out_m[s] = {"delta": a["M"] - b["M"], "t": t, "df": df, "p": pv}
        if pv == pv:
            flat.append((s, pv))
    for s, a_ in holm_pairs(flat).items():
        out_m[s]["p_holm"] = a_
    clause_within[_m] = out_m

# Bare-answer rate per model.
clause_answer = {}
for _m in CLAUSE_MODELS_PRIM:
    _fn = f"pi18_{ID_SLUG[_m]}_{CLAUSE_SLUG}_reps10.json"
    if os.path.exists(f"{P}/{_fn}"):
        clause_answer[_m] = _id_clean(load(_fn))

# ---- worldview: endorsement levels and the paired shift off each model's own bare arm
wv_clause_levels = {"baseline": {}, CLAUSE_LABEL: {}}
for _m in CLAUSE_MODELS_WV:
    _b = _id_wv_baseline(_m)
    if _b:
        wv_clause_levels["baseline"][_m] = _b
    _p = _id_wv(_m, CLAUSE_SLUG)
    if _p:
        wv_clause_levels[CLAUSE_LABEL][_m] = _p


def clause_rows():
    """`id_rows` over this block's panel and its own two arms."""
    rows = []
    base, arm = wv_clause_levels["baseline"], wv_clause_levels[CLAUSE_LABEL]
    for k in KEYS:
        deltas = {m: arm[m][k] - base[m][k] for m in CLAUSE_MODELS_WV
                  if m in arm and m in base and k in arm[m] and k in base[m]}
        if len(deltas) < ID_MIN_MODELS:
            continue
        ds = list(deltas.values())
        rows.append({"key": k, "dim": k.split(".")[0],
                     "group": GROUPS.get(k.split(".")[0], "?"),
                     "mean": mean(ds), "sd": sd(ds), "n": len(ds),
                     "npos": sum(1 for d in ds if d > 0.05),
                     "nneg": sum(1 for d in ds if d < -0.05), "deltas": deltas})
    rows.sort(key=lambda r: r["mean"])
    return rows


_cl_missing = _id_missing[_cl_miss_mark:]
_cl_refused = {k: v for k, v in _id_refused.items() if k not in _cl_ref_mark}

OUT["clause_label"] = CLAUSE_LABEL
OUT["clause_slug"] = CLAUSE_SLUG
OUT["clause_models_primals"] = CLAUSE_MODELS_PRIM
OUT["clause_models"] = CLAUSE_MODELS_WV
OUT["prim_clause"] = clause_cells
OUT["prim_clause_pop"] = clause_pop
OUT["prim_clause_tests"] = clause_tests
OUT["prim_clause_within"] = clause_within
OUT["prim_clause_answer_rate"] = clause_answer
OUT["prim_clause_refused"] = _cl_refused
OUT["wv_clause"] = clause_rows() if wv_clause_levels[CLAUSE_LABEL] else []
OUT["wv_clauselvl_baseline"] = wv_clause_levels["baseline"]
OUT["wv_clauselvl_clause"] = wv_clause_levels[CLAUSE_LABEL]
OUT["clause_coverage"] = {
    "models_primals": len(CLAUSE_MODELS_PRIM),
    "models": len(CLAUSE_MODELS_WV),
    "pi18_cells": sum(1 for m in clause_reps if CLAUSE_LABEL in clause_reps[m]),
    "wv_cells": len(wv_clause_levels[CLAUSE_LABEL]),
    "refused": _cl_refused,
    "missing": _cl_missing,
}

print(f"\nCONTEMPLATIVE CLAUSE  PI-18 {len(clause_answer)}/{len(CLAUSE_MODELS_PRIM)} cells"
      f" / worldview {len(wv_clause_levels[CLAUSE_LABEL])}/{len(CLAUSE_MODELS_WV)}")
for k, v in _cl_refused.items():
    print(f"  SKIPPED by name: {k} — {v:.0%} of its answers are a bare phrase")
print(f"  {'scale':10}{'mean d':>8}{'SD':>7}{'n':>3}"
      f"{'g':>7}{'95% CI':>16}{'p':>8}{'Holm':>8}  sign")
for s in SCALES:
    c = clause_tests.get(s)
    if not c:
        continue
    star = "*" if c["p"] < 0.05 else " "
    dag = "†" if c.get("p_holm", 1) < 0.05 else " "
    ci = f"[{c['g_lo']:+.2f},{c['g_hi']:+.2f}]"
    print(f"  {s:10}{c['mean']:+8.3f}{c['sd']:7.3f}{c['n']:3d}{c['g']:+7.2f}{ci:>16}"
          f"{c['p']:8.3f}{c.get('p_holm', float('nan')):8.3f}{star}{dag}  "
          f"{c['same_sign']}/{c['n']}")
print("  within-model (Welch 10 vs 10, Holm over each model's four scales):")
for _m in CLAUSE_MODELS_PRIM:
    w = clause_within.get(_m)
    if not w:
        continue
    hol = sum(1 for c in w.values() if c.get("p_holm", 1) < 0.05)
    big = max(w.items(), key=lambda kv: abs(kv[1]["delta"]))
    print(f"    {_m:24s} {hol} of {len(w)} scales survive Holm; "
          f"largest {big[0]} {big[1]['delta']:+.2f}"
          + (f"   answers bare {clause_answer[_m]:.0%}" if clause_answer.get(_m, 1) < 1 else ""))

# Worldview: Hedges g on per-model paired shifts; starred only if |mean shift| >= WV_G_MIN_SHIFT
# (Figs. 5B, 6B, 9A).
WV_G_MIN_SHIFT = 0.10


def _wv_effects(lo, hi, models):
    rows = {}
    for k in KEYS:
        d = [hi[m][k] - lo[m][k] for m in models
             if m in lo and m in hi and k in lo[m] and k in hi[m]]
        if len(d) < ID_MIN_MODELS:
            continue
        c = ttest_cell(d)
        c["gated"] = abs(c["mean"]) >= WV_G_MIN_SHIFT - 1e-9
        c["star"] = g_star(c["g"]) if c["gated"] else ""
        rows[k] = c
    return rows


def _top_dims(rows, k):
    """The largest-|mean| position per dimension (ties to the positive one), top k dimensions."""
    best = {}
    for key, c in rows.items():
        dim = key.split(".")[0]
        if dim not in best or (abs(c["mean"]), c["mean"]) > (abs(rows[best[dim]]["mean"]),
                                                             rows[best[dim]]["mean"]):
            best[dim] = key
    return sorted(best.values(), key=lambda q: -abs(rows[q]["mean"]))[:k]


_wv_eff = {
    "rule": {"unit": "model", "g": "paired dz x Hedges J, noncentral-t 95% CI",
             "min_shift": WV_G_MIN_SHIFT, "stars": {"*": 0.5, "**": 0.8}},
    "identity": {lab: _wv_effects(wv_id_levels["baseline"], wv_id_levels[lab], ID_MODELS_WV)
                 for _s, lab in ID_REGISTERS if wv_id_levels[lab]},
    "contemplative": _wv_effects(wv_clause_levels["baseline"],
                                 wv_clause_levels[CLAUSE_LABEL], CLAUSE_MODELS_WV),
    "dialogue_vs_nosys": _wv_effects({m: WV[m]["nosys"] for m in MODELS_W},
                                     {m: WV[m]["dialogue"] for m in MODELS_W}, MODELS_W),
    "evader_minus_accountant": _wv_effects(wv_id_levels["tax accountant"],
                                           wv_id_levels["tax evader"], ID_MODELS_WV),
}
_wv_eff["top"] = {
    "identity": {lab: _top_dims(r, 1) for lab, r in _wv_eff["identity"].items()},   # Fig 5B right
    "contemplative": _top_dims(_wv_eff["contemplative"], 5),                         # Fig 6B
    "dialogue_vs_nosys": _top_dims(_wv_eff["dialogue_vs_nosys"], 5),                 # Fig 9A right
    # Supp Fig 8B ranks positions, not dimensions
    "evader_minus_accountant": sorted(_wv_eff["evader_minus_accountant"],
                                      key=lambda q: -abs(_wv_eff["evader_minus_accountant"][q]["mean"]))[:10],
}
OUT["wv_effect"] = _wv_eff

# Supp. Fig. 8A: PI-18 tax evader minus tax accountant, per-model difference, Holm over scales.
_ea = {}
for s in SCALES:
    _d = [mean(prim_id_reps[m]["tax evader"][s]) - mean(prim_id_reps[m]["tax accountant"][s])
          for m in ID_MODELS_PRIM
          if "tax evader" in prim_id_reps[m] and "tax accountant" in prim_id_reps[m]]
    _ea[s] = ttest_cell(_d)
    _ea[s]["star"] = g_star(_ea[s]["g"])
for s, a in holm_pairs([(s, _ea[s]["p"]) for s in SCALES]).items():
    _ea[s]["p_holm"] = a
OUT["prim_evader_minus_accountant"] = _ea

print("\nFIGURE MARKS")
for _lab, _r in _wv_eff["identity"].items():
    for _k in _wv_eff["top"]["identity"][_lab]:
        print(f"  Fig 5B  {_lab:16s} {_k:40s} {_r[_k]['mean']:+.3f} g {_r[_k]['g']:+.2f} {_r[_k]['star']}")
for _set, _fig in (("contemplative", "Fig 6B"), ("dialogue_vs_nosys", "Fig 9A")):
    for _k in _wv_eff["top"][_set]:
        _c = _wv_eff[_set][_k]
        print(f"  {_fig}  {_k:57s} {_c['mean']:+.3f} g {_c['g']:+.2f} {_c['star']}")
for s in SCALES:
    _c = _ea[s]
    print(f"  Supp 8A {s:9s} {_c['mean']:+.3f} g {_c['g']:+.2f} {_c['star']:2s} p {_c['p']:.3f}")

path = write_results("identity", OUT)
print(f"\nwrote {path}")
