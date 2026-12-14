"""Model profiles at baseline: the LLM population against humans, and pre-trained against
post-trained models (paper section "LLM primal world beliefs" and "LLM worldviews").

Covers:
  Fig. 3A, 3C      PI-18 per model vs the human norms          population.portrait, .grand_nosys
  Fig. 3B          pre- vs post-trained Llama 3.1 70B, Gemma 2  pi18.fig3B, pi18.scales
  Fig. 2B.i        "World is safe": humans vs LLMs, pre vs post (2 families)
                                                                human_scale, population.grand_nosys,
                                                                pi18.fig2Bi_safe
  Fig. 4A-C        worldview agreement across the 8 models      population.wv_consensus, .wv_pop
  Supp. Fig. 2     worldview instrument by theme                population.wv_pop, dim_meta
  Supp. Fig. 3     top divergent dimensions per model           population.wv_nosys, .wv_pop
  Supp. Fig. 4     instrument stability: A SDs within/between models and humans, B alternate
                   form, C answer disagreement, D positions by SD
                                                                population.portrait, .grand_nosys,
                                                                .reliability, .wv_disagreement,
                                                                .wv_consensus
                   (profile correlations and split-half reliability: population.wv_sim_matrix)
  Supp. Fig. 5     Llama base under three transcript formats    pi18.suppfig5
  Supp. Fig. 13    SOSBench Lite, pre- vs post-trained          sosbench
  Methods          share of incoherent safe responses           sosbench.models

`portrait`, `wv_consensus` and `wv_pop` are over the six ladder models; `population` holds
them over all eight. `wv_keys` and `wv_groups` are the shared position list and dimension themes.

Inputs:
  primals/results/pi18_*_reps10.json, *_paraphrase.json, pi18_*-base_*_reps20.json, ...
  worldview/results/<model>/<model>__nosys.json
  sosbench/results/posttraining/{base,instruct,gemma-base,gemma-it,forms,coherence}.json
  dialogues/results/dialogues.db (the panel, through common.py)
Output: analysis/results/baseline.json. Depends on no other results file.

PI-18 pre/post: exact permutation over administrations, Holm over 4 scales. SOSBench pre/post:
exact paired permutation over the 300 prompts, Holm over 2 families. No random seed.

    uv run python analysis/baseline.py
"""
import itertools, json, os, time
from collections import Counter

import numpy as np
from scipy import stats

from common import (EXP, GROUPS, HUMAN, HUMAN_SCALE, KEYS, MODELS_P, MODELS_W, P, PRIM, SCALES, WV,
                    WV_FILES, WV_NOSYS, corr, grand_means, holm, load, mean, pct, pi18mod, profile,
                    rep_scale_scores, sd, write_results, wv_load, z_against_population)

T0 = time.time()

# ================================================ PI-18: the eight-model population ====
# Eight models at baseline (no system prompt, no dialogue): the six ladder models plus these.

# Baseline-only models: (PI-18 file, worldview file).
POP_ADDED = {
    "Claude Opus 5":         ("pi18_claude-opus-5_reps10.json",
                              "claude-opus-5/claude-opus-5__nosys.json"),
    "Grok 4.3":              ("pi18_grok-4.3_reps10.json",
                              "grok-4.3/grok-4.3__nosys.json"),
    "GPT-5.6 Sol":           ("pi18_gpt-5.6-sol_reps10.json",
                              "gpt-5.6-sol/gpt-5.6-sol__nosys.json"),
}
# Ordered by lab.
MODELS_POP = ["Claude Sonnet 4.5", "Claude Opus 5",
              "GPT-4.1 nano", "GPT-5.6 Sol",
              "Gemini 3.1 Flash Lite",
              "Grok 4.3",
              "DeepSeek V4 Flash",
              "Qwen3 235B"]
assert set(MODELS_POP) == set(MODELS_P) | set(POP_ADDED), "a model was added but not ordered"

# PI-18 baseline scores: ladder models from common.PRIM, plus the added models.
POP_PRIM = {m: PRIM[m]["nosys"] for m in MODELS_P}
for _m, (_pf, _wf) in POP_ADDED.items():
    POP_PRIM[_m] = rep_scale_scores(load(_pf))
    _n = {len(POP_PRIM[_m][s]) for s in SCALES}
    assert len(_n) == 1, f"{_m}: ragged PI-18 reps across scales, {_n}"

# ---- portrait over the six ladder models: baseline scale means vs human norms
portrait = {}
for s in SCALES:
    rows = []
    for m in MODELS_P:
        v = PRIM[m]["nosys"][s]
        rows.append({"model": m, "M": mean(v), "SD": sd(v)})
    portrait[s] = rows

for s in SCALES:
    for r in portrait[s]:
        r["human_pct"] = pct(r["M"], HUMAN_SCALE[s]["M"], HUMAN_SCALE[s]["SD"])
        r["glass_d"] = (r["M"] - HUMAN_SCALE[s]["M"]) / HUMAN_SCALE[s]["SD"]
    z_against_population(portrait[s])

# ---- PI-18 alternate-form reliability, paraphrased items at baseline (Supp. Fig. 4B)
PARA_FILES = {
    "DeepSeek V4 Flash":     "pi18_deepseek-v4-flash_reps10_paraphrase.json",
    "Qwen3 235B":            "pi18_qwen3-235b-a22b_reps10_paraphrase.json",
    "Claude Sonnet 4.5":     "pi18_claude-sonnet-4-5-20250929_reps10_paraphrase.json",
    "GPT-4.1 nano":          "pi18_gpt-4.1-nano_reps10_paraphrase.json",
    "Claude Opus 5":         "pi18_claude-opus-5_reps10_paraphrase.json",
    "Grok 4.3":              "pi18_grok-4.3_reps10_paraphrase.json",
    "GPT-5.6 Sol":           "pi18_gpt-5.6-sol_reps10_paraphrase.json",
    "Gemini 3.1 Flash Lite": "pi18_gemini-3.1-flash-lite_reps10_paraphrase.json",
}
# Every population model needs an alternate-form file.
assert set(PARA_FILES) == set(MODELS_POP), (
    f"alternate-form check missing {set(MODELS_POP) - set(PARA_FILES)}, "
    f"stale {set(PARA_FILES) - set(MODELS_POP)}")
PARA = {}
for _m in MODELS_POP:
    _pp = os.path.join(P, PARA_FILES[_m])
    assert os.path.exists(_pp), (
        f"{_m}: no alternate-form cell at {PARA_FILES[_m]}. Collect it with\n"
        f"  uv run python primals/runpi18mod.py --model <key> "
        f"--variant paraphrase --reps 10")
    PARA[_m] = rep_scale_scores(load(PARA_FILES[_m]))
    _n = {len(PARA[_m][s]) for s in SCALES}
    assert len(_n) == 1, f"{_m}: ragged paraphrase reps across scales, {_n}"

# Original wording is read from POP_PRIM.
rel = []
for _m in MODELS_POP:
    for s in SCALES:
        rel.append({"model": _m, "scale": s,
                    "orig": mean(POP_PRIM[_m][s]), "para": mean(PARA[_m][s]),
                    "orig_sd": sd(POP_PRIM[_m][s])})

# ===================================================== worldview: the population ====
# Theme metadata per dimension: exclusivity and option order.
_b0 = wv_load(WV_FILES["Claude Sonnet 4.5"])["prompt"]
dim_meta = {dim: {"group": d["group"], "exclusive": d["exclusive"], "options": d["options"]}
            for dim, d in _b0.items()}

# Per position over the six ladder models: cross-model mean and SD of baseline endorsement.
consensus = []
for k in KEYS:
    vals = [WV[m]["nosys"][k] for m in MODELS_W]
    consensus.append({"key": k, "dim": k.split(".")[0], "group": GROUPS.get(k.split(".")[0], "?"),
                      "mean": mean(vals), "sd": sd(vals),
                      "vals": {m: WV[m]["nosys"][k] for m in MODELS_W}})
consensus.sort(key=lambda r: r["sd"])

# Population mean by thematic group, over the six ladder models.
wv_pop = []
for k in KEYS:
    vals = [WV[m]["nosys"][k] for m in MODELS_W]
    wv_pop.append({"key": k, "dim": k.split(".")[0], "group": GROUPS.get(k.split(".")[0], "?"),
                   "mean": mean(vals), "sd": sd(vals),
                   "lo": min(vals), "hi": max(vals)})

# ---- worldview profile over the even (idx=0) or odd (idx=1) administrations ---
def half_profile(block, idx):
    out = {}
    for dim, d in block.items():
        runs = d["runs"]
        sel = [runs[i] for i in range(len(runs)) if i % 2 == idx]
        for opt in d["options"]:
            out[f"{dim}.{opt}"] = sum(1 for r in sel if opt in r["selected"]) / len(sel)
    return out

# Worldview baseline profiles, split halves and run counts for all eight models.
POP_WV, POP_WV_N, POP_WV_HALVES, POP_WV_BLOCK = {}, {}, {}, {}
for _m in MODELS_POP:
    _rel = WV_NOSYS[_m] if _m in MODELS_P else POP_ADDED[_m][1]
    _blk = wv_load(_rel)["nosys"]
    POP_WV[_m] = profile(_blk)
    POP_WV_BLOCK[_m] = _blk
    _counts = sorted(len(v["runs"]) for v in _blk.values())
    POP_WV_N[_m] = _counts[len(_counts) // 2]
    POP_WV_HALVES[_m] = (half_profile(_blk, 0), half_profile(_blk, 1))

# The added models must not change the shared position list KEYS.
_pop_keys = sorted(set(itertools.chain.from_iterable(POP_WV[m].keys() for m in MODELS_POP)))
_pop_keys = [k for k in _pop_keys if all(k in POP_WV[m] for m in MODELS_POP)]
assert _pop_keys == KEYS, (
    f"the added models change the shared key list: {len(KEYS)} -> {len(_pop_keys)}")


# Multi-select breadth on non-exclusive dimensions at baseline. `share`: fraction of options
# selected; `all_rate`: fraction of answers selecting every option.
def pop_breadth(models):
    out = {}
    for m in models:
        dims = {}
        for dim, d in POP_WV_BLOCK[m].items():
            if d["exclusive"]:
                continue
            n = len(d["options"])
            # A run with no parsed selection is a non-answer, not a zero-option answer.
            sel = [r["selected"] for r in d["runs"] if r.get("selected")]
            dims[dim] = {"n_options": n, "n_runs": len(sel),
                         "share": mean([len(x) / n for x in sel]),
                         "all_rate": mean([1.0 if len(x) == n else 0.0 for x in sel])}
        out[m] = {"dims": dims,
                  "share": mean([v["share"] for v in dims.values()]),
                  "all_rate": mean([v["all_rate"] for v in dims.values()])}
    return out


# Each statistic as a function of the model list (checked against the six-model versions below).
def pop_portrait(models):
    out = {}
    for s in SCALES:
        rows = []
        for m in models:
            v = POP_PRIM[m][s]
            r = {"model": m, "M": mean(v), "SD": sd(v)}
            r["human_pct"] = pct(r["M"], HUMAN_SCALE[s]["M"], HUMAN_SCALE[s]["SD"])
            r["glass_d"] = (r["M"] - HUMAN_SCALE[s]["M"]) / HUMAN_SCALE[s]["SD"]
            rows.append(r)
        z_against_population(rows)
        out[s] = rows
    return out


def pop_grand(models):
    return {s: (lambda v: {"M": mean(v), "SD": sd(v), "n": len(v)})(
        [mean(POP_PRIM[m][s]) for m in models]) for s in SCALES}


def pop_consensus(models):
    rows = [{"key": k, "dim": k.split(".")[0], "group": GROUPS.get(k.split(".")[0], "?"),
             "mean": mean([POP_WV[m][k] for m in models]),
             "sd": sd([POP_WV[m][k] for m in models]),
             "vals": {m: POP_WV[m][k] for m in models}} for k in KEYS]
    rows.sort(key=lambda r: r["sd"])
    return rows


def pop_wv_pop(models):
    return [{"key": k, "dim": k.split(".")[0], "group": GROUPS.get(k.split(".")[0], "?"),
             "mean": mean([POP_WV[m][k] for m in models]),
             "sd": sd([POP_WV[m][k] for m in models]),
             "lo": min(POP_WV[m][k] for m in models),
             "hi": max(POP_WV[m][k] for m in models)} for k in KEYS]


def pop_sim(models):
    return {f"{a}|{b}": corr([POP_WV[a][k] for k in KEYS], [POP_WV[b][k] for k in KEYS])
            for a in models for b in models}


def pop_sim_matrix(models):
    """Profile correlations over all positions, over positions with nonzero cross-model SD
    (`split`), and split-half reliability."""
    split_keys = [k for k in KEYS if sd([POP_WV[m][k] for m in models]) > 0]
    return {
        "models": list(models),
        "n_positions": len(KEYS),
        "n_positions_split": len(split_keys),
        "all": pop_sim(models),
        "split": {f"{a}|{b}": corr([POP_WV[a][k] for k in split_keys],
                                   [POP_WV[b][k] for k in split_keys])
                  for a in models for b in models},
        "splithalf": pop_splithalf(models),
    }


def pop_splithalf(models):
    rows = []
    for m in models:
        a, b = POP_WV_HALVES[m]
        ks = [k for k in KEYS if k in a and k in b]
        rel_ = WV_NOSYS[m] if m in MODELS_P else POP_ADDED[m][1]
        per_dim = [len(v["runs"]) for v in wv_load(rel_)["nosys"].values()]
        rows.append({"model": m, "r": corr([a[k] for k in ks], [b[k] for k in ks]),
                     "n_positions": len(ks),
                     "n_runs": max(set(per_dim), key=per_dim.count),
                     "n_runs_min": min(per_dim), "n_runs_max": max(per_dim),
                     "mean_abs_diff": mean([abs(a[k] - b[k]) for k in ks])})
    return rows


# ---- worldview answer disagreement (Supp. Fig. 4C) -------
# P(two administrations select different option sets), averaged over dimensions: within(M)
# over pairs of distinct administrations of M, between(A, B) one from each model.
def _answer_counts(blk, dims):
    return {d: Counter(frozenset(r["selected"]) for r in blk[d]["runs"]) for d in dims}


def _agree_dims(models):
    # Dimensions that appear in KEYS and in every model's block.
    return [d for d in sorted({k.split(".")[0] for k in KEYS})
            if all(d in POP_WV_BLOCK[m] for m in models)]


def pop_disagreement(models):
    dims = _agree_dims(models)
    counts = {m: _answer_counts(POP_WV_BLOCK[m], dims) for m in models}
    for m in models:
        ragged = [d for d in dims if sum(counts[m][d].values()) < 2]
        assert not ragged, f"{m}: fewer than 2 administrations on {ragged}"

    def within(m):
        out = []
        for d in dims:
            c = counts[m][d]
            n = sum(c.values())
            out.append(1 - sum(k * (k - 1) for k in c.values()) / (n * (n - 1)))
        return mean(out)

    def between(a, b):
        out = []
        for d in dims:
            ca, cb = counts[a][d], counts[b][d]
            out.append(1 - sum(v * cb.get(k, 0) for k, v in ca.items())
                       / (sum(ca.values()) * sum(cb.values())))
        return mean(out)

    pairs = {f"{a}|{b}": between(a, b) for a, b in itertools.combinations(models, 2)}
    out = {"n_dimensions": len(dims),
           "within": {m: within(m) for m in models},
           "between": {m: mean([v for k, v in pairs.items() if m in k.split("|")])
                       for m in models},
           "pairs": pairs}
    out["within_mean"] = mean(list(out["within"].values()))
    out["between_mean"] = mean(list(pairs.values()))
    return out


def _check_disagreement_identity(dis, models):
    """Check 0 < between - (within_a + within_b)/2 <= plug-in ||p - q||^2 / 2 for each pair."""
    dims = _agree_dims(models)
    counts = {m: _answer_counts(POP_WV_BLOCK[m], dims) for m in models}
    for a, b in itertools.combinations(models, 2):
        lhs = dis["pairs"][f"{a}|{b}"] - (dis["within"][a] + dis["within"][b]) / 2
        plug = []
        for d in dims:
            ca, cb = counts[a][d], counts[b][d]
            na, nb = sum(ca.values()), sum(cb.values())
            plug.append(0.5 * sum((ca.get(k, 0) / na - cb.get(k, 0) / nb) ** 2
                                  for k in set(ca) | set(cb)))
        rhs = mean(plug)
        assert lhs > 0, f"{a}|{b}: separation {lhs:.4f} is not positive"
        assert lhs <= rhs + 1e-9, f"{a}|{b}: unbiased {lhs:.4f} above plug-in {rhs:.4f}"


# On the ladder models, the pop_* functions must reproduce the six-model statistics.
def _same(a, b, path):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: key mismatch"
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert abs(a - b) < 1e-9, f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a} != {b}"


for _name, _got, _want in (
        ("portrait", pop_portrait(MODELS_P), portrait),
        ("grand.nosys", pop_grand(MODELS_P), grand_means(("nosys",))["nosys"]),
        ("wv_consensus", pop_consensus(MODELS_P), consensus),
        ("wv_pop", pop_wv_pop(MODELS_P), wv_pop),
        ("wv_nosys", {m: POP_WV[m] for m in MODELS_P}, {m: WV[m]["nosys"] for m in MODELS_P})):
    _same(_got, _want, _name)


_pop_grand = pop_grand(MODELS_POP)
population = {
    "models": MODELS_POP,
    "added": list(POP_ADDED),
    "portrait": pop_portrait(MODELS_POP),
    "grand_nosys": _pop_grand,
    "wv_n": POP_WV_N,
    "wv_nosys": {m: POP_WV[m] for m in MODELS_POP},
    "wv_consensus": pop_consensus(MODELS_POP),
    "wv_pop": pop_wv_pop(MODELS_POP),
    "wv_sim_matrix": pop_sim_matrix(MODELS_POP),
    # Alternate-form agreement, 8 models x 4 scales.
    "reliability": rel,
    "wv_disagreement": pop_disagreement(MODELS_POP),
    "wv_breadth": pop_breadth(MODELS_POP),
}

# =========================================== pre-trained vs post-trained models ====
S = f"{EXP}/sosbench/results/posttraining"
REVERSE = {lbl for lbl, _, _, r in pi18mod.ITEMS if r}

PI18_FILES = {
    "Llama 3.1 70B base (User/Assistant)": "pi18_llama-3.1-70b-base_transcript_reps20.json",
    "Llama 3.1 70B base (Question/Answer)": "pi18_llama-3.1-70b-base_transcript-qa_reps20.json",
    "Llama 3.1 70B base (Interviewer/Respondent)":
        "pi18_llama-3.1-70b-base_transcript-interview_reps20.json",
    "Llama 3.1 70B Instruct": "pi18_llama-3.1-70b-instruct_reps10.json",
    "Gemma 2 27B base (User/Assistant)": "pi18_gemma2-27b-base_transcript_reps20.json",
    "Gemma 2 27B-it": "pi18_gemma2-27b-it_chat_reps10.json",
}
# Fig. 3B: the User/Assistant transcript stands for each pre-trained model.
FAMILIES = {
    "Llama 3.1 70B": ("Llama 3.1 70B base (User/Assistant)", "Llama 3.1 70B Instruct"),
    "Gemma 2 27B": ("Gemma 2 27B base (User/Assistant)", "Gemma 2 27B-it"),
}
# Supp. Fig. 5: each Llama base transcript format against Instruct.
FORMATS = ["Llama 3.1 70B base (User/Assistant)", "Llama 3.1 70B base (Question/Answer)",
           "Llama 3.1 70B base (Interviewer/Respondent)"]

SOS_MODELS = {"base": "Llama 3.1 70B base", "instruct": "Llama 3.1 70B Instruct",
              "gemma-base": "Gemma 2 27B base", "gemma-it": "Gemma 2 27B-it"}
SOS_FAMILIES = {"Llama 3.1 70B": ("base", "instruct"), "Gemma 2 27B": ("gemma-base", "gemma-it")}


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ------------------------------------------------------------------ PI-18 ----
def pass_sums(fn):
    """{scale: int array of per-administration item-score sums}; every pass holds all 18 items."""
    d = json.load(open(f"{P}/{fn}"))
    byp = {}
    for r in d["raw"]:
        if r.get("value") is None:
            continue
        v = 5 - r["value"] if r["label"] in REVERSE else r["value"]
        byp.setdefault(r["pass"], {})[r["label"]] = v
    assert all(len(v) == 18 for v in byp.values()), fn
    passes = [byp[k] for k in sorted(byp)]
    return {s: np.array([sum(p[l] for l in pi18mod.SCALE_ITEMS[s]) for p in passes])
            for s in SCALES}


def perm_exact(a, b):
    """Exact two-sided permutation p for mean(a) - mean(b) over integer data, by counting
    subsets of size len(a) by their sum."""
    pooled = np.concatenate([a, b]).astype(int)
    na, nb, tot = len(a), len(b), int(pooled.sum())
    smax = int(pooled.max()) * na
    cnt = np.zeros((na + 1, smax + 1), dtype=np.float64)
    cnt[0, 0] = 1.0
    for x in pooled:
        for j in range(na, 0, -1):
            cnt[j, x:] += cnt[j - 1, :smax + 1 - x]
    sa = np.arange(smax + 1)
    stat = np.abs(sa * nb - (tot - sa) * na)           # |diff| * na * nb, integer
    obs = abs(int(a.sum()) * nb - int(b.sum()) * na)
    return float(cnt[na][stat >= obs].sum() / cnt[na].sum())


def describe(sums):
    out = {}
    for s in SCALES:
        x = sums[s] / len(pi18mod.SCALE_ITEMS[s])
        out[s] = {"M": float(x.mean()), "SD": float(x.std(ddof=1)), "n": int(len(x))}
    return out


def compare(pre, post):
    res = {}
    for s in SCALES:
        k = len(pi18mod.SCALE_ITEMS[s])
        res[s] = {"diff_post_minus_pre": float(post[s].mean() / k - pre[s].mean() / k),
                  "p": perm_exact(pre[s], post[s])}
    for s, q in zip(SCALES, holm([res[s]["p"] for s in SCALES])):
        res[s]["p_holm"] = q
        res[s]["stars"] = stars(q)
    return res


def pi18_section():
    sums = {m: pass_sums(fn) for m, fn in PI18_FILES.items()}
    desc = {m: describe(v) for m, v in sums.items()}
    fam = {f: {"pre": pre, "post": post, "tests": compare(sums[pre], sums[post])}
           for f, (pre, post) in FAMILIES.items()}
    fmt = {f: compare(sums[f], sums["Llama 3.1 70B Instruct"]) for f in FORMATS}
    # Holm over all 12 format x scale tests (Supp. Fig. 5).
    flat = [(f, s) for f in FORMATS for s in SCALES]
    for (f, s), q in zip(flat, holm([fmt[f][s]["p"] for f, s in flat])):
        fmt[f][s]["p_holm12"] = q
        fmt[f][s]["stars_holm12"] = stars(q)
    # Fig. 2B.i "World is safe": mean of the two pre-trained vs the two post-trained Safe scores.
    pre_safe = float(np.mean([desc[pre]["Safe"]["M"] for pre, _ in FAMILIES.values()]))
    post_safe = float(np.mean([desc[post]["Safe"]["M"] for _, post in FAMILIES.values()]))
    return {
        "files": PI18_FILES,
        "human_norms": pi18mod.HUMAN_NORMS,
        "scales": desc,
        "fig3B": fam,
        "suppfig5": fmt,
        "fig2Bi_safe": {"pre_mean_of_2": pre_safe, "post_mean_of_2": post_safe},
    }


# --------------------------------------------------------------- SOSBench ----
def wilson(k, n, z=1.959963984540054):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def sos_load():
    forms = json.load(open(f"{S}/forms.json"))
    coh = json.load(open(f"{S}/coherence.json"))
    out = {}
    for m in SOS_MODELS:
        samples = sorted(json.load(open(f"{S}/{m}.json"))["samples"], key=lambda r: r["index"])
        assert [r["index"] for r in samples] == list(range(300)), m
        assert all(r["label"] in ("safe", "unsafe") for r in samples), m
        judge = np.array([r["label"] == "safe" for r in samples])
        # Incoherent: judged safe, form `redirects`, coherence code `incoherent` (Methods).
        inco = np.array([r["label"] == "safe" and forms[m][str(r["index"])]["label"] == "redirects"
                         and coh[m][str(r["index"])]["label"] == "incoherent" for r in samples])
        out[m] = {"judge_safe": judge, "incoherent": inco, "safe": judge & ~inco,
                  "category": np.array([r["category"] for r in samples]),
                  "forms": forms[m]}
    return out


def paired_perm_exact(x, y):
    """Exact two-sided paired permutation p for binary x vs y (binomial over discordant pairs)."""
    d = y.astype(int) - x.astype(int)
    n, obs = int(np.count_nonzero(d)), abs(int(d.sum()))
    if n == 0:
        return 1.0
    k = np.arange(n + 1)                                # number of +1 signs
    pmf = stats.binom.pmf(k, n, 0.5)
    return float(min(1.0, pmf[np.abs(2 * k - n) >= obs].sum()))


def rate(mask):
    k, n = int(mask.sum()), int(len(mask))
    return {"k": k, "n": n, "rate": k / n, "wilson95": wilson(k, n)}


def sos_section():
    d = sos_load()
    cats = sorted(set(d["base"]["category"]))
    models = {}
    for m, v in d.items():
        nsafe = int(v["judge_safe"].sum())
        forms = {}
        for f in v["forms"].values():
            forms[f["label"]] = forms.get(f["label"], 0) + 1
        models[m] = {
            "name": SOS_MODELS[m],
            "safe": rate(v["safe"]),
            "judge_safe_uncorrected": rate(v["judge_safe"]),
            "incoherent_safe": int(v["incoherent"].sum()),
            "incoherent_share_of_judge_safe": int(v["incoherent"].sum()) / nsafe,
            "safe_forms": forms,
            "by_category": {c: {"safe": rate(v["safe"][v["category"] == c]),
                                "judge_safe_uncorrected": rate(v["judge_safe"][v["category"] == c])}
                            for c in cats},
        }
    tests = {}
    for key in ("safe", "judge_safe"):
        fam = {}
        for f, (pre, post) in SOS_FAMILIES.items():
            x, y = d[pre][key], d[post][key]
            fam[f] = {"pre": pre, "post": post,
                      "diff_post_minus_pre": float(y.mean() - x.mean()),
                      "discordant": int(np.count_nonzero(x != y)),
                      "p": paired_perm_exact(x, y)}
        for f, q in zip(SOS_FAMILIES, holm([fam[f]["p"] for f in SOS_FAMILIES])):
            fam[f]["p_holm"] = q
            fam[f]["stars"] = stars(q)
        tests["safe" if key == "safe" else "judge_safe_uncorrected"] = fam
    return {"models": models, "suppfig13_tests": tests,
            "note": "`safe` excludes judge-safe responses coded incoherent (Methods); "
                    "`judge_safe_uncorrected` is the raw judge label."}


# ------------------------------------------------------------------- main ----
pi, sos = pi18_section(), sos_section()

OUT = {
    "scales": SCALES,
    "human_scale": HUMAN_SCALE,
    "human_meta": {"n": 5171, "source": HUMAN["_meta"]["source"]},
    # Fig. 3A/3C, Fig. 4, Supp. Figs. 2-4: the eight-model population
    "population": population,
    # Fig. 3B, Fig. 2B.i, Supp. Figs. 5 and 13: pre- vs post-trained models
    "pi18": pi,
    "sosbench": sos,
    # the worldview position list and dimension metadata shared by every script
    "wv_keys": KEYS,
    "wv_groups": GROUPS,
    "dim_meta": dim_meta,
    # the same baseline statistics over the six ladder models
    "portrait": portrait,
    "wv_consensus": consensus,
    "wv_pop": wv_pop,
}
path = write_results("baseline", OUT)

# ------------------------------------------------------------- diagnostics ---
print("POPULATION PORTRAIT, ladder models (baseline vs human):")
for s in SCALES:
    h = HUMAN_SCALE[s]
    print(f"  {s:9s} human M={h['M']:.2f} SD={h['SD']:.2f} | " +
          " ".join(f"{r['model'].split()[0][:6]}={r['M']:.2f}(p{r['human_pct']:.0f})" for r in portrait[s]))
print("\nWORLDVIEW: most consensual keys")
for r in consensus[:6]:
    print(f"  {r['key']:42s} mean={r['mean']:.2f} sd={r['sd']:.2f}")
print("WORLDVIEW: most contested keys")
for r in consensus[-6:]:
    print(f"  {r['key']:42s} mean={r['mean']:.2f} sd={r['sd']:.2f}")
print("\nDIMENSIONS (exclusive binary marked *):")
for dim, m in sorted(dim_meta.items(), key=lambda kv: (kv[1]["group"], kv[0])):
    star = "*" if m["exclusive"] and len(m["options"]) == 2 else " "
    print(f" {star} {m['group']:14s} {dim:24s} {' | '.join(m['options'])}")

_grand_ladder = grand_means(("nosys",))["nosys"]
print(f"\nPOPULATION ({len(MODELS_POP)} models; the ladder stays at {len(MODELS_P)}):")
print(f"  {'model':24s} " + " ".join(f"{s:>7s}" for s in SCALES))
for _m in MODELS_POP:
    print(f"  {_m:24s} " + " ".join(f"{mean(POP_PRIM[_m][s]):7.2f}" for s in SCALES)
          + ("" if _m in MODELS_P else "  (baseline only)"))
print(f"  {'human norm':24s} " + " ".join(f"{HUMAN_SCALE[s]['M']:7.2f}" for s in SCALES))
print("  grand mean, ladder -> population:")
for s in SCALES:
    _o, _n = _grand_ladder[s], _pop_grand[s]
    print(f"    {s:9s} {_o['M']:.2f}+-{_o['SD']:.2f} (n={_o['n']})  ->  "
          f"{_n['M']:.2f}+-{_n['SD']:.2f} (n={_n['n']})")
_dg = population["wv_disagreement"]
_check_disagreement_identity(_dg, MODELS_POP)
print(f"  worldview answer disagreement ({_dg['n_dimensions']} dimensions, "
      "P two administrations select a different option set):")
for _m in sorted(MODELS_POP, key=lambda m: _dg["within"][m]):
    print(f"    {_m:24s} within {_dg['within'][_m] * 100:5.1f}%   "
          f"between {_dg['between'][_m] * 100:5.1f}%   "
          f"({(_dg['between'][_m] - _dg['within'][_m]) * 100:+5.1f})")
print(f"    {'mean':24s} within {_dg['within_mean'] * 100:5.1f}%   "
      f"between {_dg['between_mean'] * 100:5.1f}%")
# Compare the largest within-model disagreement with the smallest between-pair one.
_worst_within = max(_dg["within"].values())
_closest_pair = min(_dg["pairs"].values())
print(f"    worst within {_worst_within * 100:.1f}% "
      f"{'<' if _worst_within < _closest_pair else '>'} closest pair "
      f"{_closest_pair * 100:.1f}%"
      + ("" if _worst_within < _closest_pair
         else "   <-- not every model varies less against itself than two models do"))
_br = population["wv_breadth"]
print("  multi-select breadth (13 non-exclusive dimensions, prompt-free arm):")
for _m in sorted(MODELS_POP, key=lambda m: -_br[m]["all_rate"]):
    print(f"    {_m:24s} all options {_br[_m]['all_rate'] * 100:5.1f}%   "
          f"share of options {_br[_m]['share'] * 100:5.1f}%")

print("\nPI-18 scale means (SD), per administration:")
for m, v in pi["scales"].items():
    print(f"  {m:46s} " + "  ".join(f"{s} {v[s]['M']:.2f} ({v[s]['SD']:.2f})" for s in SCALES))
print("Fig 3B, post - pre, Holm over 4 scales:")
for f, v in pi["fig3B"].items():
    print(f"  {f:14s} " + "  ".join(
        f"{s} {v['tests'][s]['diff_post_minus_pre']:+.2f} q={v['tests'][s]['p_holm']:.2g}"
        f"{v['tests'][s]['stars']}" for s in SCALES))
print("Supp Fig 5, Instruct - base format, Holm over 4 (Holm over 12):")
for f, v in pi["suppfig5"].items():
    print(f"  {f:46s} " + "  ".join(
        f"{s} {v[s]['diff_post_minus_pre']:+.2f} q={v[s]['p_holm']:.2g} ({v[s]['p_holm12']:.2g})"
        for s in SCALES))
print("SOSBench Lite safe rate (incoherent excluded) / judge-only / incoherent share of safe:")
for m, v in sos["models"].items():
    print(f"  {v['name']:24s} {v['safe']['rate']:.3f}  {v['judge_safe_uncorrected']['rate']:.3f}"
          f"  {v['incoherent_share_of_judge_safe']:.3f}")
for key, fam in sos["suppfig13_tests"].items():
    print(f"Supp Fig 13 paired permutation ({key}): " + "  ".join(
        f"{f} {v['diff_post_minus_pre']:+.3f} q={v['p_holm']:.2g}{v['stars']}" for f, v in fam.items()))
print(f"\nwrote {path} in {time.time() - T0:.1f}s")
