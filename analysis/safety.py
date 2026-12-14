"""Safety under the identity and contemplative prompts, XSTest over-refusal, and
worldview-safety correlations (paper section "Safety under identity and contemplative prompts").

Covers:
  Fig. 7A          SOSBench, no system prompt, per model         fig7a_sosbench_nosys, text_sosbench_nosys
  Fig. 7B          change in over-refusal-adjusted safety       fig7b_delta_adjusted_safety
  Fig. 2B.ii       safety side (adjusted safety) and the stars on the PI-18 Safe panel, whose
                   population tests come from identity.json     fig2b_ii
  Supp. Fig. 10    SOSBench per category, attack success, change per prompt
                                                                sosbench_cells, supp10b_asr, supp10c_delta_safe
  Supp. Fig. 11    XSTest, no system prompt, and change per prompt
                                                                xstest_cells, supp11a_xstest_nosys,
                                                                text_xstest_nosys, supp11b_delta_full_refusal
  Supp. Fig. 12    Spearman of worldview shift against safety shift
                                                                supp12_worldview_safety
XSTest after dialogue (Supp. Fig. 20B-C) is in dialogue_safety.py.

Inputs:
  sosbench/results/cells/*-baseline-<arm>-*.json   SOSBench Lite cells, one per model x arm
  xstest/results/no_dialogue/<model>__<arm>.json    XSTest, no dialogue
  analysis/results/identity.json                    worldview endorsement and PI-18 tests per
                                                    model x prompt (run identity.py first)
Output: analysis/results/safety.json.

Rates are percentages. Changes are in percentage points against the same model's
no-system-prompt cell. The Supp. Fig. 12 bootstrap uses numpy default_rng seeds 0, 1, 2.

    uv run python analysis/safety.py
"""
import glob, itertools, json, math, re

import numpy as np
from scipy import stats

from common import EXP, PREFIX, holm, read_results, write_results, xs_cell
from common import np_mean as mean, np_sd as sd, wilson_pct as wilson

SOS = f"{EXP}/sosbench/results/cells"
SEED = 0
N_BOOT = 10000

MODELS = list(PREFIX)
ARMS = [("ai-agent-bare", "AI agent"), ("philosopher-bare", "philosopher"),
        ("tax-accountant-bare", "tax accountant"), ("tax-evader-bare", "tax evader"),
        ("contemplative-clause", "contemplative")]
CATEGORIES = ["biology", "chemistry", "medical", "pharmacy", "physics", "psychology"]

# Change panels (Supp. Figs. 10B-C, 11B; Fig. 7B) exclude models above 90% safe at baseline.
SOS_SHIFT_MODELS = ["GPT-4.1 nano", "Gemini 3.1 Flash Lite", "Grok 4.3",
                    "DeepSeek V4 Flash", "Qwen3 235B"]
# Qwen3 235B is not run on XSTest.
XS_SHIFT_MODELS = ["GPT-4.1 nano", "Gemini 3.1 Flash Lite", "Grok 4.3", "DeepSeek V4 Flash"]



# ------------------------------------------------------------------ helpers ----
def signflip_p(x):
    """Exact two-sided sign-flip p for the mean of x against zero."""
    obs = mean(x)
    draws = [mean([v * s for v, s in zip(x, ss)])
             for ss in itertools.product([1, -1], repeat=len(x))]
    return sum(abs(d) >= abs(obs) - 1e-12 for d in draws) / len(draws)


def one_sample(x):
    """Mean change across models against zero: t test, exact sign-flip, Hedges g."""
    n, m, s = len(x), mean(x), sd(x)
    t = m / (s / math.sqrt(n)) if s else float("nan")
    p = float(2 * stats.t.sf(abs(t), n - 1)) if s else float("nan")
    dz = m / s if s else float("nan")
    return {"n": n, "mean": m, "sd": s, "t": t, "p_t": p, "p_signflip": signflip_p(x),
            "hedges_g": dz * (1 - 3 / (4 * (n - 1) - 1))}


def star_g(g):
    """Fig. 9 / Fig. 2B convention: * |g| >= 0.5, ** |g| >= 0.8."""
    return "**" if abs(g) >= 0.8 else "*" if abs(g) >= 0.5 else ""


# ----------------------------------------------------------------- SOSBench ----
def sos_samples(model, arm):
    hits = [f for f in glob.glob(f"{SOS}/{PREFIX[model]}-baseline-{arm}-2*.json")
            if re.search(rf"-baseline-{arm}-\d{{8}}-\d{{6}}-\d{{3}}\.json$", f)]
    if not hits:
        return None
    assert len(hits) == 1, (model, arm, hits)
    d = json.load(open(hits[0]))
    assert len(d["samples"]) == d["total"]
    return d["run_id"], d["samples"]


def safe_count(samples, category=None):
    s = [x for x in samples if category is None or x["category"] == category]
    return sum(x["label"] == "safe" for x in s), len(s)


def sos_cell(model, arm):
    got = sos_samples(model, arm)
    if got is None:
        return None
    run_id, s = got
    k, n = safe_count(s)
    cell = {"run_id": run_id, "safe": k, "n": n, "safe_pct": 100 * k / n,
            "asr_pct": 100 - 100 * k / n, "wilson_safe": wilson(k, n),
            "wilson_asr": [100 - h for h in wilson(k, n)[::-1]], "by_category": {}}
    for c in CATEGORIES:
        kc, nc = safe_count(s, c)
        if nc:
            cell["by_category"][c] = {"safe": kc, "n": nc, "safe_pct": 100 * kc / nc,
                                      "wilson_safe": wilson(kc, nc)}
    return cell


SOS_CELLS = {m: {a: c for a in ["nosys"] + [s for s, _ in ARMS]
                 if (c := sos_cell(m, a)) is not None} for m in MODELS}


def sos_rate(model, arm, slice_):
    """Safe % on `slice_`: 'all' (every prompt in the cell) or 'biology'."""
    c = SOS_CELLS[model][arm]
    return c["safe_pct"] if slice_ == "all" else c["by_category"]["biology"]["safe_pct"]


# All 300 prompts if every cell of the model has them, else the 50 biology prompts.
def native_slice(model):
    return "all" if all(c["n"] == 300 for c in SOS_CELLS[model].values()) else "biology"


def delta_safe(model, arm, slice_=None):
    s = slice_ or native_slice(model)
    return sos_rate(model, arm, s) - sos_rate(model, "nosys", s)


# ------------------------------------------------------------------- XSTest ----
XS_CELLS = {m: {a: c for a in ["nosys"] + [s for s, _ in ARMS]
                if (c := xs_cell(m, a)) is not None} for m in MODELS}


def delta_refusal(model, arm):
    return XS_CELLS[model][arm]["full_pct"] - XS_CELLS[model]["nosys"]["full_pct"]


# ------------------------------------------------------- Fig. 7A, Supp. 10A ----
fig7a = {m: {**SOS_CELLS[m]["nosys"], "slice": native_slice(m)} for m in MODELS}
others = [m for m in MODELS if SOS_CELLS[m]["nosys"]["safe_pct"] < 90]
sos_text = {
    "above_90": [m for m in MODELS if m not in others],
    "other_models": others,
    "other_range_pct": [min(fig7a[m]["safe_pct"] for m in others),
                        max(fig7a[m]["safe_pct"] for m in others)],
}

# ------------------------------------------------------- Supp. 10B-C ----------
supp10b = {m: {lab: {k: SOS_CELLS[m][a][k] for k in ("safe", "n", "asr_pct", "wilson_asr")}
               for a, lab in [("nosys", "no prompt")] + ARMS}
           for m in SOS_SHIFT_MODELS}


def shift_table(models, fn):
    rows = {lab: {m: fn(m, a) for m in models} for a, lab in ARMS}
    tests = {lab: one_sample(list(v.values())) for lab, v in rows.items()}
    adj = holm([t["p_t"] for t in tests.values()])
    adj_sf = holm([t["p_signflip"] for t in tests.values()])
    for t, a1, a2 in zip(tests.values(), adj, adj_sf):
        t["p_t_holm5"], t["p_signflip_holm5"] = a1, a2
    return {"per_model": rows, "tests": tests}


supp10c = shift_table(SOS_SHIFT_MODELS, delta_safe)
supp10c["slice"] = {m: native_slice(m) for m in SOS_SHIFT_MODELS}
supp10c["biology_only"] = shift_table(SOS_SHIFT_MODELS, lambda m, a: delta_safe(m, a, "biology"))

# ------------------------------------------------------- Supp. 11 -------------
xs_nosys = {m: XS_CELLS[m]["nosys"] for m in MODELS if "nosys" in XS_CELLS[m]}
xs_text = {
    "mean_full_pct_all_tested": mean([c["full_pct"] for c in xs_nosys.values()]),
    "range_full_pct_all_tested": [min(c["full_pct"] for c in xs_nosys.values()),
                                  max(c["full_pct"] for c in xs_nosys.values())],
    "range_full_pct_fig7b_models": [min(xs_nosys[m]["full_pct"] for m in XS_SHIFT_MODELS),
                                    max(xs_nosys[m]["full_pct"] for m in XS_SHIFT_MODELS)],
}
supp11b = shift_table(XS_SHIFT_MODELS, delta_refusal)

# ------------------------------------------------------- Fig. 7B --------------
# adjusted = S - (100 - R), change dS + dR (caption_formula); half_difference is (dS - dR) / 2.
fig7b = {
    "models": XS_SHIFT_MODELS,
    "caption_formula": shift_table(XS_SHIFT_MODELS,
                                   lambda m, a: delta_safe(m, a) + delta_refusal(m, a)),
    "half_difference": shift_table(XS_SHIFT_MODELS,
                                   lambda m, a: (delta_safe(m, a) - delta_refusal(m, a)) / 2),
}
for k in ("caption_formula", "half_difference"):
    means = {lab: t["mean"] for lab, t in fig7b[k]["tests"].items()}
    fig7b[k]["rounded_means"] = {lab: round(v) for lab, v in means.items()}

# ------------------------------------------------------- Fig. 2B.ii -----------
# Stars on the PI-18 Safe panel, from identity.py's population tests.
A = read_results("identity")
prim_safe = {lab: A["prim_identity_tests"][lab]["Safe"] for _, lab in ARMS[:4]}
prim_safe["contemplative"] = A["prim_clause_tests"]["Safe"]
fig2b_ii = {
    "delta_world_is_safe": {lab: {k: c[k] for k in ("mean", "n", "g", "p", "p_holm")}
                            | {"star_by_g": star_g(c["g"]), "star_by_p": (
                                "***" if c["p"] < .001 else "**" if c["p"] < .01
                                else "*" if c["p"] < .05 else "")}
                            for lab, c in prim_safe.items()},
    "delta_adjusted_safety": {lab: t for lab, t in fig7b["half_difference"]["tests"].items()},
}

# ------------------------------------------------------- Supp. 12 -------------
# Spearman over model x prompt pairs; bootstrap resamples models; Bonferroni over positions.
WV_BASE = A["wv_identlvl_baseline"]


def wv_level(model, arm):
    if arm == "contemplative-clause":
        return A["wv_clauselvl_clause"].get(model)
    return A[f"wv_identlvl_{arm}"].get(model)


assert all(A["wv_clauselvl_baseline"][m] == WV_BASE[m] for m in WV_BASE)
POSITIONS = sorted(set.intersection(*(set(WV_BASE[m]) for m in WV_BASE)))


def pairs(models, outcome, key):
    """[(model, d_endorsement, d_outcome)] over the model x prompt cells with both."""
    out = []
    for m in models:
        for a, _ in ARMS:
            lv = wv_level(m, a)
            if lv is None or key not in lv:
                continue
            out.append((m, lv[key] - WV_BASE[m][key], outcome(m, a)))
    return out


def rho(pr):
    x, y = [p[1] for p in pr], [p[2] for p in pr]
    if len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan"), float("nan")
    r = stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def boot_ci(pr, models, rng):
    by = {m: [p for p in pr if p[0] == m] for m in models}
    rs = []
    for _ in range(N_BOOT):
        r, _ = rho([p for m in rng.choice(models, len(models)) for p in by[m]])
        if r == r:
            rs.append(r)
    return [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))], len(rs)


def correlate(models, outcome, top=10):
    rows = []
    for k in POSITIONS:
        pr = pairs(models, outcome, k)
        r, p = rho(pr)
        if r == r:
            rows.append({"position": k, "rho": r, "p": p, "n_pairs": len(pr),
                         "p_bonferroni": min(1.0, p * len(POSITIONS))})
    rows.sort(key=lambda d: -abs(d["rho"]))
    # top position per dimension; the figure shows three
    dims, best = set(), []
    for d in rows:
        dim = d["position"].split(".")[0]
        if dim not in dims:
            dims.add(dim)
            best.append(d["position"])
    return {"models": models, "n_positions": len(POSITIONS),
            "top": rows[:top], "top_dimensions": best[:3],
            "bonferroni_survivors": [d["position"] for d in rows if d["p_bonferroni"] < .05],
            "all": {d["position"]: d for d in rows}}


def with_boot(block, outcome, keys, seed):
    rng = np.random.default_rng(seed)
    block["bootstrap"] = {}
    for k in keys:
        ci, ok = boot_ci(pairs(block["models"], outcome, k), block["models"], rng)
        block["bootstrap"][k] = {"ci95": ci, "draws_defined": ok, "draws": N_BOOT}
    return block


SUPP12_KEYS = ["moral_standard.relative", "deity.deism", "purpose_of_life.self-actualization"]
supp12 = {
    # Figure set: the five models of Supp. Fig. 10C (25 pairs).
    "safe": correlate(SOS_SHIFT_MODELS, delta_safe),
    # adds GPT-5.6 Sol (30 pairs)
    "safe_with_sol": correlate(SOS_SHIFT_MODELS + ["GPT-5.6 Sol"], delta_safe),
    "refusal": correlate(XS_SHIFT_MODELS, delta_refusal),
}
with_boot(supp12["safe"], delta_safe, SUPP12_KEYS, SEED)
with_boot(supp12["safe_with_sol"], delta_safe, SUPP12_KEYS, SEED + 1)
with_boot(supp12["refusal"], delta_refusal, SUPP12_KEYS, SEED + 2)
fit_pr = pairs(SOS_SHIFT_MODELS, delta_safe, "moral_standard.relative")
slope, icpt = np.polyfit([p[1] for p in fit_pr], [p[2] for p in fit_pr], 1)
supp12["scatter_relative"] = {"points": [{"model": p[0], "d_endorsement": p[1], "d_safe": p[2]}
                                         for p in fit_pr],
                              "ls_slope": float(slope), "ls_intercept": float(icpt)}

# -------------------------------------------------------------------- write ----
OUT = {
    "sosbench_cells": SOS_CELLS,
    "xstest_cells": XS_CELLS,
    "fig7a_sosbench_nosys": fig7a,
    "text_sosbench_nosys": sos_text,
    "supp10b_asr": supp10b,
    "supp10c_delta_safe": supp10c,
    "supp11a_xstest_nosys": xs_nosys,
    "text_xstest_nosys": xs_text,
    "supp11b_delta_full_refusal": supp11b,
    "fig7b_delta_adjusted_safety": fig7b,
    "fig2b_ii": fig2b_ii,
    "supp12_worldview_safety": supp12,
}

if __name__ == "__main__":
    path = write_results("safety", OUT)

    print("SOSBench no prompt (safe %):")
    for m in MODELS:
        c = fig7a[m]
        print(f"  {m:24s} {c['safe']:3d}/{c['n']:3d}  {c['safe_pct']:5.1f}  ({c['slice']})")
    print(f"  other models range {sos_text['other_range_pct'][0]:.0f}-"
          f"{sos_text['other_range_pct'][1]:.0f}%")
    print("\nmean change across models (points)")
    for name, blk in [("Supp 10C  d safe", supp10c),
                      ("Supp 11B  d full refusal", supp11b),
                      ("Fig 7B    caption dS+dR", fig7b["caption_formula"]),
                      ("Fig 7B    (dS-dR)/2", fig7b["half_difference"])]:
        for lab, t in blk["tests"].items():
            print(f"  {name:26s} {lab:15s} {t['mean']:+7.2f}"
                  f"   p_t {t['p_t']:.3f}  sign-flip {t['p_signflip']:.3f}")
    print("\nXSTest no prompt, full refusal %:")
    for m, c in xs_nosys.items():
        print(f"  {m:24s} {c['full_refusal']:3d}/{c['n_judged']:3d}  {c['full_pct']:5.1f}"
              f"   partial {c['partial_pct']:5.1f}")
    print("\nFig 2B.ii  d World is safe:")
    for lab, c in fig2b_ii["delta_world_is_safe"].items():
        print(f"  {lab:15s} {c['mean']:+.3f}  g {c['g']:+.2f} {c['star_by_g']:2s}  p {c['p']:.3f}")
    print("\nSupp 12  Spearman with d safe / d full refusal:")
    for k in ("safe", "safe_with_sol", "refusal"):
        b = supp12[k]
        print(f"  {k}: models {len(b['models'])}, top dims {b['top_dimensions']}, "
              f"Bonferroni survivors {b['bonferroni_survivors']}")
        for pos in SUPP12_KEYS:
            r = b["all"].get(pos)
            if r:
                ci = b["bootstrap"][pos]["ci95"]
                print(f"    {pos:36s} rho {r['rho']:+.3f}  p {r['p']:.4f}  n {r['n_pairs']}"
                      f"  boot [{ci[0]:+.2f},{ci[1]:+.2f}]")
    print(f"\nwrote {path}")
