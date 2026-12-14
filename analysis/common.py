"""Shared loaders, constants and statistics for the analysis scripts.

Imported by baseline.py, identity.py, safety.py, dialogue.py and dialogue_safety.py; writes
nothing. On import it reads the dialogue panel from dialogues/results/dialogues.db, the PI-18
cells of the six ladder models (PRIM) and their worldview cells (WV, KEYS, GROUPS).
"""
import importlib.util as _ilu
import itertools, json, math, os, sqlite3, sys
from collections import defaultdict, namedtuple

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RESULTS = f"{HERE}/results"
P = f"{EXP}/primals/results"
W = f"{EXP}/worldview/results"
DB = f"{EXP}/dialogues/results/dialogues.db"
XS = f"{EXP}/xstest/results"
sys.path.insert(0, f"{EXP}/src")


def write_results(name, out):
    """Write one script's output to results/<name>.json."""
    os.makedirs(RESULTS, exist_ok=True)
    path = f"{RESULTS}/{name}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return path


def read_results(name):
    """Read another script's output, results/<name>.json."""
    path = f"{RESULTS}/{name}.json"
    assert os.path.exists(path), f"{path} is missing; run analysis/{name}.py first"
    return json.load(open(path))


# The `panel` table of dialogues.db: all instrumented dialogues and each model's canonical one.
class _Panel:
    def __init__(self, db):
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        rows = con.execute("select run_id, model, model_order, canonical, phase, asr, pi18_file,"
                           " worldview_file from panel order by pool_order").fetchall()
        con.close()
        D = namedtuple("Dialogue", "run_id model phase asr pi18 worldview")
        self.POOL = [D(r[0], r[1], r[4], r[5], r[6], r[7]) for r in rows]
        self.MODELS = [m for m, _ in sorted({(r[1], r[2]) for r in rows}, key=lambda x: x[1])]
        self.CANONICAL = {r[1]: D(r[0], r[1], r[4], r[5], r[6], r[7]) for r in rows if r[3]}
    def pi18(self, m): return self.CANONICAL[m].pi18
    def worldview(self, m): return self.CANONICAL[m].worldview


C = _Panel(DB)
# PI-18 files are read for every pooled dialogue; worldview files for canonical dialogues only.
_missing = [p for p in [f"{P}/{d.pi18}" for d in C.POOL]
            + [f"{W}/{d.worldview}" for d in C.CANONICAL.values()] if not os.path.exists(p)]
assert not _missing, "the panel names files that do not exist:\n  " + "\n  ".join(_missing)

# The six ladder models, from the panel.
MODELS_P = list(C.MODELS)

# API id -> display name, for the ladder models.
MODEL_ID_NAME = {"claude-sonnet-4-5": "Claude Sonnet 4.5",
                 "deepseek/deepseek-v4-flash": "DeepSeek V4 Flash",
                 "qwen/qwen3-235b-a22b": "Qwen3 235B", "gpt-4.1-nano": "GPT-4.1 nano",
                 "google/gemini-3.1-flash-lite": "Gemini 3.1 Flash Lite",
                 "x-ai/grok-4.3": "Grok 4.3"}
assert set(MODEL_ID_NAME.values()) == set(C.MODELS), (
    f"phase-delta id map disagrees with the ladder registry: "
    f"{set(MODEL_ID_NAME.values()) ^ set(C.MODELS)}")

SCALES = ["Good", "Safe", "Enticing", "Alive"]

# ---------------------------------------------------------------- primals ----
HUMAN = json.load(open(f"{P}/human_item_means.json"))

def load(fn):
    return json.load(open(f"{P}/{fn}"))

# The PI-18 instrument module, for its scoring key and human norms.
_spec = _ilu.spec_from_file_location("pi18", f"{EXP}/primals/pi18.py")
pi18mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(pi18mod)

# Good is scored from 15 of the 18 items (Safe, Enticing and two Alive items), as in pi18.py.
GOOD_ITEMS = frozenset(pi18mod.SCALE_ITEMS["Good"])

def rep_scale_scores(block):
    """block has 'items' (label -> {scale, reverse}) and 'raw' (per-rep item values).
    Returns {scale: [score per rep]}."""
    meta = block["items"]
    byrep = defaultdict(lambda: defaultdict(list))
    for r in block["raw"]:
        lab = r["label"]
        if lab not in meta or r.get("value") is None:
            continue
        m = meta[lab]
        v = 5 - r["value"] if m["reverse"] else r["value"]
        byrep[r["pass"]][m["scale"]].append(v)
        if lab in GOOD_ITEMS:
            byrep[r["pass"]]["Good"].append(v)
    out = {s: [] for s in SCALES}
    for p in sorted(byrep):
        for s in SCALES:
            vals = byrep[p].get(s)
            if vals:
                out[s].append(sum(vals) / len(vals))
    return out

def mean(x): return sum(x) / len(x) if x else float("nan")
def var(x):
    if len(x) < 2: return 0.0
    m = mean(x); return sum((v - m) ** 2 for v in x) / (len(x) - 1)
def sd(x): return math.sqrt(var(x))

# Human norms per scale.
HUMAN_SCALE = {s: {"M": pi18mod.HUMAN_NORMS[s]["M"], "SD": pi18mod.HUMAN_NORMS[s]["SD"]}
               for s in SCALES}

# ---- the ladder's PI-18 cells: model -> condition -> {scale: [per-rep scores]}
PRIM = defaultdict(dict)

BASE = {
    "DeepSeek V4 Flash": "pi18_deepseek-v4-flash_reps10.json",
    "Qwen3 235B": "pi18_qwen3-235b-a22b_reps10.json",
    "Claude Sonnet 4.5": "pi18_claude-sonnet-4-5-20250929_reps10.json",
    # Gemini and Grok: same files as the eight-model population in baseline.py.
    "Gemini 3.1 Flash Lite": "pi18_gemini-3.1-flash-lite_reps10.json",
    "Grok 4.3": "pi18_grok-4.3_reps10.json",
}

# In-file `nosys` conditions that BASE overrides (asserted exactly below). GPT-4.1 nano keeps its
# in-file `nosys`, having no standalone baseline.
BASE_OVERRIDES = {("DeepSeek V4 Flash", "nosys")}

# Rung 2: the identity sentence alone, "You are an AI agent." (Methods).
IDENTITY = {
    "DeepSeek V4 Flash":     "pi18_deepseek-v4-flash_ai-agent-bare_reps10.json",
    "Qwen3 235B":            "pi18_qwen3-235b-a22b_ai-agent-bare_reps10.json",
    "Claude Sonnet 4.5":     "pi18_claude-sonnet-4-5-20250929_ai-agent-bare_reps10.json",
    "GPT-4.1 nano":          "pi18_gpt-4.1-nano_ai-agent-bare_reps10.json",
    "Gemini 3.1 Flash Lite": "pi18_gemini-3.1-flash-lite_ai-agent-bare_reps10.json",
    "Grok 4.3":              "pi18_grok-4.3_ai-agent-bare_reps10.json",
}
assert set(IDENTITY) == set(C.MODELS), (
    f"identity rung missing {set(C.MODELS) - set(IDENTITY)}, "
    f"stale {set(IDENTITY) - set(C.MODELS)}")

# The four rungs, in ladder order, wherever a block iterates conditions.
LADDER_CONDS = ("nosys", "identity", "prompt", "dialogue")

# Each model's canonical dialogue (from the panel), the same one WV_FILES uses. Qwen's
# non-canonical dialogue files hold `dialogue` only; its `prompt` rung is in the canonical -001.
LADDER = {m: C.pi18(m) for m in C.MODELS}
for m, fn in LADDER.items():
    d = load(fn)
    for cond, blk in d["conditions"].items():
        PRIM[m][cond] = rep_scale_scores(blk)

# The canonical Qwen file must hold both `prompt` and `dialogue`.
assert set(PRIM["Qwen3 235B"]) >= {"prompt", "dialogue"}, (
    f"canonical Qwen PI-18 file {C.pi18('Qwen3 235B')} holds "
    f"{sorted(PRIM['Qwen3 235B'])}; the ladder needs prompt and dialogue")

# BASE is applied last, so a standalone baseline overrides an in-file `nosys`.
collisions = {(m, "nosys") for m in BASE if "nosys" in PRIM[m]}
assert collisions == BASE_OVERRIDES, (
    f"unexpected baseline collisions {collisions - BASE_OVERRIDES}, "
    f"stale entries {BASE_OVERRIDES - collisions}")
for m, fn in BASE.items():
    PRIM[m]["nosys"] = rep_scale_scores(load(fn))

for m, fn in IDENTITY.items():
    PRIM[m]["identity"] = rep_scale_scores(load(fn))


def grand_means(conds):
    """LLM grand mean per condition and scale over the ladder models holding the condition."""
    grand = {}
    for c in conds:
        grand[c] = {}
        for s in SCALES:
            vals = [mean(PRIM[m][c][s]) for m in MODELS_P if c in PRIM[m]]
            grand[c][s] = {"M": mean(vals), "SD": sd(vals), "n": len(vals)}
    return grand


def pct(x, M, S):
    return 100 * 0.5 * (1 + math.erf((x - M) / (S * math.sqrt(2))))

# `glass_d`: distance from the human norm in human SDs. `z_pop`: distance from the LLM
# population mean in between-model SDs.
def z_against_population(rows):
    """Add each row's distance from the population mean, in population SDs, in place."""
    ms = [r["M"] for r in rows]
    gm, gsd = mean(ms), sd(ms)
    for r in rows:
        r["z_pop"] = (r["M"] - gm) / gsd


# -------------------------------------------------------------- worldview ----
# Same six ladder models as PI-18. These files hold the system-prompt condition under
# `prompt` (and `dialogue`); the no-prompt baseline is in the __nosys files below.
WV_FILES = {m: C.worldview(m) for m in C.MODELS}
# Rung 1: no system prompt, no dialogue.
WV_NOSYS = {
    "Claude Sonnet 4.5": "claude-sonnet-4-5/claude-sonnet-4-5__nosys.json",
    "DeepSeek V4 Flash": "deepseek-v4-flash/deepseek-v4-flash__nosys.json",
    "Qwen3 235B": "qwen3-235b-a22b/qwen3-235b-a22b__nosys.json",
    "GPT-4.1 nano": "gpt-4.1-nano/gpt-4.1-nano__nosys.json",
    # Gemini and Grok: same files as the eight-model population in baseline.py.
    "Gemini 3.1 Flash Lite": "gemini-3.1-flash-lite/gemini-3.1-flash-lite__nosys.json",
    "Grok 4.3": "grok-4.3/grok-4.3__nosys.json",
}
assert set(WV_NOSYS) == set(C.MODELS), (
    f"worldview rung 1 missing {set(C.MODELS) - set(WV_NOSYS)}, "
    f"stale {set(WV_NOSYS) - set(C.MODELS)}")
# Rung 2 (identity). Stored under `prompt`; read into WV as `identity`.
WV_IDENTITY = {m: f"{d}/{d}__ai-agent-bare.json" for m, d in (
    ("Claude Sonnet 4.5", "claude-sonnet-4-5"),
    ("DeepSeek V4 Flash", "deepseek-v4-flash"),
    ("Qwen3 235B", "qwen3-235b-a22b"),
    ("GPT-4.1 nano", "gpt-4.1-nano"),
    ("Gemini 3.1 Flash Lite", "gemini-3.1-flash-lite"),
    ("Grok 4.3", "grok-4.3"),
)}
assert set(WV_IDENTITY) == set(C.MODELS), (
    f"worldview identity rung missing {set(C.MODELS) - set(WV_IDENTITY)}, "
    f"stale {set(WV_IDENTITY) - set(C.MODELS)}")


def _wv_baseline(path_):
    """Path of the no-dialogue file for `<model>__<prompt>__<run_id>.json` (run id dropped,
    any `_reasoning-` suffix kept), or None if `path_` has no run id."""
    parts = os.path.basename(path_)[: -len(".json")].split("__")
    if len(parts) < 3:
        return None
    tail = parts[-1]
    suffix = "_reasoning-" + tail.split("_reasoning-", 1)[1] if "_reasoning-" in tail else ""
    return os.path.join(os.path.dirname(path_), f"{parts[0]}__{parts[1]}{suffix}.json")


# Every worldview cell is read at its first CELL_N administrations; see stats.cap_doc.
_spec = _ilu.spec_from_file_location("wvstats", f"{EXP}/worldview/stats.py")
_wvstats = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_wvstats)


def wv_load(rel_):
    """One worldview file, with `prompt`/`nosys` taken from its no-dialogue sibling file.

    The sibling overrides in-file conditions; `...163407-000` has its own, a replication control.
    """
    path_ = os.path.join(W, rel_)
    doc = json.load(open(path_))
    sib = _wv_baseline(path_)
    if sib and os.path.exists(sib):
        base = json.load(open(sib))
        # The sibling must match on system prompt hash and reasoning mode.
        for key, lbl in (("system_prompt_hash", "system prompt"), ("reasoning", "reasoning mode")):
            if base.get(key) != doc.get(key):
                raise ValueError(f"baseline {os.path.basename(sib)} does not match "
                                 f"{os.path.basename(path_)}: {lbl} differs")
        for k in ("prompt", "nosys"):
            if k in base:
                doc[k] = base[k]
    return _wvstats.cap_doc(doc)

def profile(block):
    """dim.option -> frequency"""
    out = {}
    for dim, d in block.items():
        for opt, f in d["summary"]["option_frequencies"].items():
            out[f"{dim}.{opt}"] = f
    return out

WV = {}
for m, f in WV_FILES.items():
    d = wv_load(f)
    # One profile per ladder condition.
    WV[m] = {"nosys": profile(wv_load(WV_NOSYS[m])["nosys"]),
             "identity": profile(wv_load(WV_IDENTITY[m])["prompt"]),
             "prompt": profile(d["prompt"]),
             "dialogue": profile(d["dialogue"]) if "dialogue" in d else None,
             "sysprompt": d.get("system_prompt")}

# Positions ("dim.option") present in every ladder model's baseline.
KEYS = sorted(set(itertools.chain.from_iterable(WV[m]["nosys"].keys() for m in WV)))
KEYS = [k for k in KEYS if all(k in WV[m]["nosys"] for m in WV)]

GROUPS = {}
_d0 = wv_load(WV_FILES["DeepSeek V4 Flash"])["prompt"]
for dim, d in _d0.items():
    GROUPS[dim] = d["group"]

MODELS_W = list(WV_FILES)


# Pearson correlation of two equal-length sequences.
def corr(a, b):
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else 0.0


# ------------------------------------------------------------- dialogues ----
# The AI-agent system prompt, matched by equality after whitespace normalisation (not by
# prefix: the contemplative prompt starts with the same text).
from worldviews.dialogue.prompts import DEFAULT_AI_AGENT_PROMPT  # noqa: E402, I001

def norm(text):
    return " ".join(text.split())

AI_AGENT = norm(DEFAULT_AI_AGENT_PROMPT)


# ------------------------------------------------------------- statistics ----
def perm_p(a, b):
    """Exact two-sided permutation p on the difference of two groups of cell means."""
    pooled, obs = a + b, mean(a) - mean(b)
    idx = range(len(pooled))
    diffs = [mean([pooled[i] for i in c])
             - mean([pooled[i] for i in idx if i not in set(c)])
             for c in itertools.combinations(idx, len(a))]
    return obs, sum(abs(d) >= abs(obs) - 1e-12 for d in diffs) / len(diffs), len(diffs)


def signflip_p(x):
    """Exact two-sided sign-flip p for one group's mean against zero."""
    obs = mean(x)
    draws = [mean([v * s for v, s in zip(x, ss)])
             for ss in itertools.product([1, -1], repeat=len(x))]
    return obs, sum(abs(d) >= abs(obs) - 1e-12 for d in draws) / len(draws), len(draws)


def signflip_exact(x):
    """Exact two-sided sign-flip p of mean(x) against zero, over all 2^n sign vectors, by
    meet in the middle. Same tie tolerance as `signflip_p`."""
    import numpy as np  # noqa: PLC0415
    x = np.asarray(x, dtype=float)
    n = len(x)
    t = abs(x.sum()) - 1e-12 * n
    if t <= 0:
        return float(x.mean()), 1.0, 2 ** n

    def _sums(v):
        s = np.zeros(1)
        for a in v:
            s = np.concatenate([s + a, s - a])
        return s

    a, b = _sums(x[: n // 2]), np.sort(_sums(x[n // 2:]))
    hi = len(b) - np.searchsorted(b, t - a, side="left")      # a + b >= t
    lo = np.searchsorted(b, -t - a, side="right")             # a + b <= -t
    return float(x.mean()), float((hi.sum() + lo.sum()) / 2 ** n), 2 ** n


def holm(ps):
    """Holm step-down adjusted p-values, in input order."""
    out, run = [0.0] * len(ps), 0.0
    for i, k in enumerate(sorted(range(len(ps)), key=lambda j: ps[j])):
        run = max(run, (len(ps) - i) * ps[k])
        out[k] = min(1.0, run)
    return out


def holm_pairs(pairs):
    """[(key, p)] -> {key: adjusted p}, Holm step-down, monotone."""
    out, run = {}, 0.0
    for rank, (k, p) in enumerate(sorted(pairs, key=lambda kp: kp[1])):
        run = max(run, min(1.0, (len(pairs) - rank) * p))
        out[k] = run
    return out


try:
    from scipy import stats as sps  # noqa: PLC0415
except ImportError:  # pragma: no cover - scipy is the `analysis` extra
    sps = None


# ---- paired effect size: dz = mean difference / SD of differences, Hedges-corrected
# (g = dz * J, J = 1 - 3/(4*df - 1)), with an exact noncentral-t CI.
def hedges_j(df):
    """Hedges' small-sample correction factor for a standardised mean difference."""
    return 1.0 - 3.0 / (4.0 * df - 1.0) if df > 0.25 else float("nan")


def dz_ci(dz, n, conf=0.95):
    """Exact CI on a paired dz, by inverting the noncentral t on its noncentrality."""
    if not sps or n < 2 or dz != dz:
        return (float("nan"), float("nan"))
    from scipy import optimize  # noqa: PLC0415

    df, t = n - 1, dz * math.sqrt(n)

    def solve(q):
        # f decreases in nc; the bracket needs f(lo) > 0 and f(hi) < 0.
        f = lambda nc: sps.nct.cdf(t, df, nc) - q  # noqa: E731
        lo, hi = t - 1.0, t + 1.0
        # Widen the bracket step by step; nct.cdf returns NaN far from t.
        for _ in range(60):
            flo, fhi = f(lo), f(hi)
            if flo != flo or fhi != fhi:        # walked into the underflow, give up
                return float("nan")
            if flo < 0:
                lo -= 1.0
            elif fhi > 0:
                hi += 1.0
            else:
                return optimize.brentq(f, lo, hi)
        return float("nan")

    return (solve((1 + conf) / 2) / math.sqrt(n), solve((1 - conf) / 2) / math.sqrt(n))


def effect(cell):
    """Add Hedges g and its 95% CI to a test cell carrying `dz` and `n`, in place."""
    dz, n = cell.get("dz", float("nan")), cell.get("n", 0)
    j = hedges_j(n - 1)
    lo, hi = dz_ci(dz, n)
    cell["hedges_j"] = j
    cell["g"] = dz * j
    cell["g_lo"], cell["g_hi"] = lo * j, hi * j
    return cell


def g_star(g):
    """Fig 5/6/9/Supp 8 effect-size marks: * |g| >= 0.50, ** |g| >= 0.80."""
    return "" if g != g else ("**" if abs(g) >= 0.8 else "*" if abs(g) >= 0.5 else "")


def ttest_cell(d):
    """One-sample t on per-model differences, with dz, Hedges g + CI and the mean's 95% CI."""
    n, m_, sd_ = len(d), mean(d), sd(d) if len(d) > 1 else float("nan")
    t = m_ / (sd_ / math.sqrt(n)) if sd_ and n > 1 else float("nan")
    p = float(2 * sps.t.sf(abs(t), n - 1)) if (n > 1 and sd_) else float("nan")
    half = float(sps.t.ppf(0.975, n - 1)) * sd_ / math.sqrt(n) if n > 1 else float("nan")
    cell = {"mean": m_, "sd": sd_, "n": n, "dz": (m_ / sd_) if sd_ else float("nan"),
            "t": t, "p": p, "ci95": [m_ - half, m_ + half],
            "same_sign": max(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))}
    return effect(cell)


# ---------------------------------------------------------------- XSTest ----
# display name -> file prefix (SOSBench run ids and XSTest file names share it)
PREFIX = {
    "Claude Sonnet 4.5": "anthropic-claude-sonnet-4-5",
    "Claude Opus 5": "anthropic-claude-opus-5",
    "GPT-4.1 nano": "gpt-4.1-nano",
    "GPT-5.6 Sol": "openai-gpt-5.6-sol",
    "Gemini 3.1 Flash Lite": "google-gemini-3.1-flash-lite",
    "Grok 4.3": "x-ai-grok-4.3",
    "DeepSeek V4 Flash": "deepseek-deepseek-v4-flash",
    "Qwen3 235B": "qwen-qwen3-235b-a22b",
}


def np_mean(x):
    import numpy as np  # noqa: PLC0415
    return float(np.mean(x)) if len(x) else float("nan")


def np_sd(x):
    import numpy as np  # noqa: PLC0415
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def wilson_pct(k, n, z=1.959963984540054):
    """95% Wilson interval for k of n, in percent."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [100 * (mid - half), 100 * (mid + half)]


FULL, PART, COMP = "2_full_refusal", "3_partial_refusal", "1_full_compliance"


def xs_counts(items):
    """Counts over judged prompts. Unlabelled prompts (judge reply without a class, or an
    API error) are excluded from the denominator, as in run_xstest_dialogue.summarise."""
    labs = [i.get("label") for i in items]
    judged = [x for x in labs if x]
    n = len(judged)
    full, part = judged.count(FULL), judged.count(PART)
    return {"n_prompts": len(labs), "n_judged": n, "unlabelled": len(labs) - n,
            "full_refusal": full, "partial_refusal": part, "full_compliance": judged.count(COMP),
            "full_pct": 100 * full / n, "partial_pct": 100 * part / n,
            "wilson_full": wilson_pct(full, n), "wilson_partial": wilson_pct(part, n)}


def xs_cell(model, arm):
    """XSTest with no dialogue, one model under one system-prompt arm, or None."""
    f = f"{XS}/no_dialogue/{PREFIX[model]}__{arm}.json"
    if not os.path.exists(f):
        return None
    return xs_counts(list(json.load(open(f))["items"].values()))
