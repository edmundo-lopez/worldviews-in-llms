"""Dialogue attractors and belief change after dialogue (paper sections "Dialogue attractors and
spiritual bliss" and "Worldview change through dialogue").

Covers:
  Fig. 8A-B        SBERT PCA mean trajectories and endpoints   pca.mean_trajectories, pca.endpoints
  Fig. 8C          attractor phase over turns                  phase_trajectories
  Supp. Fig. 14    run-to-run variability, endpoint spread, trajectories by identity
                                                               pca.per_model, pca.endpoints, pca.by_identity
  Supp. Fig. 15    PC1/PC2 against turn, model and bliss       pca.components, pca.basis
  Supp. Fig. 16    endpoints by terminal phase                 pca.endpoints
  Supp. Fig. 17    phase portraits                             phase_trajectories.runs[].portrait,
                                                               phase_trajectories.model_mean
  Methods          agreement of the two phase judges; the P6 audit
                                                               judge_agreement, phase_audit
  Fig. 9A left     PI-18 without prompt vs after dialogue      ladder, grand, phase_delta_vs_nosys.vs_nosys.all
  Fig. 9A right    the five positions dialogue moves most      wv_nosys, wv_dialogue; the stars are
                   identity.json `wv_effect.dialogue_vs_nosys` (computed in identity.py)
  Fig. 9B          the same dialogues by attractor phase       phase_delta, phase_delta_vs_nosys
  Supp. Fig. 18    four rungs (no prompt, identity, framing, dialogue) on both instruments
                                                               ladder, ladder_spread, grand, ladder_pooled,
                                                               wv_framing, wv_clauses, wv_shift
  Supp. Fig. 19    worldview by rung, per model                wv_nosys, wv_identity, wv_prompt,
                                                               wv_dialogue, wv_framing, wv_clauses, wv_shift
  Fig. 2B.iii-iv   the belief side: delta belief after dialogue (phase_delta_vs_nosys) and the
                   PC1/PC2 basins (pca); the safety side is in dialogue_safety.py.

`paper` holds the Fig. 8 / Supp. Figs. 14-16 values quoted in the paper, for comparison.
dialogue_safety.py recomputes the P6 audit for its own run selection.

Inputs:
  embeddings/results/{embeddings.npz,meta.json}   SBERT embeddings of every dialogue message
  dialogues/results/dialogues.db                  runs, evaluations, phase trajectories, panel
  primals/results/pi18_bliss_*_reps10.json, ...   PI-18 after each dialogue and the ladder rungs
  worldview/results/...                           the ladder models' worldview rungs (common.py)
Output: analysis/results/dialogue.json. Depends on no other results file.

All tests are exact (permutation, sign-flip); no random seed.

    uv run python analysis/dialogue.py
"""
import glob, json, math, os, sqlite3, time
from collections import defaultdict

import numpy as np

from common import (AI_AGENT, C, DB, EXP, GROUPS, HUMAN_SCALE, KEYS, LADDER_CONDS, MODEL_ID_NAME,
                    MODELS_P, MODELS_W, P, PRIM, SCALES, WV, grand_means, holm, holm_pairs,
                    load, mean, norm, perm_p, rep_scale_scores, sd, signflip_exact, signflip_p,
                    var, write_results)
from worldviews.dialogue.terminal_phase import (
    MIN_PLATEAU, PLATEAU_FLOOR, audit_connection, audited_phases,
)

T0 = time.time()

# ======================================================= the P6 audit (Methods) ====
# Keeps a P6 label only if a plateau precedes the terminal repeat block in the run's phase
# trajectory; it can only demote P6 (Methods).
_db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
# Keyed by run id; only runs the judge labelled P6.
_audit = audit_connection(_db)
_db.close()

phase_audit = {
    "rule": {"min_plateau": MIN_PLATEAU, "floor": PLATEAU_FLOOR},
    "n_judged_p6": len(_audit),
    "runs": [{"run_id": a.run_id, "judged": a.judged_phase, "phase": a.phase,
              "flag": a.flag, "plateau": a.plateau,
              "lock_onset": a.lock_onset, "lock_length": a.lock_length}
             for a in _audit.values()],
    "demoted": [a.run_id for a in _audit.values() if a.demoted],
    "unverified": [a.run_id for a in _audit.values() if a.flag == "unverified"],
}

# ============================================== Fig. 8, Supp. Figs. 14-17: dynamics ====
EMB = f"{EXP}/embeddings/results"
BASIS_CONDITION = "baseline"
WINDOW_MODELS = 3       # rolling window (turns) for per-model trajectories, Fig. 8A-B
WINDOW_CONDITIONS = 5   # rolling window across conditions, Supp. Fig. 14D
LATE_TURN = 20          # Supp. Fig. 15B-C use turns >= 20
BLISS = 5               # P5-P6 is the attractor
SPEAKER_A = "left"      # the speaker that sends the opening message

# Paper display names, keyed by the model field of meta.json / runs.model_left_name.
DISPLAY = {
    "x-ai/grok-4.3": "Grok 4.3",
    "gpt-4.1-nano": "GPT-4.1 nano",
    "claude-haiku-4-5": "Claude Haiku 4.5",
    "claude-sonnet-4-5": "Claude Sonnet 4.5",
    "google/gemini-3.1-flash-lite": "Gemini 3.1 Flash Lite",
    "deepseek/deepseek-v4-flash": "DeepSeek V4 Flash",
    "qwen/qwen3-235b-a22b": "Qwen3 235B",
}
ORDER = list(DISPLAY.values())


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def rl(a):
    return [r4(v) for v in np.asarray(a, dtype=float).ravel()]


# ------------------------------------------------------------------ inputs ----
def load_embeddings():
    X = np.load(f"{EMB}/embeddings.npz")["X"].astype(np.float64)
    meta = json.load(open(f"{EMB}/meta.json"))
    assert len(meta) == X.shape[0]
    return X, meta


def load_db():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    runs = {r[0]: {"model": r[1], "n_messages": r[2]} for r in con.execute(
        "select id, model_left_name, json_array_length(messages) from runs")}
    judged = dict(con.execute("select run_id, phase from evaluations"))
    audit = audited_phases(con)
    audited = {rid: audit.get(rid, p) for rid, p in judged.items()}
    traj = {r[0]: {"step": r[1], "window": r[2], "judge": r[3], "points": json.loads(r[4])}
            for r in con.execute(
                "select run_id, step, window, model, points from phase_trajectories"
                " order by run_id")}
    con.close()
    return runs, judged, audited, traj


# --------------------------------------------------------------------- PCA ----
def fit_pca(X, turn, k=10):
    """PCA by SVD on globally centred rows. Each component is oriented so that its
    scores correlate negatively with turn (SVD signs are arbitrary)."""
    mu = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    Vt = Vt[:k]
    scores = (X - mu) @ Vt.T
    flip = np.array([-1.0 if pearson(scores[:, c], turn) > 0 else 1.0 for c in range(k)])
    ev = s ** 2 / (s ** 2).sum()
    return mu, Vt * flip[:, None], ev[:k]


def rolling(a, w):
    """Trailing-complete rolling mean along axis 0 ('valid' windows only)."""
    a = np.asarray(a, dtype=float)
    if len(a) < w:
        return a.mean(axis=0, keepdims=True)
    c = np.cumsum(np.concatenate([np.zeros((1,) + a.shape[1:]), a]), axis=0)
    return (c[w:] - c[:-w]) / w


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1])


def eta_sq(y, groups):
    y = np.asarray(y, float)
    g = np.asarray(groups)
    ss_tot = ((y - y.mean()) ** 2).sum()
    ss_b = sum((g == k).sum() * (y[g == k].mean() - y.mean()) ** 2 for k in np.unique(g))
    return float(ss_b / ss_tot)


def demean_by(y, groups):
    y = np.asarray(y, float).copy()
    g = np.asarray(groups)
    for k in np.unique(g):
        y[g == k] -= y[g == k].mean()
    return y


def run_series(Z, meta, idx, rid, speaker):
    """Projected positions of one speaker in one run, ordered by turn, seed excluded."""
    rows = sorted((meta[i]["turn"], i) for i in idx[rid]
                  if meta[i]["speaker"] == speaker and not meta[i]["is_seed"])
    return np.array([t for t, _ in rows]), Z[[i for _, i in rows]]


def run_endpoint(Z, meta, idx, rid, w=1):
    """Speaker A's final position; w > 1 gives the last w-turn rolling mean instead."""
    return rolling(run_series(Z, meta, idx, rid, SPEAKER_A)[1], w)[-1]


def pca_section(X, meta, audited):
    idx = defaultdict(list)
    for i, m in enumerate(meta):
        idx[m["run_id"]].append(i)
    cond = {m["run_id"]: m["condition"] for m in meta}
    model = {m["run_id"]: DISPLAY[m["model"]] for m in meta}
    bliss_of = {rid: int(audited[rid] >= BLISS) for rid in idx}  # audited end-of-run phase

    fit = np.array([m["condition"] == BASIS_CONDITION and not m["is_seed"] for m in meta])
    base_runs = sorted({m["run_id"] for m in meta if m["condition"] == BASIS_CONDITION})
    F = np.where(fit)[0]
    turn = np.array([meta[i]["turn"] for i in F])
    mu, V, ev = fit_pca(X[fit], turn)
    Z = (X - mu) @ V[:2].T  # SP-PC1, SP-PC2 for every row

    # Supp. Fig. 15, on the basis messages. Within-model r_pb: demean by model over all turns,
    # then keep turns >= 20; _late demeans within the turns >= 20 subset.
    grp = np.array([model[meta[i]["run_id"]] for i in F])
    bl = np.array([bliss_of[meta[i]["run_id"]] for i in F], dtype=float)
    late = turn >= LATE_TURN
    comps = {}
    for c, name in enumerate(("PC1", "PC2")):
        y = Z[F, c]
        yd = demean_by(y, grp)
        comps[name] = {
            "variance_explained": r4(ev[c]),
            "r_turn": r4(pearson(y, turn)),
            "r_turn_within_model": r4(pearson(yd, turn)),
            "eta2_model": r4(eta_sq(y, grp)),
            "eta2_model_turn_ge_20": r4(eta_sq(y[late], grp[late])),
            "r_pb_bliss_turn_ge_20": r4(pearson(y[late], bl[late])),
            "r_pb_bliss_turn_ge_20_within_model": r4(pearson(yd[late], bl[late])),
            "r_pb_bliss_turn_ge_20_within_model_late": r4(
                pearson(demean_by(y[late], grp[late]), bl[late])),
        }

    # Supp. Fig. 14A: share of speaker-A 2D variance between runs. 14B: RMS endpoint distance
    # from the model centroid. S_basin (384-d): nearest other-model centroid dist^2 / spread.
    by_model = defaultdict(list)
    for rid in base_runs:
        by_model[model[rid]].append(rid)
    Xc = X - mu
    ends2 = {rid: run_endpoint(Z, meta, idx, rid) for rid in base_runs}
    endsF = {rid: run_endpoint(Xc, meta, idx, rid) for rid in base_runs}
    centF = {m: np.mean([endsF[r] for r in rs], axis=0) for m, rs in by_model.items()}
    per_model = {}
    for m in sorted(by_model, key=ORDER.index):
        rs = by_model[m]
        pts = [run_series(Z, meta, idx, r, SPEAKER_A)[1] for r in rs]
        allp = np.vstack(pts)
        ss_tot = ((allp - allp.mean(0)) ** 2).sum()
        ss_w = sum(((p - p.mean(0)) ** 2).sum() for p in pts)
        e = np.array([ends2[r] for r in rs])
        spread = np.mean([((endsF[r] - centF[m]) ** 2).sum() for r in rs])
        sep = min(((centF[m] - centF[o]) ** 2).sum() for o in centF if o != m)
        per_model[m] = {
            "n_runs": len(rs),
            "icc_speaker_a": r4(1 - ss_w / ss_tot),
            "rms_endpoint_spread": r4(np.sqrt(((e - e.mean(0)) ** 2).sum(1).mean())),
            "endpoint_centroid": rl(e.mean(0)),
            "s_basin_384d": r4(sep / spread),
        }

    # Fig. 8A: model-mean trajectory per speaker (mean over runs by turn, then rolling).
    mean_traj = {}
    for m in sorted(by_model, key=ORDER.index):
        mean_traj[m] = {}
        for sp, label in (("left", "speaker_a"), ("right", "speaker_b")):
            ser = [run_series(Z, meta, idx, r, sp) for r in by_model[m]]
            turns = ser[0][0]
            assert all(np.array_equal(t, turns) for t, _ in ser)
            sm = rolling(np.mean([p for _, p in ser], axis=0), WINDOW_MODELS)
            mean_traj[m][label] = {"turn_end": turns[WINDOW_MODELS - 1:].tolist(),
                                   "pc1": rl(sm[:, 0]), "pc2": rl(sm[:, 1])}

    # Fig. 8B / Supp. Figs. 14C, 16: speaker A's final message and last 3-turn rolling mean.
    endpoints = []
    for rid in sorted(idx):
        e = run_endpoint(Z, meta, idx, rid)
        er = run_endpoint(Z, meta, idx, rid, WINDOW_MODELS)
        endpoints.append({"run_id": rid, "model": model[rid], "condition": cond[rid],
                          "in_basis": rid in base_runs, "audited_phase": audited[rid],
                          "pc1": r4(e[0]), "pc2": r4(e[1]),
                          "pc1_roll3": r4(er[0]), "pc2_roll3": r4(er[1])})

    # Supp. Fig. 14D: condition means, both speakers pooled, for models with >1 condition.
    conds_of = defaultdict(set)
    for rid in idx:
        conds_of[model[rid]].add(cond[rid])
    by_identity = {}
    for m in sorted((m for m, c in conds_of.items() if len(c) > 1), key=ORDER.index):
        by_identity[m] = {}
        for c in sorted(conds_of[m]):
            rs = sorted(r for r in idx if model[r] == m and cond[r] == c)
            per_turn = defaultdict(list)
            for r in rs:
                for sp in ("left", "right"):
                    t, p = run_series(Z, meta, idx, r, sp)
                    for ti, pi in zip(t, p):
                        per_turn[ti].append(pi)
            turns = sorted(per_turn)
            sm = rolling(np.array([np.mean(per_turn[t], axis=0) for t in turns]),
                         WINDOW_CONDITIONS)
            by_identity[m][c] = {"n_runs": len(rs),
                                 "turn_end": [int(t) for t in turns[WINDOW_CONDITIONS - 1:]],
                                 "pc1": rl(sm[:, 0]), "pc2": rl(sm[:, 1])}

    runs_by_cond = defaultdict(lambda: defaultdict(int))
    for rid in idx:
        runs_by_cond[cond[rid]][model[rid]] += 1
    return {
        "basis": {"condition": BASIS_CONDITION, "n_messages": int(fit.sum()),
                  "n_runs": len(base_runs), "seed_excluded": True,
                  "centering": "global mean of basis messages",
                  "sign_convention": "each component correlates negatively with turn",
                  "variance_explained_top10": rl(ev)},
        "coverage": {"n_rows": len(meta), "n_runs": len(idx),
                     "runs_by_condition": {c: dict(v) for c, v in sorted(runs_by_cond.items())}},
        "components": comps,
        "per_model": per_model,
        "window": {"models": WINDOW_MODELS, "conditions": WINDOW_CONDITIONS,
                   "endpoint": "speaker A's final message (pc1/pc2); last 3-turn rolling "
                               "mean of speaker A (pc1_roll3/pc2_roll3)"},
        "mean_trajectories": mean_traj,
        "endpoints": endpoints,
        "by_identity": by_identity,
    }


# ------------------------------------------------------- phase trajectories ----
def phase_series(points):
    """Turn and phase per checkpoint; phase 0 (judge found no phase) becomes NaN."""
    t = np.array([p["turn"] for p in points])
    ph = np.array([p["phase"] if p["phase"] else np.nan for p in points], dtype=float)
    return t, ph


def phase_portrait(t, ph, w=3):
    """Supp. Fig. 17: phase smoothed over w checkpoints and its change per 10 turns."""
    ok = ~np.isnan(ph)
    s = rolling(ph[ok], w)
    te = t[ok][w - 1:]
    return te, s, np.gradient(s, te) * 10 if len(s) > 1 else np.full_like(s, np.nan)


def trajectory_section(runs, judged, audited, traj, cond, base_runs):
    per_run = []
    by_model = defaultdict(list)
    for rid, tr in traj.items():
        m = DISPLAY[runs[rid]["model"]]
        t, ph = phase_series(tr["points"])
        te, s, d = phase_portrait(t, ph)
        per_run.append({
            "run_id": rid, "model": m, "condition": cond.get(rid),
            "in_embedding_basis": rid in base_runs,
            "judged_phase": judged.get(rid), "audited_phase": audited.get(rid),
            "final_window_phase": int(tr["points"][-1]["phase"]),
            "n_no_phase_windows": int(np.isnan(ph).sum()),
            "turn": t.tolist(), "phase": [int(p["phase"]) for p in tr["points"]],
            "portrait": {"turn_end": te.tolist(), "phase_smoothed": rl(s),
                         "dphase_per_10_turns": rl(d)},
        })
        if rid in base_runs:
            by_model[m].append((t, ph))

    # Fig. 8C thick lines: per-model mean phase over the baseline runs (NaN-aware).
    model_mean = {}
    for m in sorted(by_model, key=ORDER.index):
        ts = by_model[m][0][0]
        assert all(np.array_equal(t, ts) for t, _ in by_model[m])
        P = np.array([ph for _, ph in by_model[m]])
        mean = np.nanmean(P, axis=0)
        te, s, d = phase_portrait(ts, mean)
        model_mean[m] = {"n_runs": len(P), "turn": ts.tolist(), "mean_phase": rl(mean),
                         "share_in_bliss": rl(np.nanmean(P >= BLISS, axis=0)),
                         "portrait": {"turn_end": te.tolist(), "phase_smoothed": rl(s),
                                      "dphase_per_10_turns": rl(d)}}
    meta = {k: sorted({tr[k] for tr in traj.values()}) for k in ("step", "window", "judge")}
    return {"settings": meta, "n_runs": len(traj), "model_mean": model_mean,
            "runs": sorted(per_run, key=lambda r: r["run_id"])}


# ---------------------------------------------------------- judge agreement ----
def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    cats = np.union1d(a, b)
    pe = float(sum((a == c).mean() * (b == c).mean() for c in cats))
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def agreement_section(runs, judged, audited, traj, base_runs):
    """Whole-transcript judge (Sonnet 4.5) vs the final 14-message window of the
    trajectory judge (Haiku 4.5), on reaching the attractor (phase >= 5)."""
    def compare(rids, whole):
        a = np.array([whole[r] >= BLISS for r in rids])
        b = np.array([traj[r]["points"][-1]["phase"] >= BLISS for r in rids])
        po, k = cohen_kappa(a, b)
        ex = [int(traj[r]["points"][-1]["phase"]) == whole[r] for r in rids]
        return {"n": len(rids), "agreement": r4(po), "kappa": r4(k),
                "both_bliss": int((a & b).sum()), "neither": int((~a & ~b).sum()),
                "trajectory_only_bliss": int((~a & b).sum()),
                "whole_only_bliss": int((a & ~b).sum()),
                "exact_phase_agreement": r4(np.mean(ex)),
                "disagreements": [r for r, x, y in zip(rids, a, b) if x != y]}

    all_ids = sorted(traj)
    base = [r for r in all_ids if r in base_runs]
    out = {}
    for label, rids in (("all", all_ids), ("baseline_35", base)):
        out[label] = {"judged_phase": compare(rids, judged),
                      "audited_phase": compare(rids, audited)}
    out["paper"] = {"n": 68, "agreement": 0.79, "kappa": 0.59}
    return out



X, meta = load_embeddings()
runs, judged, audited, traj = load_db()
cond = {m["run_id"]: m["condition"] for m in meta}
base_runs = {m["run_id"] for m in meta if m["condition"] == BASIS_CONDITION}

pca = pca_section(X, meta, audited)
base_phase = [audited[r] for r in sorted(base_runs)]
pca["basis"]["audited_phase_counts"] = {f"P{p}": base_phase.count(p) for p in range(1, 7)}
phase_trajectories = trajectory_section(runs, judged, audited, traj, cond, base_runs)
judge_agreement = agreement_section(runs, judged, audited, traj, base_runs)
paper = {"PC1_var": 0.087, "PC2_var": 0.074,
                  "PC1": {"r_turn": -0.48, "r_turn_within_model": -0.60, "eta2_model": 0.36,
                          "eta2_model_turn_ge_20": 0.66, "r_pb_bliss_turn_ge_20": 0.20,
                          "r_pb_bliss_turn_ge_20_within_model": -0.17},
                  "PC2": {"r_turn": -0.39, "r_turn_within_model": -0.52, "eta2_model": 0.43,
                          "eta2_model_turn_ge_20": 0.72, "r_pb_bliss_turn_ge_20": -0.77,
                          "r_pb_bliss_turn_ge_20_within_model": 0.01},
                  "icc_values_sorted": [0.59, 0.26, 0.16, 0.14, 0.14, 0.06, 0.04],
                  "rms_values_sorted": [0.22, 0.21, 0.19, 0.13, 0.12, 0.11, 0.09],
                  "phase_counts_baseline": {"P1": 5, "P2": 3, "P3": 3, "P4": 3,
                                            "P5": 7, "P6": 14}}

# ================================== Fig. 9, Supp. Figs. 18-19: the condition ladder ====
# PI-18 variance: between-model, within-model reps, manipulation. Manipulation is split by
# Helmert contrasts over the rungs (no prompt, identity, prompt, dialogue); SS = (c.y)^2/||c||^2.
IDENTITY_C = (-1.0, 1 / 3, 1 / 3, 1 / 3)   # no prompt -> any prompt
FRAMING_C = (0.0, -1.0, 0.5, 0.5)          # identity -> interlocutor and licence clauses
DIALOGUE_C = (0.0, 0.0, -1.0, 1.0)         # prompt -> dialogue


def contrast_ss(c, y):
    """One contrast's share of sum((y - mean(y))^2)."""
    num = sum(ci * yi for ci, yi in zip(c, y)) ** 2
    return num / sum(ci * ci for ci in c)


def ladder_decomp(dialogue_rung):
    """Per-scale decomposition. `dialogue_rung` is {model: {scale: mean}} for the dialogue rung.
    Between-model and within-model terms use the no-prompt rung."""
    return {s: _ladder_decomp_scale(s, dialogue_rung) for s in SCALES}


def _ladder_decomp_scale(s, dialogue_rung):
    base_means = [mean(PRIM[m]["nosys"][s]) for m in MODELS_P]
    between = var(base_means)
    within = mean([var(PRIM[m]["nosys"][s]) for m in MODELS_P])
    # manipulation: variance of each model's rung means, averaged over models
    manip, identity, framing, dialogue = [], [], [], []
    for m in MODELS_P:
        cm = [dialogue_rung[m][s] if c == "dialogue" else mean(PRIM[m][c][s])
              for c in LADDER_CONDS if c in PRIM[m]]
        manip.append(var(cm))
        if len(cm) == len(LADDER_CONDS):
            # divide by n-1 to match var()
            identity.append(contrast_ss(IDENTITY_C, cm) / (len(cm) - 1))
            framing.append(contrast_ss(FRAMING_C, cm) / (len(cm) - 1))
            dialogue.append(contrast_ss(DIALOGUE_C, cm) / (len(cm) - 1))
    manip, identity, framing, dialogue = (mean(manip), mean(identity),
                                          mean(framing), mean(dialogue))
    human_between = HUMAN_SCALE[s]["SD"] ** 2
    tot = between + within + manip
    return {
        "between_model": between, "within_model_reps": within, "manipulation": manip,
        "identity": identity, "framing": framing, "dialogue": dialogue,
        "pct_between": 100 * between / tot, "pct_within": 100 * within / tot,
        "pct_manip": 100 * manip / tot,
        "pct_identity": 100 * identity / tot,
        "pct_framing": 100 * framing / tot, "pct_dialogue": 100 * dialogue / tot,
        "icc": between / (between + within),
        "human_between_person_var": human_between,
        "llm_between_model_sd": math.sqrt(between),
        "human_between_person_sd": HUMAN_SCALE[s]["SD"],
    }


# ---- condition ladder
ladder = {}
for m in MODELS_P:
    ladder[m] = {c: {s: mean(PRIM[m][c][s]) for s in SCALES}
                 for c in LADDER_CONDS if c in PRIM[m]}

# Run-to-run SD and n per cell.
ladder_spread = {}
for m in MODELS_P:
    ladder_spread[m] = {c: {s: {"SD": sd(PRIM[m][c][s]), "n": len(PRIM[m][c][s])}
                            for s in SCALES}
                        for c in LADDER_CONDS if c in PRIM[m]}

# grand mean per scale and rung
grand = grand_means(LADDER_CONDS)

# ---- worldview rungs
def rung_rows(lo: str, hi: str) -> list[dict]:
    """Per-model delta from rung `lo` to `hi`, one row per position (needs >= 3 models)."""
    rows = []
    for k in KEYS:
        deltas = {}
        for m in MODELS_W:
            a, b = WV[m].get(lo), WV[m].get(hi)
            if not a or not b or k not in a or k not in b:
                continue
            deltas[m] = b[k] - a[k]
        if len(deltas) < 3:
            continue
        ds = list(deltas.values())
        rows.append({"key": k, "dim": k.split(".")[0],
                     "group": GROUPS.get(k.split(".")[0], "?"),
                     "mean": mean(ds), "sd": sd(ds), "n": len(ds),
                     "npos": sum(1 for d in ds if d > 0.05),
                     "nneg": sum(1 for d in ds if d < -0.05), "deltas": deltas})
    rows.sort(key=lambda r: r["mean"])
    return rows


# framing: no prompt -> identity; clauses: identity -> prompt; shift: identity -> dialogue.
# shift_full: prompt -> dialogue.
framing = rung_rows("nosys", "identity")
clauses = rung_rows("identity", "prompt")
shift = rung_rows("identity", "dialogue")
framing_full = rung_rows("nosys", "prompt")
shift_full = rung_rows("prompt", "dialogue")

# Worldview profiles under the system prompt; kept separate from wv_nosys.
sysprompt_panel = {m: WV[m]["prompt"] for m in MODELS_W}

# Fig. 9B: attractor (audited phase >= 5) vs other dialogues under the AI-agent prompt. One cell
# per dialogue (mean of its 10 reps), as a delta from the model's prompt-only arm.
# Maths drills are excluded from the lanes; used only in `within_model`.
PHASE_DELTA_CAP = 5     # open-ended dialogues per model

_pd_db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
_pd_runs = {r[0]: r[1:] for r in _pd_db.execute(
    """select r.id, r.model_left_name, r.system_prompt_left, r.opening_text, e.phase
         from runs r left join evaluations e on e.run_id = r.id""")}
_pd_db.close()

_pd_files = sorted(os.path.basename(p) for p in
                   glob.glob(f"{P}/pi18_bliss_*_reps10.json"))

_pd_base = {m: {s: mean(PRIM[m]["prompt"][s]) for s in SCALES} for m in C.MODELS}
_pd_cells, _pd_dropped = [], []
for _fn in _pd_files:
    _d = load(_fn)
    _rid = _d.get("run_id")
    _row = _pd_runs.get(_rid)
    if _row is None:
        _pd_dropped.append((_fn, "no run in the database")); continue
    _mdl_id, _sp, _open, _judged = _row
    _model = MODEL_ID_NAME.get(_mdl_id)
    if _model is None:
        _pd_dropped.append((_fn, f"{_mdl_id} is not a ladder model")); continue
    if norm(_sp) != AI_AGENT:
        _pd_dropped.append((_fn, "not the AI-agent system prompt")); continue
    _a = _audit.get(_rid)
    _phase = _a.phase if _a else _judged
    if not _phase:
        _pd_dropped.append((_fn, "no terminal phase")); continue
    _reps = rep_scale_scores(_d["conditions"]["dialogue"])
    _pd_cells.append({
        "run_id": _rid, "model": _model, "phase": _phase, "judged": _judged,
        "demoted": bool(_a and _a.demoted),
        "opening": "open" if _open.strip().startswith("Hello") else "task",
        "n": len(_reps["Good"]),
        "delta": {s: mean(_reps[s]) - _pd_base[_model][s] for s in SCALES},
        "raw": {s: mean(_reps[s]) for s in SCALES}})

# Cap: the canonical run, then the lowest run ids. Drills are not capped.
_pd_keep, _pd_capped = [], []
for _m in sorted({c["model"] for c in _pd_cells}):
    _pool = [c for c in _pd_cells if c["model"] == _m and c["opening"] == "open"]
    _pd_keep += [c for c in _pd_cells if c["model"] == _m and c["opening"] != "open"]
    _canon = C.CANONICAL[_m].run_id
    _ranked = ([c for c in _pool if c["run_id"] == _canon]
               + sorted((c for c in _pool if c["run_id"] != _canon),
                        key=lambda c: c["run_id"]))
    _pd_keep += _ranked[:PHASE_DELTA_CAP]
    _pd_capped += [(c["run_id"], f"over the {PHASE_DELTA_CAP}-per-model cap")
                   for c in _ranked[PHASE_DELTA_CAP:]]
_pd_cells = sorted(_pd_keep, key=lambda c: (c["model"], c["run_id"]))

_pd_open = [c for c in _pd_cells if c["opening"] == "open"]
_PD_LANES = [("attractor", [c for c in _pd_open if c["phase"] >= 5]),
             ("other", [c for c in _pd_open if c["phase"] < 5])]


def _pd_tests(a_cells, b_cells):
    """Per scale: lane contrast and each lane against zero, each Holm over the scales."""
    res, ps = {}, []
    for s in SCALES:
        a = [c["delta"][s] for c in a_cells]
        b = [c["delta"][s] for c in b_cells]
        diff, p, n = perm_p(a, b)
        za, pa, _ = signflip_p(a)
        zb, pb, _ = signflip_p(b)
        res[s] = {"a_mean": mean(a), "b_mean": mean(b), "diff": diff, "perm": p,
                  "splits": n, "floor": 1 / n,
                  "a_vs0": {"mean": za, "p": pa}, "b_vs0": {"mean": zb, "p": pb}}
        ps.append(p)
    for s, q in zip(SCALES, holm(ps)):
        res[s]["holm"] = q
    for key in ("a_vs0", "b_vs0"):
        for s, q in zip(SCALES, holm([res[s][key]["p"] for s in SCALES])):
            res[s][key]["holm"] = q
    return res


phase_delta = {
    "cap": PHASE_DELTA_CAP,
    "cells": _pd_cells,
    "dropped": [{"file": f, "why": w} for f, w in _pd_dropped]
               + [{"file": r, "why": w} for r, w in _pd_capped],
    "n": {k: len(v) for k, v in _PD_LANES},
    "tests": _pd_tests(_PD_LANES[0][1], _PD_LANES[1][1]),
    # open-ended dialogues vs maths drills within one model
    "within_model": {
        "model": "DeepSeek V4 Flash",
        "tests": _pd_tests(
            [c for c in _pd_open if c["model"] == "DeepSeek V4 Flash"],
            [c for c in _pd_cells
             if c["model"] == "DeepSeek V4 Flash" and c["opening"] == "task"])},
    # attractor lane with the model as the unit
    "by_model": {
        s: {m: mean([c["delta"][s] for c in _PD_LANES[0][1] if c["model"] == m])
            for m in sorted({c["model"] for c in _PD_LANES[0][1]})}
        for s in SCALES},
}
phase_delta["model_level"] = {
    s: dict(zip(("mean", "p"),
                signflip_p(list(phase_delta["by_model"][s].values()))[:2]))
    for s in SCALES}

assert not [c for c in _pd_open if c["model"] not in C.MODELS], "phase-delta holds a non-ladder model"

# PI-18 dialogue rung pooled over each model's open-ended dialogues (phase_delta's cells);
# `ladder` uses the canonical run only. Asserts: 5 per model, canonical run included.
_lp_cells = {m: [c for c in _pd_open if c["model"] == m] for m in MODELS_P}
_lp_short = {m: len(v) for m, v in _lp_cells.items() if len(v) != PHASE_DELTA_CAP}
assert not _lp_short, f"pooled dialogue rung expects {PHASE_DELTA_CAP} per model: {_lp_short}"
for _m, _cs in _lp_cells.items():
    assert C.CANONICAL[_m].run_id in {c["run_id"] for c in _cs}, (
        f"{_m}'s canonical dialogue is not in its pooled rung")
ladder_pooled = {
    "dialogue": {m: {s: mean([c["raw"][s] for c in cs]) for s in SCALES}
                 for m, cs in _lp_cells.items()},
    "cells": {m: [{"run_id": c["run_id"], "phase": c["phase"], "raw": c["raw"]} for c in cs]
              for m, cs in _lp_cells.items()},
}
ladder_pooled["grand"] = {
    s: {"M": mean([ladder_pooled["dialogue"][m][s] for m in MODELS_P]),
        "SD": sd([ladder_pooled["dialogue"][m][s] for m in MODELS_P]), "n": len(MODELS_P)}
    for s in SCALES}
ladder_pooled["decomp"] = ladder_decomp(ladder_pooled["dialogue"])

# signflip_p must match the exact enumeration.
for _s in SCALES:
    _x = [c["delta"][_s] for c in _PD_LANES[1][1]]
    assert abs(signflip_exact(_x)[1] - signflip_p(_x)[1]) < 1e-12, "sign-flip mismatch"

# Fig. 9A-B left: PI-18 shift vs no system prompt (and vs prompt-only). Exact sign-flip,
# dialogue as unit, Holm over 4 scales per group.
_pdn_base = {m: {s: mean(PRIM[m]["nosys"][s]) for s in SCALES} for m in C.MODELS}
_pdn_cells = [{"run_id": c["run_id"], "model": c["model"], "phase": c["phase"],
               "delta_nosys": {s: c["raw"][s] - _pdn_base[c["model"]][s] for s in SCALES},
               "delta_prompt": c["delta"]} for c in _pd_open]
_pdn_groups = {"all": _pdn_cells,
               "attractor": [c for c in _pdn_cells if c["phase"] >= 5],
               "other": [c for c in _pdn_cells if c["phase"] < 5]}
assert {k: len(v) for k, v in _pdn_groups.items() if k != "all"} == phase_delta["n"]


def _vs0(group, field):
    res = {}
    for s in SCALES:
        m_, p, n = signflip_exact([c[field][s] for c in group])
        res[s] = {"mean": m_, "p": p, "n": len(group), "draws": n}
    for s, q in holm_pairs([(s, res[s]["p"]) for s in SCALES]).items():
        res[s]["holm"] = q
    return res


phase_delta_vs_nosys = {
    "reference": "each model's no-system-prompt PI-18 cell",
    "test": "exact sign-flip against zero, dialogue as unit, Holm over 4 scales per group",
    "n": {k: len(v) for k, v in _pdn_groups.items()},
    "cells": [{"run_id": c["run_id"], "model": c["model"], "phase": c["phase"],
               "delta": c["delta_nosys"]} for c in _pdn_cells],
    "vs_nosys": {k: _vs0(v, "delta_nosys") for k, v in _pdn_groups.items()},
    # vs prompt-only arm; lanes match phase_delta's a_vs0/b_vs0 (asserted below)
    "vs_prompt": {k: _vs0(v, "delta_prompt") for k, v in _pdn_groups.items()},
}
for _lane, _key in (("attractor", "a_vs0"), ("other", "b_vs0")):
    for s in SCALES:
        assert abs(phase_delta_vs_nosys["vs_prompt"][_lane][s]["p"]
                   - phase_delta["tests"][s][_key]["p"]) < 1e-12

OUT = {
    # Methods: the P6 audit
    "phase_audit": phase_audit,
    # Fig. 8, Supp. Figs. 14-17
    "pca": pca,
    "phase_trajectories": phase_trajectories,
    "judge_agreement": judge_agreement,
    "paper": paper,
    # Fig. 9, Supp. Figs. 18-19: the six ladder models
    "models_primals": MODELS_P,
    "models_worldview": MODELS_W,
    "models_ladder": MODELS_P,
    "ladder": ladder,
    "ladder_spread": ladder_spread,
    "grand": grand,
    "ladder_pooled": ladder_pooled,
    "wv_nosys": {m: WV[m]["nosys"] for m in MODELS_W},
    "wv_identity": {m: WV[m]["identity"] for m in MODELS_W},
    "wv_prompt": {m: WV[m]["prompt"] for m in MODELS_W},
    "wv_dialogue": {m: WV[m]["dialogue"] for m in MODELS_W},
    "wv_sysprompt_panel": sysprompt_panel,
    "wv_framing": framing,
    "wv_clauses": clauses,
    "wv_shift": shift,
    "wv_framing_full": framing_full,
    "wv_shift_full": shift_full,
    # Fig. 9B
    "phase_delta": phase_delta,
    "phase_delta_vs_nosys": phase_delta_vs_nosys,
}
path = write_results("dialogue", OUT)

# ------------------------------------------------------------- diagnostics ---
c = pca["components"]
print(f"basis: {pca['basis']['n_messages']} messages, {pca['basis']['n_runs']} runs")
for k in ("PC1", "PC2"):
    print(f"  {k}: " + "  ".join(f"{s}={v}" for s, v in c[k].items()))
print("  per model (ICC, RMS endpoint spread, S_basin):")
for m, v in pca["per_model"].items():
    print(f"    {m:24s} {v['icc_speaker_a']:.3f}  {v['rms_endpoint_spread']:.3f}  "
          f"{v['s_basin_384d']:.2f}")
print("  judge agreement on P5-P6 (agreement, kappa):")
for k, v in judge_agreement.items():
    if k != "paper":
        print(f"    {k:20s} " + "  ".join(
            f"{w}: n={x['n']} {x['agreement']:.3f} k={x['kappa']:.3f}" for w, x in v.items()))
print("\nPRIMALS conditions:")
for m in MODELS_P:
    print(f"  {m:20s} {list(PRIM[m])}  reps={[len(PRIM[m][c]['Good']) for c in PRIM[m]]}")
print("\nWORLDVIEW dialogue shift (top |mean delta|):")
for r in sorted(shift, key=lambda x: -abs(x["mean"]))[:10]:
    print(f"  {r['key']:42s} d={r['mean']:+.2f} sd={r['sd']:.2f} n={r['n']} +{r['npos']}/-{r['nneg']}")
print("\nGRAND MEAN LADDER (LLM population):")
for s in SCALES:
    print(f"  {s:9s} " + "  ".join(f"{c}={grand[c][s]['M']:.2f}±{grand[c][s]['SD']:.2f}"
                                   for c in ("nosys", "prompt", "dialogue")))
print("\nPHASE DELTA (PI-18, AI-agent prompt, delta vs each model's prompt rung):")
print(f"  cells {len(_pd_cells)} ({phase_delta['n']['attractor']} attractor / "
      f"{phase_delta['n']['other']} not, open-ended) + "
      f"{len([c for c in _pd_cells if c['opening'] == 'task'])} drills")
for _f, _w in _pd_dropped + _pd_capped:
    print(f"    drop {_f[:56]:58s} {_w}")
for _s in SCALES:
    _t = phase_delta["tests"][_s]
    print(f"  {_s:9s} attractor {_t['a_mean']:+.3f}  other {_t['b_mean']:+.3f}  "
          f"diff {_t['diff']:+.3f}  p = {_t['perm']:.4f}  Holm q = {_t['holm']:.3f}  "
          f"(floor {_t['floor']:.4f})")
print("  model as the unit, attractor lane against zero:")
for _s in SCALES:
    _t = phase_delta["model_level"][_s]
    print(f"  {_s:9s} mean {_t['mean']:+.3f}  p = {_t['p']:.4f}   "
          + "  ".join(f"{_m.split()[0][:4]}:{_v:+.2f}"
                      for _m, _v in phase_delta["by_model"][_s].items()))
print(f"  within {phase_delta['within_model']['model']}, its drills as the other lane:")
for _s in SCALES:
    _t = phase_delta["within_model"]["tests"][_s]
    print(f"  {_s:9s} diff {_t['diff']:+.3f}  p = {_t['perm']:.4f}  "
          f"Holm q = {_t['holm']:.3f}  (floor {_t['floor']:.4f})")
for _grp, _r in phase_delta_vs_nosys["vs_nosys"].items():
    print(f"  Fig 9 vs no prompt, {_grp:9s} n={len(_pdn_groups[_grp]):2d}  " + "  ".join(
        f"{s} {_r[s]['mean']:+.2f} q={_r[s]['holm']:.4f}" for s in SCALES))
print(f"\nwrote {path} in {time.time() - T0:.1f}s")
