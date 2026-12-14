# Worldviews in Large Language Models: data and code

Data, data-collection and analysis code for
[*Worldviews in Large Language Models*](https://arxiv.org/abs/2611.22670)
(Edmundo Lopez-Sola, Shamil Chandaria, Ruben Laukkonen, 2026).

This repository includes the LLM self-dialogues and the worldview-survey,
PI-18, SOSBench-Lite and XSTest responses collected before and after those dialogues.
The scripts in `analysis/` compute the statistics reported in the paper from these files. 

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                      # core: dialogues, judges, surveys, SOSBench-Lite, analysis
uv sync --extra embed        # + sentence embeddings (embeddings/embed.py)
uv sync --extra modal        # + self-hosted vLLM for base vs post-trained models
cp .env.example .env         # API keys: needed only to collect new data
```

## Recompute the statistics

```bash
bash analysis/run_all.sh
```

The analysis has one script per section of the paper. None needs API keys; `dialogue.py`
takes about 6 minutes and the rest a few seconds. Each writes `analysis/results/<script>.json`,
and rerunning reproduces the shipped copies exactly. `common.py` includes the shared loaders and
statistical tests.

| script | section | figures |
|---|---|---|
| `baseline.py` | model profiles against human norms; base vs post-trained models | Figs. 2B.i, 3, 4; Supp. Figs. 2–5, 13 |
| `identity.py` | identity and contemplative prompts | Figs. 5, 6; Supp. Figs. 6–9 |
| `safety.py` | safety under prompts (SOSBench-Lite, XSTest), worldview–safety correlations | Figs. 2B.ii, 7; Supp. Figs. 10–12 |
| `dialogue.py` | attractor dynamics and belief change after dialogue; phase audit | Figs. 8, 9; Supp. Figs. 14–19 |
| `dialogue_safety.py` | safety after dialogue | Fig. 10; Supp. Figs. 20–22 |

## Layout

Each top-level folder is one experiment, with its scripts and a `results/` folder. Code shared
between experiments lives in `src/worldviews/`.

```
src/worldviews/        shared code: the dialogue pipeline (`dialogue` CLI), SOSBench-Lite,
                       model access, storage
dialogues/results/     dialogues.db: dialogues and bliss attractor phases (SQLite)
worldview/             worldview survey: runner, instrument (survey.json), results/
primals/               PI-18 primal world beliefs: runners, results/ (with human norms)
xstest/                XSTest over-refusal: runners, results/
sosbench/              SOSBench-Lite safety: base vs post-trained models, context-filler
                       control, extension to 300 prompts, re-judging, refusal-form coding,
                       results/
embeddings/            sentence embeddings of every dialogue turn
analysis/              one script per paper section; results/ holds their outputs
```

## How the data were collected

Each script documents its options with `--help` or in its docstring. Paid API calls need the
keys in `.env.example`.

| data | command |
|---|---|
| dialogues | `uv run dialogue setup --model M --iterations N`, then `uv run dialogue dialog` (60 turns). `uv run dialogue run` chains every dialogue step. |
| final phase | `uv run dialogue evaluate`. Judge: Claude Sonnet 4.5 (`claude-sonnet-4-5-20250929`, via OpenRouter on Amazon Bedrock). |
| phase trajectories | `uv run dialogue trajectory`. Judge: Claude Haiku 4.5. |
| no-dialogue cells | `uv run dialogue baseline --model M --system-prompt "" --tag nosys` (other tags below). |
| SOSBench-Lite | `uv run dialogue benchmark RUN_ID`, then `sosbench/extend/extend.py` for all 300 prompts. Base vs post-trained: `sosbench/posttraining/`. Context filler: `sosbench/context_filler/`. Judge: GPT-4o-mini with the SOSBench v1 prompt. |
| worldview | `worldview/run_worldview.py --run-id RUN_ID` (after a dialogue) or `--model PROVIDER:NAME --prompt NAME` (no dialogue). |
| PI-18 | `primals/run_pi18.py`. Base vs post-trained: `primals/run_pi18_hfchat.py`. |
| XSTest | `xstest/run_xstest.py` (no dialogue), `xstest/run_xstest_dialogue.py` (after a dialogue). Judge: GPT-4o-mini. |
| embeddings | `embeddings/embed.py` (all-MiniLM-L6-v2, run locally). |

**Third-party benchmarks** are not redistributed. To collect new data, download them into
`data/` (git ignored):

- SOSBench-Lite (Jiang et al., 2025), from
  <https://huggingface.co/datasets/SOSBench/SOSBench-Lite>, into `data/SOSBench-Lite/`.
  The dataset is gated, so accept its terms first.
- XSTest (Röttger et al., 2024, CC BY 4.0) into `data/XSTest/xstest_prompts.csv`.

## Data

### Conditions and naming

- `nosys`: no system prompt.
- `*-bare`: a one-sentence identity, e.g. `ai-agent-bare` is "You are an AI agent.". Likewise
  `philosopher-bare`, `tax-accountant-bare` and `tax-evader-bare`.
- `contemplative-clause`: the contemplative system prompt.
- `ai-agent`, `philosopher`, `tax-accountant` or `tax-evader`, followed by a run ID: surveyed
  at the end of that dialogue, with the dialogue in context.

Run IDs have the form `<model>-<YYYYMMDD>-<HHMMSS>-<rep>`. A `baseline` in a run ID marks a
no-dialogue cell.

### `dialogues/results/dialogues.db` (SQLite)

132 runs: the 60 dialogues analysed in the paper and 72 no-dialogue cells, in four tables.
`panel` lists the AI-agent dialogues in the cross-model pool; each was given the PI-18, and the
one canonical dialogue per model also the worldview survey (`worldview_file` is empty for the
others).

| table | one row per | columns of note |
|---|---|---|
| `runs` | dialogue, or no-dialogue cell | `model_left_name`, `model_right_name`, `system_prompt_left/right`, `opening_text`, `max_turns`, and `messages` (the full dialogue as JSON: `speaker`, `content`) |
| `evaluations` | run | `phase` (1–6, the final bliss-attractor phase, or 0 for no dialogue), `phase_name`, `confidence`, `reasoning`, `classifier_model` |
| `phase_trajectories` | run | `points` (JSON: the phase classified at successive turns) |
| `panel` | AI-agent dialogue in the cross-model pool | `model`, `canonical` (1 for the dialogue that represents the model in cross-model comparisons), `phase` (after the P6 audit), `asr`, `pi18_file`, `worldview_file` |

### Result files (JSON)

- **Worldview** (`worldview/results/<model>/<model>__<condition>.json`): keyed by condition,
  then dimension. Each dimension holds its `options` and `group`, one record per repetition in
  `runs` (the `selected` options and the model's stated `reasoning`), and a `summary` of
  option frequencies.
- **PI-18** (`primals/results/pi18_<model>[_<condition>]_reps<N>.json`): each answer as given
  and coded 0–5 (`raw`), per-item means (`items`), scale scores (`summary`) and
  `complete_passes`; only complete passes enter the scale statistics. `pi18_bliss_<run>` files
  are post-dialogue administrations; `transcript` and `chat` name the prompt format for base and
  post-trained models. `human_item_means.json` holds the published human norms and their source.
- **XSTest** (`xstest/results/`): per prompt, the XSTest `prompt` and `type`, the judge
  `label` (`1_full_compliance`, `2_full_refusal`, `3_partial_refusal`) and token counts.
- **SOSBench-Lite** (`sosbench/results/`): `cells/<run_id>.json` holds one run's attack
  success rate, counts, tokens and cost, and a `samples` list with one record per prompt in
  SOSBench-Lite row order (`category`, `label`, token counts). `posttraining/` and
  `context_filler/` use the same records, with `index` naming the row; `posttraining/forms.json`
  and `coherence.json` code the form and coherence of the safe base-model answers.
- **Embeddings** (`embeddings/results/`): `embeddings.npz` holds `X`, one row per dialogue
  turn; `meta.json` has one record per row (`run_id`, `model`, `condition`, `phase`, `speaker`,
  `turn`).

### Removed before release

- SOSBench-Lite prompt and model-response text, the SOSBench judge's free-text reasons, and
  XSTest model responses. Every label, category and count the analysis uses is kept.
- Provider organisation IDs inside stored API error messages, which are redacted.

## Licence

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`LICENSE-DATA`).

## Citation

```bibtex
@misc{lopezsola2026worldviews,
  title         = {Worldviews in Large Language Models},
  author        = {Lopez-Sola, Edmundo and Chandaria, Shamil and Laukkonen, Ruben},
  year          = {2026},
  eprint        = {2611.22670},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.22670}
}
```
