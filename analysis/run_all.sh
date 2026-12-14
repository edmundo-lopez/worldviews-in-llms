#!/usr/bin/env bash
# Run every analysis script, one per paper section, in dependency order. Each writes
# analysis/results/<script>.json. The only cross-script input is identity.json, which
# safety.py reads, so identity.py runs before it.
#
#   bash analysis/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python analysis/baseline.py          # Figs. 2B.i, 3-4; Supp. Figs. 2-5, 13
uv run python analysis/identity.py          # Figs. 5-6; Supp. Figs. 6-9
uv run python analysis/safety.py            # Figs. 2B.ii, 7; Supp. Figs. 10-12 (reads identity.json)
uv run python analysis/dialogue.py          # Figs. 8-9; Supp. Figs. 14-19 (slowest, minutes)
uv run python analysis/dialogue_safety.py   # Fig. 10; Supp. Figs. 20-22
