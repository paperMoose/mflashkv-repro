#!/bin/bash
# Usage: ./run_model.sh <hf-model-id> <short-name>
set -e
M=$1; N=$2
uv run python lookahead.py --model $M --corpus code  --out runs/lookahead_${N}_code.json  > runs/lookahead_${N}_code.log 2>&1
uv run python lookahead.py --model $M --corpus prose --out runs/lookahead_${N}_prose.json > runs/lookahead_${N}_prose.log 2>&1
uv run python needle.py --model $M --out runs/needle_${N}.json > runs/needle_${N}.log 2>&1
