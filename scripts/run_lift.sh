#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Standard LIFT on the QED+SA objective.
python train_lift.py \
  --config rl.json \
  --objective_name QED_SA \
  --partition_mode scalar_top_bottom \
  --diversity_mode none \
  --top_selection_score_mode score \
  --disable_component_floor

# For LIFT-Div, replace "--diversity_mode none" with
# "--diversity_mode scaffold".
