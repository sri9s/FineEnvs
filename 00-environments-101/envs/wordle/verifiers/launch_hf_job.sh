#!/usr/bin/env bash
# Run train.py on HF Jobs. Copies only the files training needs into a temporary folder and mounts
# that into the job, so no git push is needed and no virtualenvs or logs are uploaded.
#
# Usage (from anywhere):
#   verifiers/launch_hf_job.sh --smoke            # 2 steps on one L4: checks the wiring
#   verifiers/launch_hf_job.sh --steps 100        # a real run
#   FLAVOR=a10g-small verifiers/launch_hf_job.sh --smoke    # another 24 GB GPU if l4x1 is busy
#   DRY_RUN=1 verifiers/launch_hf_job.sh --smoke  # print the job without submitting it
#   DETACH=1 verifiers/launch_hf_job.sh ...       # submit, print the job id and return
# Arguments after the script name go to train.py. Costs: l4x1 $0.80/h, a10g-small $1.00/h.
set -euo pipefail

WORDLE="$(cd "$(dirname "$0")/.." && pwd)"
FLAVOR="${FLAVOR:-l4x1}"
TIMEOUT="${TIMEOUT:-1h}"
HF="${HF:-uvx --from huggingface_hub hf}"

# The token in the repo-root .env, if it is not already set.
if [ -z "${HF_TOKEN:-}" ] && [ -f "$WORDLE/../../../.env" ]; then
  set -a; source "$WORDLE/../../../.env"; set +a
fi

STAGE="$(mktemp -d)/wordle"
mkdir -p "$STAGE/core" "$STAGE/verifiers/data"
cp "$WORDLE/core/__init__.py" "$WORDLE/core/game.py" "$STAGE/core/"
cp "$WORDLE/verifiers/env.py" "$WORDLE/verifiers/train.py" "$STAGE/verifiers/"
cp "$WORDLE/verifiers/data/"*.jsonl "$STAGE/verifiers/data/"
echo "staged $(find "$STAGE" -type f | wc -l | tr -d ' ') files ($(du -sh "$STAGE" | cut -f1)) from $WORDLE"

$HF jobs uv run ${DRY_RUN:+--dry-run} ${DETACH:+--detach} --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN \
  -v "$STAGE:/wordle" -e WORDLE_CODE_DIR=/wordle/verifiers \
  "$STAGE/verifiers/train.py" "$@"
