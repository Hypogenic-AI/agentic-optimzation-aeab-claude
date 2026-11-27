#!/bin/bash
# Usage: scripts/submit_wait.sh <sbatch script> "<description>"  -- submit held, create bundle, release, wait, record job.json
set -euo pipefail
SCRIPT="$1"; DESCRIPTION="$2"
mkdir -p dsi-slurm-artifacts results
JOB_ID=$(sbatch --parsable --hold --chdir="$PWD" "$SCRIPT" | tail -n 1); JOB_ID="${JOB_ID%%;*}"
SUBMITTED_AT_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
JOB_DIR="dsi-slurm-artifacts/$JOB_ID"; mkdir -p "$JOB_DIR"
echo "Submitted job $JOB_ID"; scontrol release "$JOB_ID"
cat > "$JOB_DIR/job.json" <<EOJ
{"job_id": "$JOB_ID", "status": "unknown", "slurm_state": "SUBMITTED", "exit_code": "unknown", "script": "$SCRIPT", "description": "$DESCRIPTION", "submitted_at_utc": "$SUBMITTED_AT_UTC", "recorded_at_utc": "$SUBMITTED_AT_UTC"}
EOJ
echo "$JOB_ID"
