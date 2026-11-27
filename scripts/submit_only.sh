#!/bin/bash
# Usage: scripts/submit_only.sh <sbatch script> "<description>" [extra sbatch args...]
# Submit held, create dsi-slurm-artifacts/<JOB_ID>/job.json, release. Prints the job id.
set -euo pipefail
SCRIPT="$1"; DESCRIPTION="$2"; shift 2
mkdir -p dsi-slurm-artifacts
JOB_ID=$(sbatch --parsable --hold --chdir="$PWD" "$@" "$SCRIPT" | tail -n 1); JOB_ID="${JOB_ID%%;*}"
SUB="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; mkdir -p "dsi-slurm-artifacts/$JOB_ID"
cat > "dsi-slurm-artifacts/$JOB_ID/job.json" <<EOJ
{"job_id": "$JOB_ID", "status": "unknown", "slurm_state": "SUBMITTED", "exit_code": "unknown", "script": "$SCRIPT", "description": "$DESCRIPTION", "submitted_at_utc": "$SUB", "recorded_at_utc": "$SUB"}
EOJ
scontrol release "$JOB_ID"; echo "$JOB_ID"
