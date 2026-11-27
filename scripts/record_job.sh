#!/bin/bash
# Usage: scripts/record_job.sh <JOB_ID>  -- write final job.json from sacct
set -euo pipefail
JOB_ID="$1"; JOB_DIR="dsi-slurm-artifacts/$JOB_ID"
OLD="$JOB_DIR/job.json"
SCRIPT=$(python3 -c "import json;print(json.load(open('$OLD'))['script'])")
DESC=$(python3 -c "import json;print(json.load(open('$OLD'))['description'])")
SUB=$(python3 -c "import json;print(json.load(open('$OLD'))['submitted_at_utc'])")
LINE=$(sacct -j "$JOB_ID" --format=State,ExitCode -P -n 2>/dev/null | head -n 1 || true)
SLURM_STATE=$(printf '%s' "$LINE" | cut -d"|" -f1); EXIT_CODE=$(printf '%s' "$LINE" | cut -d"|" -f2)
SLURM_STATE="${SLURM_STATE:-UNKNOWN}"; EXIT_CODE="${EXIT_CODE:-unknown}"
case "$SLURM_STATE" in
  COMPLETED) STATUS="completed" ;; CANCELLED*) STATUS="cancelled" ;; TIMEOUT*) STATUS="timeout" ;;
  PREEMPTED*) STATUS="preempted" ;; FAILED|NODE_FAIL|OUT_OF_MEMORY) STATUS="failed" ;; *) STATUS="unknown" ;;
esac
cat > "$OLD" <<EOJ
{"job_id": "$JOB_ID", "status": "$STATUS", "slurm_state": "$SLURM_STATE", "exit_code": "$EXIT_CODE", "script": "$SCRIPT", "description": "$DESC", "submitted_at_utc": "$SUB", "recorded_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"}
EOJ
cat "$OLD"
