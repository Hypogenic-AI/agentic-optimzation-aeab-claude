#!/bin/bash
# Usage: scripts/record_final.sh <JOB_ID>  -- rewrite dsi-slurm-artifacts/<JOB_ID>/job.json with the final Slurm state
J="$1"; F="dsi-slurm-artifacts/$J/job.json"
python3 - "$J" "$F" <<'PY'
import json, subprocess, sys, datetime
j, f = sys.argv[1], sys.argv[2]
d = json.load(open(f))
line = subprocess.run(["sacct", "-j", j, "--format=State,ExitCode", "-P", "-n", "-X"], capture_output=True, text=True).stdout.strip().splitlines()
st, ec = (line[0].split("|") + ["unknown"])[:2] if line else ("UNKNOWN", "unknown")
m = {"COMPLETED": "completed", "TIMEOUT": "timeout", "PREEMPTED": "preempted", "FAILED": "failed", "NODE_FAIL": "failed", "OUT_OF_MEMORY": "failed"}
d.update(status=("cancelled" if st.startswith("CANCELLED") else m.get(st, "unknown")), slurm_state=st, exit_code=ec,
         recorded_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
json.dump(d, open(f, "w"), indent=1); print(d)
PY
