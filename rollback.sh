#!/usr/bin/env bash
# =============================================================================
#  LocaLM - roll back a bad update, even when localm will not start (Linux / macOS).
#
#  Run:  bash rollback.sh
#  Undoes an update that was interrupted, and puts back a backup that an older
#  version left. A finished update keeps no backup: `localm update --rollback` goes
#  back to the previous version, and when localm does not start, run setup again.
#
#  Optional args pass straight through:  --yes  (skip the confirmation prompt)
# =============================================================================
cd "$(dirname "$0")" || exit 1

# An update that is not finished is undone; an older backup is then left alone.
if [ -e .localm-update/job.json ]; then
  exec bash scripts/update_gate.sh
fi

# Prefer the clone's venv python; else any python3/python. The rollback script is
# stdlib-only and loads the restore helper by file path, so a venv that cannot
# import localm still rolls back fine.
RBPY=""
for c in ".venv/bin/python3" ".venv/bin/python"; do
  [ -x "$c" ] && { RBPY="$c"; break; }
done
if [ -z "$RBPY" ]; then
  for c in python3 python; do
    command -v "$c" >/dev/null 2>&1 && { RBPY="$c"; break; }
  done
fi

if [ -n "$RBPY" ]; then
  exec "$RBPY" scripts/rollback_update.py "$@"
fi

echo "No Python found to run the rollback. Restore the previous version by hand:" >&2
echo "copy the contents of home/updates/backup back into $(pwd)." >&2
exit 1
