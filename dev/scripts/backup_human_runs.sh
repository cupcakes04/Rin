#!/usr/bin/env bash
# Copy every piece of a person's work out of workspace/ into one dated archive. The rest of the
# store can be rebuilt from the media and the code; these cannot:
#   store/runs/*-human.*                  filed checks (human.annotate and the like)
#   store/checks/*/answers.json, task.json  a check's answers before (and after) it is filed
#   research/**/*answers*.json            a research page's answers (idle boxes, stills, disputes)
# Paths in the archive are relative to workspace/ (e.g. store/runs/...).
#
#   bash dev/scripts/backup_human_runs.sh            # into workspace/backups/
#   bash dev/scripts/backup_human_runs.sh <folder>   # anywhere else
#
# workspace/backups/ is on the same WSL disk as the store: it survives a deleted or broken
# store, not a broken disk.
set -euo pipefail

if [ $# -gt 1 ]; then
    echo "usage: $0 [backup folder]" >&2
    exit 1
fi
root="$(cd "$(dirname "$0")/../.." && pwd)"
folder="${1:-$root/workspace/backups}"
mkdir -p "$folder"
dest="$(cd "$folder" && pwd)"  # absolute, so a relative folder still works after the cd below
cd "$root/workspace"
shopt -s nullglob globstar
runs=(store/runs/*-human.*)
checks=(store/checks/*/answers.json store/checks/*/task.json)
pages=(research/**/*answers*.json)
if [ $(( ${#runs[@]} + ${#checks[@]} + ${#pages[@]} )) -eq 0 ]; then
    echo "No person's work found under $root/workspace" >&2
    exit 1
fi
archive="$dest/rin_human_runs_$(date +%Y%m%d-%H%M%S).tar.gz"
tar czf "$archive" "${runs[@]}" "${checks[@]}" "${pages[@]}"
tar tzf "$archive" > /dev/null  # fail now if the archive can't be read back
echo "${#runs[@]} human runs, ${#checks[@]} check files, ${#pages[@]} research answer files -> $archive"
