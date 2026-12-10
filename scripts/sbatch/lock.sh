#!/bin/bash
# take_lock DIR NAME: the same job may be queued on two partitions (H200: csd-h200-cml and cml-scavenger);
# the first copy to start takes the lock and runs, the other one finds it taken and returns 1. A requeued
# (preempted) job keeps its job id and re-enters its own lock. mkdir is atomic, also on NFS.
take_lock() {
    local dir="$1/locks/$2" me="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"
    mkdir -p "$1/locks"
    if mkdir "$dir" 2>/dev/null; then
        echo "$me" > "$dir/owner"
        return 0
    fi
    [ "$(cat "$dir/owner" 2>/dev/null)" = "$me" ]  # requeued: same job, keep going
}
