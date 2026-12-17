#!/bin/bash
# Historical GPU telemetry and idle timeout for the two reference sweeps.
set -eu
mode=$1
out=$2
shift 2
if [[ "$mode" == small ]]; then
    nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw \
      --format=csv,nounits -l 2 >"$out/gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    "$@"
    exit
fi

"$@" &
runner=$!
watch_gpu() {
    local idle=0 limit usage
    printf 'timestamp,utilization.gpu,memory.used,power.draw\n' >"$out/gpu.csv"
    while kill -0 "$runner" 2>/dev/null; do
        if usage=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits 2>/dev/null); then
            printf '%s,%s\n' "$(date -Iseconds)" "$usage" >>"$out/gpu.csv"
            if [[ "$usage" =~ ^0[,\ ] ]]; then
                idle=$((idle + 1))
            else
                idle=0
            fi
            limit=72
            [[ ! -e "$out/ready" ]] || limit=36
            if ((idle >= limit)); then
                printf '%s GPU idle for at least %s seconds; ending job.\n' "$(date -Iseconds)" "$((limit * 5))" | tee "$out/idle-stop.log"
                kill -TERM "$runner" 2>/dev/null || true
                return
            fi
        fi
        sleep 5
    done
}
watch_gpu &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || true' EXIT
if wait "$runner"; then
    exit 0
else
    rc=$?
    test -s "$out/idle-stop.log" && exit 0
    exit "$rc"
fi
