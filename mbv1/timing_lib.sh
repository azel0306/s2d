#!/bin/bash
# Source this. Provides $timing_csv and the `timed` helper.

TIMING_ROOT="${TIMING_ROOT:-$(pwd)/timing}"
timing_csv=""   # set by caller before calling timed()

timed() {
    local label=$1
    shift
    [ "$1" = "--" ] && shift

    local start=$(date +%s)
    "$@"
    local rc=$?
    local end=$(date +%s)
    local dur=$((end - start))
    local ts=$(date +"%Y-%m-%dT%H:%M:%S")

    # Create header if this CSV is new/empty
    if [ ! -s "${timing_csv}" ]; then
        mkdir -p "$(dirname "${timing_csv}")"
        echo "timestamp,label,duration_sec,status" > "${timing_csv}"
    fi

    echo "${ts},${label},${dur},${rc}" >> "${timing_csv}"

    # Echo to stdout too, so you see progress
    printf "[%s] %-30s %6ss  rc=%d  -> %s\n" \
        "${ts}" "${label}" "${dur}" "${rc}" "${timing_csv}"

    return $rc
}