#!/usr/bin/env bash
# Run the asset set's regression checks in their registered images, in a fresh workspace.
# Check names after the three paths run only those (run.sh <images> <core> <scratch> check_keywords check_yaml_columns):
# a change runs the checks of what it touched. The whole set is an integration test, run before a real evaluation run
# is launched and before a release. The checks run side by side (see CHECKS_JOBS below).
# Disable Numba compilation for the tiny checks. The Python kernels compute the same values.
set -euo pipefail
checks=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
assets=$(dirname "$checks")
images=${1:?${0} needs the directory with the registered SIF images}
core=${2:?${0} needs the hicagent repository root}
scratch=${3:?${0} needs a writable scratch parent}
shift 3
names=()
for name in "$@"; do
    name=$(basename "$name" .py)
    if [[ ! -f $checks/$name.py ]]; then
        printf '%s: no check %s in %s\n' "$0" "$name" "$checks" >&2
        exit 2
    fi
    names+=("$name")
done
wanted=" ${names[*]} "
run=$(mktemp -d "$scratch/checks.XXXXXX")
images=$(realpath "$images")
core=$(realpath "$core")
run=$(realpath "$run")
printf 'Checks workspace %s\n' "$run"

# Each check is its own container and its own process, so the checks run side by side: up to half the host's threads
# at once (CHECKS_JOBS sets the number). A check sees only its own folder, which is also its working directory,
# so none can read or write another's files. One container a check, because the image is mounted with squashfuse
# (single-threaded, one daemon a container): checks sharing one container queue on that one daemon (the set took twice
# as long on a 256-thread host). Results print in name order once all have finished.
width=${CHECKS_JOBS:-$(($(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) / 2))}
((width >= 1)) || width=1

run_one() {
    local image=$1 python=$2 check=$3 name folder start
    name=$(basename "$check" .py)
    folder="$run/$name"
    mkdir "$folder"
    start=$(date +%s.%N)
    if apptainer -q exec --containall --no-home --pwd "$folder" \
        -B "$assets:$assets:ro" -B "$core/src:$core/src:ro" -B "$folder:$folder" \
        --env "PYTHONPATH=$core/src,PYTHONDONTWRITEBYTECODE=1,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,MPLCONFIGDIR=$folder/mpl,NUMBA_DISABLE_JIT=1" \
        "$images/$image" "$python" "$check" "$folder" > "$folder/run.log" 2>&1; then
        awk -v name="$name" -v start="$start" -v end="$(date +%s.%N)" \
            'BEGIN {printf "PASS %s (%.2fs)\n", name, end-start}' > "$folder/status"
    else
        printf 'FAIL %s\n' "$name" > "$folder/status"
    fi
}

selected=()
for check in "$checks"/check_*.py; do
    name=$(basename "$check" .py)
    if ((${#names[@]})) && [[ $wanted != *" $name "* ]]; then
        continue
    fi
    selected+=("$check")
    if [[ $name == check_fractional_scc ]]; then
        run_one_args=(hicagent-assets.sif /opt/hicagent-assets/bin/python)
    elif [[ $name == check_track_peaks ]]; then
        run_one_args=(macs3-3.0.4.sif /usr/local/bin/python)
    else
        run_one_args=(custardpy.3.6.1.sif /opt/micromamba/bin/python)
    fi
    while (($(jobs -rp | wc -l) >= width)); do
        wait -n || true
    done
    run_one "${run_one_args[@]}" "$check" &
done
wait
failed=0
for check in "${selected[@]}"; do
    folder="$run/$(basename "$check" .py)"
    if [[ $(cat "$folder/status") != PASS* ]]; then
        cat "$folder/run.log"
        failed=1
    fi
    cat "$folder/status"
done
exit "$failed"
