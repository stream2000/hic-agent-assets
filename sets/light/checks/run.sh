#!/usr/bin/env bash
# Run the light regression checks in their registered images, in a fresh workspace.
# Disable Numba compilation for the tiny checks. The Python kernels compute the same values.
set -euo pipefail
checks=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
assets=$(dirname "$checks")
images=${1:?${0} needs the directory with the registered SIF images}
core=${2:?${0} needs the hicagent repository root}
scratch=${3:?${0} needs a writable scratch parent}
run=$(mktemp -d "$scratch/checks.XXXXXX")
images=$(realpath "$images")
core=$(realpath "$core")
run=$(realpath "$run")
printf 'Checks workspace %s\n' "$run"

run_in_image() {
    local image=$1 python=$2
    shift 2
    apptainer exec --containall --no-home --pwd "$run" \
        -B "$assets:$assets:ro" -B "$core/src:$core/src:ro" -B "$run:$run" \
        --env "PYTHONPATH=$core/src,PYTHONDONTWRITEBYTECODE=1,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,MPLCONFIGDIR=$run/mpl,NUMBA_DISABLE_JIT=1" \
        "$images/$image" /bin/bash -eu -c '
            python=$1
            run=$2
            shift 2
            failed=0
            for check in "$@"; do
                name=$(basename "$check" .py)
                folder="$run/$name"
                mkdir "$folder"
                start=$(date +%s.%N)
                if "$python" "$check" "$folder" > "$folder/run.log" 2>&1; then
                    awk -v name="$name" -v start="$start" -v end="$(date +%s.%N)" \
                        "BEGIN {printf \"PASS %s (%.2fs)\\n\", name, end-start}"
                else
                    cat "$folder/run.log"
                    failed=1
                fi
            done
            exit "$failed"
        ' light-checks "$python" "$run" "$@"
}

standard=()
for check in "$checks"/check_*.py; do
    if [[ $check != */check_fractional_scc.py ]]; then
        standard+=("$check")
    fi
done
failed=0
run_in_image custardpy.3.6.1.sif /opt/micromamba/bin/python "${standard[@]}" || failed=1
run_in_image hicagent-assets.sif /opt/hicagent-assets/bin/python "$checks/check_fractional_scc.py" || failed=1
exit "$failed"
