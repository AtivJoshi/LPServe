#!/bin/bash
set -euo pipefail

scripts=$(cd "$(dirname "$0")" && pwd)
output_dir="$(dirname "$scripts")/benchmark_output/unity-jobs"
ssh_options=(-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o ClearAllForwardings=yes -o ForwardAgent=no)

on_unity() {
    local command
    printf -v command '%q ' bash -c "$@"
    ssh "${ssh_options[@]}" unity "$command"
}

case "${1:-}" in
submit)
    revision=${2:?Supply the full Git commit checked out on Unity}
    batch=${3:-"$scripts/smoke.sbatch"}
    if [[ ! "$revision" =~ ^[0-9a-f]{40}$ || ! -f "$batch" || ! -r "$batch" ]]; then
        echo "Supply a full Git commit hash and a readable batch file." >&2
        exit 2
    fi
    run=$(date -u +%Y%m%dT%H%M%SZ)
    local_run="$output_dir/$run"
    mkdir -p "$output_dir"
    mkdir "$local_run"
    {
        printf 'run=%s\nrevision=%s\n' "$run" "$revision"
        on_unity '
            set -euo pipefail
            cd "$HOME/LPServe"
            run_dir="$PWD/benchmark_output/unity-jobs/$1"
            revision=$2
            commit=$(git rev-parse HEAD)
            status=$(git status --porcelain)
            if [[ "$commit" != "$revision" || -n "$status" ]]; then
                printf "Unity checkout must be clean and at %s. Found %s.\n" "$revision" "$commit" >&2
                exit 1
            fi
            umask 077
            mkdir -p "$(dirname "$run_dir")"
            mkdir "$run_dir"
            mkdir "$run_dir/summary"
            printf "unity_run_dir=%s\n" "$run_dir"
            cat > "$run_dir/summary/job.sbatch"
            job=$(sbatch --parsable --mail-type=END,FAIL --output="$run_dir/slurm-%j.log" \
                "$run_dir/summary/job.sbatch" "$run_dir" "$revision")
            job=${job%%;*}
            printf "%s\n" "$job" > "$run_dir/summary/job-id.txt"
            printf "revision=%s\n" "$revision" > "$run_dir/summary/revision.txt"
            printf "job=%s\n" "$job"
            if ! scontrol -o show job "$job" | tr " " "\n" \
                | grep -E "^Mail(User|Type)=" > "$run_dir/summary/slurm-mail.txt"; then
                echo "Slurm accepted the job, but its mail details were unavailable." >&2
            fi
        ' bash "$run" "$revision" < "$batch" | awk '/^(job|unity_run_dir)=/'
    } | tee "$local_run/submission.txt"
    ;;
collect)
    run=${2:?Supply the run timestamp printed by submit}
    job=${3:?Supply the job ID printed by submit}
    if [[ ! "$run" =~ ^[0-9]{8}T[0-9]{6}Z$ || ! "$job" =~ ^[0-9]+$ ]]; then
        echo "Supply a run timestamp and a numeric job ID." >&2
        exit 2
    fi
    local_run="$output_dir/$run"
    mkdir -p "$local_run"
    staging="$local_run/.collect"
    mkdir "$staging"
    trap 'rm -rf -- "$staging"' EXIT
    if [[ -e "$local_run/summary" ]]; then
        printf 'Bundle already collected at %s\n' "$local_run/summary" >&2
        exit 1
    fi
    mkdir "$staging/summary"
    on_unity '
        set -euo pipefail
        run_dir="$HOME/LPServe/benchmark_output/unity-jobs/$1"
        job=$2
        cd "$run_dir/summary"
        [[ $(cat job-id.txt) == "$job" ]]
        TZ=UTC sacct -X -P -j "$job" \
            -o JobIDRaw,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocTRES > slurm-accounting.psv
        awk -F "|" -v job="$job" '"'"'
            $1 == job && $2 ~ /^(COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE|REVOKED)/ { done = 1 }
            END { exit !done }
        '"'"' slurm-accounting.psv || {
            echo "Slurm has not recorded a terminal state yet." >&2
            exit 1
        }
        if [[ ! -s benchmark-evidence.txt && -f "$run_dir/slurm-$job.log" ]]; then
            tail -n 50 "$run_dir/slurm-$job.log" > slurm-log-tail.txt
        fi
        find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
            | sort -z | xargs -0 sha256sum > SHA256SUMS
        printf "\nLPServe summary archive\n"
        find . -maxdepth 1 -type f -print0 | tar -czf - --null -T - | base64 -w 0
        printf "\n"
    ' bash "$run" "$job" \
        | awk '/^LPServe summary archive$/ { getline; print }' \
        | base64 -D \
        | tar -xzf - -C "$staging/summary"
    (cd "$staging/summary" && shasum -a 256 -c SHA256SUMS)
    mv "$staging/summary" "$local_run/summary"
    printf 'Collected %s\n' "$local_run/summary"
    ;;
*)
    echo "Usage: bash scripts/unity-smoke.sh submit COMMIT [BATCH_FILE] | collect RUN JOB_ID" >&2
    exit 2
    ;;
esac
