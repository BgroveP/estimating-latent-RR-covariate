#!/usr/bin/env bash
# Run the pipeline on GenomeDK with Snakemake, in the background.
#
#   ./run.sh                 run the full study (config/config.yaml)
#   ./run.sh -n              dry run: show what would run, in the foreground
#   ./run.sh --test          run the small test (config/test.yaml)
#   ./run.sh status          table of unfinished fits (can run while the pipeline runs)
#   ./run.sh -- ARGS...      pass further arguments to snakemake, e.g.
#                            ./run.sh -- --forcerun $(cat results/status/rerun.txt) --rerun-triggers mtime
#
# Background runs write to logs/snakemake/<date_time>.txt; follow with
#   tail -f logs/snakemake/<date_time>.txt
# and stop with `kill <pid>` (Snakemake cancels its Slurm jobs).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

CONDA_ENV=gembench-snakemake
configfile=config/config.yaml
dry=false
status=false
extra=()

while [ $# -gt 0 ]; do
    case "$1" in
        -n|--dry-run) dry=true ;;
        --test) configfile=config/test.yaml ;;
        status) status=true ;;
        --) shift; extra=("$@"); break ;;
        -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1 (see ./run.sh --help)" >&2; exit 1 ;;
    esac
    shift
done

# Snakemake from the conda environment (workflow/envs/snakemake.yaml)
if ! command -v snakemake > /dev/null || [ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]; then
    # miniforge's conda (the `conda` first on PATH may be another one, e.g. pixi's)
    source "${CONDA_BASE:-$HOME/miniforge3}/etc/profile.d/conda.sh"
    set +u; conda activate "$CONDA_ENV"; set -u
fi

if $status; then
    exec snakemake status --cores 1 --nolock --configfile "$configfile" "${extra[@]}"
fi

cmd=(snakemake --profile profiles/genomedk --configfile "$configfile" "${extra[@]}")

if $dry; then
    exec "${cmd[@]}" -n
fi

mkdir -p logs/snakemake
log=logs/snakemake/$(date +%Y%m%d_%H%M%S).txt
nohup "${cmd[@]}" > "$log" 2>&1 &
echo "Snakemake started (pid $!), log: $log"
echo "  follow: tail -f $log"
echo "  stop:   kill $!"
