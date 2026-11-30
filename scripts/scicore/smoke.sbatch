#!/bin/bash
# Smoke tests of the lab's models on one A100 of sciCORE (AGENT_DOCUMENTATION.md §10): does the
# setup work there, are the recordings faithful, how fast is each task, and how busy is the GPU.
# Two parts, each its own job (submit from the repo root, only with Pablo's confirmation):
#
#   mkdir -p .cache/slurm
#   sbatch scripts/scicore/smoke.sbatch gsm8k            # needs no generated data
#   sbatch scripts/scicore/smoke.sbatch grids            # Sudoku and Maze: their datasets first
#                                                        # (scripts/scicore/make_dataset.sbatch)
#   GSM8K_BS=32 sbatch scripts/scicore/smoke.sbatch grids   # if batch 64 did not fit (part gsm8k)
#   sbatch --gres=gpu:2 --cpus-per-task=64 --mem=192G --qos=a100-30min --time=00:30:00 \
#     scripts/scicore/smoke.sbatch queue                 # sharing a GPU, and the study's queue (pilot)
#
# Everything goes to .cache/smoke/<job id>-<part>/ (git-ignored): the lab's evaluations (lab_*),
# the recordings (rec_*), timeline.tsv (each test's start, end, exit status), gpu.csv
# (nvidia-smi every 0.5 s), and at the end the summary of scripts/scicore/smoke_report.py.
#SBATCH --job-name=law-smoke
#SBATCH --partition=a100-fast
#SBATCH --qos=a100-6hours
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=.cache/slurm/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/scicore/env.sh
PART="${1:?part: gsm8k or grids}"
OUT="$PWD/.cache/smoke/${SLURM_JOB_ID:-local}-$PART"
mkdir -p "$OUT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4      # CPU threads per process (several run at once)
PY=.venv/bin/python
REC="$PY scripts/record_trajectories.py"
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} - 2 ))  # GSM8K sandbox processes
GSM8K_BS="${GSM8K_BS:-64}"
FAIL=0

{
  echo "job ${SLURM_JOB_ID:-none} part $PART on $(hostname), $(date '+%F %T %Z')"
  echo "CPUs: ${SLURM_CPUS_PER_TASK:-?} of $(nproc --all) ($(lscpu | sed -n 's/^Model name: *//p')); memory $(free -g | awk '/Mem:/{print $2}') GiB"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm,pci.bus_id --format=csv
  nvidia-smi
} > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"

nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw \
  --format=csv,noheader,nounits -lms 500 > "$OUT/gpu.csv" 2>/dev/null &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

run() {  # run NAME CMD...: time a test into timeline.tsv; its output goes to NAME.log
  local name="$1"; shift
  local t0 status
  t0=$(date +%s.%N)
  echo "[smoke] $(date '+%T') start $name: $*"
  "$@" > "$OUT/$name.log" 2>&1
  status=$?
  printf '%s\t%s\t%s\t%s\n' "$name" "$t0" "$(date +%s.%N)" "$status" >> "$OUT/timeline.tsv"
  echo "[smoke] $(date '+%T') end   $name: exit $status"
  [ "$status" = 0 ] || { FAIL=1; tail -n 5 "$OUT/$name.log"; }
  return "$status"
}
check() { $PY scripts/scicore/smoke_report.py "$@" | tee -a "$OUT/checks.txt" || FAIL=1; }
lab() {  # lab NAME MODEL N STEPS T BS: the lab's own evaluation, into OUT/NAME
  local name="$1" model="$2"
  run "$name" env NUM_EXAMPLES="$3" STEPS="$4" TEMPERATURE="$5" BATCH_SIZE="$6" OUTPUT_DIR="$OUT/$name" \
    scripts/run_lab_sample.sh "$model"
}
rec() {  # rec NAME MODEL N STEPS T BS [recorder options]: a recording into OUT/NAME
  local name="$1" model="$2" n="$3" steps="$4" temp="$5" bs="$6"; shift 6
  run "$name" $REC "$model" --num-examples "$n" --steps "$steps" --temperature "$temp" \
    --batch-size "$bs" --workers "$WORKERS" --out-dir "$OUT/$name" "$@"
}

case "$PART" in
  gsm8k)
    run gpu_check $PY scripts/scicore/gpu_check.py; cat "$OUT/gpu_check.log"
    run check_shim $PY scripts/check_shim.py
    # 1. The RTX 2060's faithfulness settings (runs/gsm8k-ft50k/steps32_T0.1_n16_bs4_check-recorder):
    #    recorder against the lab on the A100, and the A100's lab run against the 2060's.
    lab lab_gsm8k_n16_s32_bs4 gsm8k-ft50k 16 32 0.1 4
    rec rec_gsm8k_n16_s32_bs4 gsm8k-ft50k 16 32 0.1 4
    check faithful "$OUT/lab_gsm8k_n16_s32_bs4" "$OUT/rec_gsm8k_n16_s32_bs4"
    check cross "$OUT/lab_gsm8k_n16_s32_bs4" runs/gsm8k-ft50k/steps32_T0.1_n16_bs4_check-recorder
    # 2. The production batch (one chunk of 64 per batch), or 32 if 64 does not fit.
    if ! rec rec_gsm8k_n64_s32_bs64 gsm8k-ft50k 64 32 0.1 64; then
      GSM8K_BS=32
      rec rec_gsm8k_n64_s32_bs32 gsm8k-ft50k 64 32 0.1 32
    fi
    lab "lab_gsm8k_n64_s32_bs$GSM8K_BS" gsm8k-ft50k 64 32 0.1 "$GSM8K_BS"
    check faithful "$OUT/lab_gsm8k_n64_s32_bs$GSM8K_BS" "$OUT/rec_gsm8k_n64_s32_bs$GSM8K_BS"
    # 3. Calibration: a chunk at the base setting (N = 256, T = 0.1), and the dearest Phase-2 one (T = 1).
    rec "rec_gsm8k_n64_s256_T0.1_bs$GSM8K_BS" gsm8k-ft50k 64 256 0.1 "$GSM8K_BS"
    rec "rec_gsm8k_n64_s64_T1_bs$GSM8K_BS" gsm8k-ft50k 64 64 1 "$GSM8K_BS"
    echo "GSM8K batch size used: $GSM8K_BS" | tee -a "$OUT/checks.txt"
    ;;
  grids)
    for d in data_cache/sudoku_hard_train48000_valid2000_seed42 \
             data_cache/maze_hrmhard_twocopy_grid20_rating71_train1000_valid1000_seed42; do
      [ -d "$d/validation" ] || { echo "missing dataset $d: run scripts/scicore/make_dataset.sbatch first" >&2; exit 1; }
    done
    run gpu_check $PY scripts/scicore/gpu_check.py
    # Sudoku. The RTX 2060's settings (runs/sudoku-hard/steps256_T1_n128_bs64_check-recorder), then
    # the production batch (one chunk of 250): lab, recorder with both metrics modes, calibration.
    lab lab_sudoku_n128_s256_bs64 sudoku-hard 128 256 1 64
    check cross "$OUT/lab_sudoku_n128_s256_bs64" runs/sudoku-hard/steps256_T1_n128_bs64_check-recorder
    lab lab_sudoku_n250_s32_bs250 sudoku-hard 250 32 1 250
    rec rec_sudoku_n250_s32_bs250_loop sudoku-hard 250 32 1 250 --metrics loop
    rec rec_sudoku_n250_s32_bs250_batched sudoku-hard 250 32 1 250 --metrics batched
    check faithful "$OUT/lab_sudoku_n250_s32_bs250" "$OUT/rec_sudoku_n250_s32_bs250_loop"
    check faithful "$OUT/lab_sudoku_n250_s32_bs250" "$OUT/rec_sudoku_n250_s32_bs250_batched"
    check same "$OUT/rec_sudoku_n250_s32_bs250_loop" "$OUT/rec_sudoku_n250_s32_bs250_batched"
    rec rec_sudoku_n250_s512_bs250_batched sudoku-hard 250 512 1 250 --metrics batched
    # Maze, the same way (runs/maze-hard/steps256_T1_n16_bs16_check-recorder; one chunk of 125).
    lab lab_maze_n16_s256_bs16 maze-hard 16 256 1 16
    check cross "$OUT/lab_maze_n16_s256_bs16" runs/maze-hard/steps256_T1_n16_bs16_check-recorder
    lab lab_maze_n125_s32_bs125 maze-hard 125 32 1 125
    rec rec_maze_n125_s32_bs125_loop maze-hard 125 32 1 125 --metrics loop
    rec rec_maze_n125_s32_bs125_batched maze-hard 125 32 1 125 --metrics batched
    check faithful "$OUT/lab_maze_n125_s32_bs125" "$OUT/rec_maze_n125_s32_bs125_loop"
    check faithful "$OUT/lab_maze_n125_s32_bs125" "$OUT/rec_maze_n125_s32_bs125_batched"
    check same "$OUT/rec_maze_n125_s32_bs125_loop" "$OUT/rec_maze_n125_s32_bs125_batched"
    rec rec_maze_n125_s512_bs125_batched maze-hard 125 512 1 125 --metrics batched
    # GSM8K at batch 32, so that two recordings fit on one A100 40 GB: faithfulness, then two at once.
    lab lab_gsm8k_n64_s32_bs32 gsm8k-ft50k 64 32 0.1 32
    rec rec_gsm8k_n64_s32_bs32 gsm8k-ft50k 64 32 0.1 32
    check faithful "$OUT/lab_gsm8k_n64_s32_bs32" "$OUT/rec_gsm8k_n64_s32_bs32"
    rec pair_gsm8k_a_n64_s64 gsm8k-ft50k 64 64 0.1 32 & P1=$!
    sleep 60   # staggered, as the queue starts them: one samples while the other scores
    rec pair_gsm8k_b_n64_s64 gsm8k-ft50k 64 64 0.1 32 --seed 2 & P2=$!
    wait "$P1" "$P2"   # never a bare `wait`: it would also wait for the nvidia-smi monitor
    ;;
  queue)
    # Three recordings at once on one GPU, one per task: does sharing keep it busier?
    for d in data_cache/sudoku_hard_train48000_valid2000_seed42 \
             data_cache/maze_hrmhard_twocopy_grid20_rating71_train1000_valid1000_seed42; do
      [ -d "$d/validation" ] || { echo "missing dataset $d" >&2; exit 1; }
    done
    GPU0="${CUDA_VISIBLE_DEVICES%%,*}"
    CUDA_VISIBLE_DEVICES="$GPU0" rec conc_sudoku_n250_s256 sudoku-hard 250 256 1 250 --metrics batched & P1=$!
    CUDA_VISIBLE_DEVICES="$GPU0" rec conc_maze_n125_s256 maze-hard 125 256 1 125 --metrics batched & P2=$!
    CUDA_VISIBLE_DEVICES="$GPU0" rec conc_gsm8k_n64_s64 gsm8k-ft50k 64 64 0.1 32 & P3=$!
    wait "$P1" "$P2" "$P3"
    # The study's queue itself, on every GPU of the job: each run cut to 8 problems x 8 passes, into
    # its data/pilot/, 3 at once per GPU.
    run queue_pilot $PY experiments_pablo/learned_detection/run_recordings.py --run --pilot \
      --phase all --per-gpu 3
    tail -n 6 experiments_pablo/learned_detection/data/queue.log
    ;;
  *) echo "unknown part $PART" >&2; exit 2 ;;
esac

$PY scripts/scicore/smoke_report.py summary "$OUT" | tee "$OUT/summary.txt"
git -C github/law status --short | head
echo "[smoke] $(date '+%F %T') finished part $PART, failures: $FAIL"
exit "$FAIL"
