#!/bin/bash
# Run infer.py on one GPU with SLURM.
# Fill in the lines marked FILL for your cluster, and keep your filled-in copy outside the repo,
# so account names and node names never get uploaded.
#
# Usage, from the repo's top folder:
#   EVAL_VENV=/path/to/venv sbatch tools/eval/slurm/infer.sbatch <model> <run folder> [more infer.py arguments]
# EVAL_VENV is an environment made from tools/eval/requirements-vllm.txt. HF_HOME, HF_TOKEN and
# JUDGE_API_KEY, if you need them, are passed on from the shell that submits the job.
#
#SBATCH --job-name=judge-infer
#SBATCH --partition=FILL
#SBATCH --account=FILL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
##SBATCH --exclude=FILL          # nodes known to be slow or broken on your cluster
set -euo pipefail
: "${EVAL_VENV:?set EVAL_VENV to the environment made from tools/eval/requirements-vllm.txt}"
source "$EVAL_VENV/bin/activate"
echo "node $(hostname), GPU $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
python tools/eval/infer.py --model "$1" --run "$2" "${@:3}"
