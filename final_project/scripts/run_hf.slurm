#!/bin/bash
#SBATCH --job-name=protein-llm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# Usage: sbatch slurm/run_hf.slurm Qwen/Qwen2.5-7B-Instruct qwen2.5-7b
MODEL=${1:-Qwen/Qwen2.5-7B-Instruct}
LABEL=${2:-qwen2.5-7b}

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results
# module load / conda activate as needed
# source activate protein-llm

export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
python scripts/02_query_models.py --backend hf --model "$MODEL" --label "$LABEL" \
    --batch-size 8 --out "results/raw_${LABEL}.jsonl"
