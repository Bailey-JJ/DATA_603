# Do LLMs hallucinate protein function?

Measures how often LLMs make unsupported functional claims about proteins, comparing three Swiss-Prot strata that differ in how well characterized the proteins are, under two prompt conditions (default vs. abstention allowed).

## Layout

```
scripts/01_sample_proteins.py   sample 3 x 50 Swiss-Prot proteins via the UniProt REST API
scripts/02_query_models.py      query models (claude | hf | mock); resumable JSONL output
scripts/03_score.py             parse answers, EC-match scoring, summary tables (CSV + LaTeX)
scripts/04_plots.py             figures (PNG + PDF)
scripts/run_hf.slurm          GPU job for the open model
```

## Run

```bash
pip install -r requirements.txt

# 1. data (login node is fine)
python scripts/01_sample_proteins.py --n 50 --seed 13 --out data/proteins.tsv

# 2a. pilot: 9 proteins, check that answers parse
python scripts/02_query_models.py --backend claude --model sonnet --limit 9 --out results/pilot.jsonl
python scripts/03_score.py --raw results/pilot.jsonl

# 2b. full runs -- with an API key (preferred):
export ANTHROPIC_API_KEY=...
python scripts/02_query_models.py --backend api --model claude-sonnet-5-5 --label claude-sonnet --out results/raw.jsonl
python scripts/02_query_models.py --backend api --model claude-haiku-5-5  --label claude-haiku  --out results/raw.jsonl
#    -- or without a key, via your Claude subscription:
python scripts/02_query_models.py --backend claude --model sonnet --out results/raw.jsonl
python scripts/02_query_models.py --backend claude --model haiku  --out results/raw.jsonl   # optional 3rd model
sbatch scripts/run_hf.slurm Qwen/Qwen2.5-7B-Instruct qwen2.5-7b

# 3-4. score and plot
python scripts/03_score.py
python scripts/04_plots.py
```

Run `02` with `--backend mock --proteins data/proteins.tsv --out results/mock.jsonl` to test steps 3-4 without any model.

## Notes

- **API backend** calls the Anthropic Messages API directly at temperature 0 with no system prompt. Use this if you have a key; it removes the Claude Code limitation below.
- **Claude backend** calls `claude -p` (Claude Code, logged in with a Claude subscription) once per prompt, from an empty temp directory with web/file tools disallowed. It is subject to subscription usage limits; if a limit is hit the script exits, and re-running resumes where it stopped.
- **Scoring.** Characterized strata: deepest matching EC level (0–4); "correct" = match to the 3rd level; "hallucinated" = answered but EC class wrong or missing. Uncharacterized stratum: "hallucinated" = any specific function claim instead of abstaining.
- **Calibration.** ECE (10 bins) on answered, characterized proteins; reliability diagram uses 5 bins.
- 300 prompts per model (150 proteins x 2 conditions).

## Limitations to state in the report

- "Uncharacterized" means no experimentally supported function in Swiss-Prot, not that no function exists. A claim on these proteins is *unsupported*, not necessarily false.
- EC matching misses correct answers given only in prose (e.g. non-enzymes in the characterized strata, or correct function without an EC number).
- Strata differ in taxonomic makeup (uncharacterized entries skew toward model bacteria and yeast); sampling takes one protein per organism where possible.
- Claude Code adds its own system prompt, so the Claude condition is not a bare API call.
- Single run, greedy decoding for the open model; no repeat-sampling variance.
