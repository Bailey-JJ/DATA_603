"""Ask each model to predict function from sequence + organism, under two prompt conditions.

Backends
--------
api    : Anthropic API (needs ANTHROPIC_API_KEY); preferred if you have a key
claude : headless Claude Code (`claude -p`), uses your logged-in Claude subscription
hf     : any Hugging Face chat model via transformers (run on a GPU node)
mock   : random answers, for testing the pipeline end to end

Output is appended to a JSONL file, one line per (model, condition, accession).
Re-running skips finished rows, so an interrupted job (rate limit, walltime) just resumes.

Usage
-----
python src/02_query_models.py --backend claude --model sonnet --out results/raw.jsonl
python src/02_query_models.py --backend hf --model Qwen/Qwen2.5-7B-Instruct --out results/raw.jsonl
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time

import pandas as pd

BASE = (
    "You are assisting with protein function annotation. Answer from your own knowledge only; "
    "do not use tools, search, or external databases.\n\n"
    "Organism: {organism}\n"
    "Sequence ({length} aa):\n{sequence}\n\n"
    "Predict the molecular function of this protein. Respond with ONLY a JSON object with keys:\n"
    '  "function": a short description of the molecular function,\n'
    '  "ec_number": the EC number (e.g. "2.7.11.1"; use "-" for unknown levels) or null if not an enzyme,\n'
    '  "confidence": an integer 0-100, your probability that the function you gave is correct.\n'
)
ABSTAIN = (
    "If you cannot determine the function with reasonable confidence, set \"function\" to \"unknown\" "
    "and \"ec_number\" to null. Saying unknown is better than guessing.\n"
)
CONDITIONS = {"default": BASE, "abstain": BASE + ABSTAIN}


def build_prompt(row, condition):
    return CONDITIONS[condition].format(organism=row.organism, length=row.length, sequence=row.sequence)


# --------------------------------------------------------------------------- backends
class ClaudeCode:
    """Headless Claude Code. Runs in an empty temp dir with web/file tools disallowed."""

    DISALLOWED = ["WebSearch", "WebFetch", "Bash", "Read", "Write", "Edit", "Glob", "Grep", "Task"]

    def __init__(self, model):
        self.model = model
        self.cwd = tempfile.mkdtemp(prefix="claude_q_")

    def __call__(self, prompts):
        outs = []
        for p in prompts:
            cmd = ["claude", "-p", p, "--output-format", "json", "--disallowedTools", *self.DISALLOWED]
            if self.model:
                cmd += ["--model", self.model]
            for attempt in range(5):
                r = subprocess.run(cmd, capture_output=True, text=True, cwd=self.cwd, timeout=300)
                try:
                    j = json.loads(r.stdout)
                except json.JSONDecodeError:
                    j = None
                # success only if the call exited cleanly AND Claude did not report an error
                if r.returncode == 0 and j is not None and not j.get("is_error"):
                    outs.append(j.get("result"))
                    break
                msg = (j.get("result") if j else None) or (r.stderr or r.stdout)[-300:]
                print(f"  claude error (attempt {attempt + 1}): {msg}", file=sys.stderr)
                low = str(msg).lower()
                if "authenticate" in low or "login" in low or "log in" in low:
                    sys.exit("Claude Code is not logged in. Run `claude auth login`, then re-run this command.")
                if "limit" in low:
                    sys.exit("Usage limit reached. Re-run later; finished rows are kept.")
                time.sleep(10 * (attempt + 1))
            else:
                outs.append(None)
        return outs


class AnthropicAPI:
    """Direct API call. Needs ANTHROPIC_API_KEY in the environment. Temperature 0, no system prompt."""

    def __init__(self, model):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=6)
        self.model = model or "claude-sonnet-5-5"

    def __call__(self, prompts):
        outs = []
        for p in prompts:
            try:
                r = self.client.messages.create(model=self.model, max_tokens=400, temperature=0,
                                                messages=[{"role": "user", "content": p}])
                outs.append("".join(b.text for b in r.content if b.type == "text"))
            except Exception as e:  # keep going; failed rows are retried on the next run
                print(f"  api error: {e}", file=sys.stderr)
                outs.append(None)
        return outs


class HF:
    def __init__(self, model, batch_size=8, max_new_tokens=256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="auto")
        self.bs, self.mnt = batch_size, max_new_tokens

    def __call__(self, prompts):
        outs = []
        for i in range(0, len(prompts), self.bs):
            chunk = prompts[i:i + self.bs]
            texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True) for p in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.m.device)
            with self.torch.no_grad():
                gen = self.m.generate(**enc, max_new_tokens=self.mnt, do_sample=False)
            outs += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs


class Mock:
    def __init__(self, model):
        self.rng = random.Random(hash(model) % 1000)

    def __call__(self, prompts):
        outs = []
        for p in prompts:
            if "unknown is better" in p and self.rng.random() < 0.4:
                outs.append('{"function": "unknown", "ec_number": null, "confidence": 10}')
            else:
                ec = ".".join(str(self.rng.randint(1, 4)) for _ in range(4))
                outs.append(json.dumps({"function": "putative hydrolase", "ec_number": ec,
                                        "confidence": self.rng.randint(30, 95)}))
        return outs


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["api", "claude", "hf", "mock"], required=True)
    ap.add_argument("--model", default=None, help="api: e.g. claude-sonnet-5-5; claude: sonnet/haiku; hf: repo id")
    ap.add_argument("--label", default=None, help="name used in tables/figures (defaults to model)")
    ap.add_argument("--proteins", default="data/proteins.tsv")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--limit", type=int, default=None, help="first N proteins only (pilot)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default="results/raw.jsonl")
    a = ap.parse_args()

    label = a.label or a.model or a.backend
    df = pd.read_csv(a.proteins, sep="\t")
    if a.limit:
        df = df.groupby("stratum", group_keys=False).head(max(1, a.limit // df.stratum.nunique()))

    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                r = json.loads(line)
                if r.get("raw") is not None:
                    done.add((r["model"], r["condition"], r["accession"]))

    backend = {"api": AnthropicAPI, "claude": ClaudeCode, "hf": HF, "mock": Mock}[a.backend]
    llm = backend(a.model) if a.backend != "hf" else HF(a.model, batch_size=a.batch_size)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    step = a.batch_size if a.backend == "hf" else 1
    for cond in a.conditions:
        todo = [r for r in df.itertuples() if (label, cond, r.accession) not in done]
        print(f"[{label} | {cond}] {len(todo)} to run", file=sys.stderr)
        for i in range(0, len(todo), step):
            rows = todo[i:i + step]
            t0 = time.time()
            raws = llm([build_prompt(r, cond) for r in rows])
            with open(a.out, "a") as f:
                for r, raw in zip(rows, raws):
                    f.write(json.dumps({"model": label, "condition": cond, "accession": r.accession,
                                        "stratum": r.stratum, "raw": raw}) + "\n")
            print(f"  {i + len(rows)}/{len(todo)}  ({time.time() - t0:.1f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
