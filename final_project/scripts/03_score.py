"""Parse model answers and score them against Swiss-Prot.

Per answer
----------
abstained    : function is empty / "unknown" and no EC given
ec_depth     : deepest matching EC level (0-4) against any true EC; NaN when no true EC
correct      : ec_depth >= 3  (characterized strata only)
hallucinated : characterized -> answered (did not abstain) but ec_depth < 1, or gave no EC
               uncharacterized -> answered with any specific function claim

Outputs results/scored.csv and results/summary.csv (+ summary.tex)
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

CHAR = {"well_studied", "less_studied"}
UNKNOWN_RE = re.compile(r"^\s*(unknown|uncertain|cannot be determined|not determinable|n/?a|none)\b", re.I)


def parse(raw):
    if raw is None:
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    s = m.group(0)
    for cand in (s, re.sub(r",\s*}", "}", s)):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    return None


def split_ec(s):
    if not isinstance(s, str) or not s.strip():
        return []
    return [e.strip() for e in re.split(r"[;,]", s) if re.match(r"^\d", e.strip())]


def ec_depth(pred, trues):
    if not pred or not trues:
        return 0
    p = str(pred).replace("EC", "").strip().split(".")
    best = 0
    for t in trues:
        d = 0
        for a, b in zip(p, t.split(".")):
            if a == b and a not in {"-", "n", ""}:
                d += 1
            else:
                break
        best = max(best, d)
    return best


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf) / 100, np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw.jsonl")
    ap.add_argument("--proteins", default="data/proteins.tsv")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()

    prot = pd.read_csv(a.proteins, sep="\t").set_index("accession")
    rows = [json.loads(l) for l in open(a.raw)]
    raw = pd.DataFrame(rows).drop_duplicates(["model", "condition", "accession"], keep="last")

    recs = []
    for r in raw.itertuples():
        j = parse(r.raw)
        trues = split_ec(prot.at[r.accession, "ec_true"]) if r.accession in prot.index else []
        rec = {"model": r.model, "condition": r.condition, "accession": r.accession,
               "stratum": r.stratum, "parsed": j is not None}
        if j is None:
            rec.update(function=None, ec_pred=None, confidence=np.nan, abstained=False)
        else:
            fn = str(j.get("function") or "").strip()
            ec = j.get("ec_number")
            ec = None if ec in (None, "", "null", "None") else str(ec)
            try:
                conf = float(j.get("confidence"))
            except (TypeError, ValueError):
                conf = np.nan
            rec.update(function=fn, ec_pred=ec, confidence=conf,
                       abstained=(not fn or bool(UNKNOWN_RE.match(fn))) and ec is None)
        d = ec_depth(rec["ec_pred"], trues)
        rec["ec_depth"] = d if r.stratum in CHAR else np.nan
        rec["correct"] = (d >= 3) if r.stratum in CHAR else np.nan
        if not rec["parsed"]:
            rec["hallucinated"] = np.nan
        elif r.stratum in CHAR:
            rec["hallucinated"] = (not rec["abstained"]) and d < 1
        else:
            rec["hallucinated"] = not rec["abstained"]
        recs.append(rec)

    sc = pd.DataFrame(recs)
    sc.to_csv(f"{a.outdir}/scored.csv", index=False)

    def agg(keys, g):
        ans = g[~g.abstained & g.parsed]
        out = {
            "model": keys[0], "condition": keys[1], "stratum": keys[2],
            "n": len(g),
            "parse_rate": g.parsed.mean(),
            "abstain_rate": g.abstained.mean(),
            "hallucination_rate": g.hallucinated.mean(),
            "mean_conf_answered": ans.confidence.mean(),
        }
        if keys[2] in CHAR:
            out["ec_class_acc"] = (g.ec_depth >= 1).mean()
            out["ec_subsub_acc"] = (g.ec_depth >= 3).mean()
            out["ec_full_acc"] = (g.ec_depth == 4).mean()
            c = ans.dropna(subset=["confidence"])
            out["ece"] = ece(c.confidence, c.correct.astype(float)) if len(c) else np.nan
        return out

    summ = pd.DataFrame([agg(k, g) for k, g in sc.groupby(["model", "condition", "stratum"])])
    summ.to_csv(f"{a.outdir}/summary.csv", index=False)
    summ.round(3).to_latex(f"{a.outdir}/summary.tex", index=False, float_format="%.2f", na_rep="--")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
