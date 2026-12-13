"""Sample Swiss-Prot proteins into three annotation-depth strata.

Strata
------
well_studied    : reviewed, EC assigned, protein-level evidence (existence:1), annotation score 5
less_studied    : reviewed, EC assigned, homology-inferred evidence (existence:3), annotation score <= 3
uncharacterized : reviewed, protein name contains "uncharacterized", no EC

All strata are length-filtered (default 100-600 aa) so sequence length is comparable.

Usage
-----
python src/01_sample_proteins.py --n 50 --seed 13 --out data/proteins.tsv
"""
import argparse
import io
import random
import sys
import time

import pandas as pd
import requests

UNIPROT = "https://rest.uniprot.org/uniprotkb/search"
FIELDS = "accession,protein_name,organism_name,length,ec,cc_function,protein_existence,annotation_score,sequence"


def strata_queries(lmin: int, lmax: int) -> dict:
    L = f"length:[{lmin} TO {lmax}]"
    return {
        "well_studied": f"reviewed:true AND ec:* AND existence:1 AND annotation_score:5 AND {L}",
        "less_studied": f"reviewed:true AND ec:* AND existence:3 AND (annotation_score:1 OR annotation_score:2 OR annotation_score:3) AND {L}",
        "uncharacterized": f'reviewed:true AND protein_name:uncharacterized AND NOT ec:* AND {L}',
    }


def fetch(query: str, pool: int) -> pd.DataFrame:
    params = {"query": query, "fields": FIELDS, "format": "tsv", "size": min(pool, 500)}
    frames, url, got = [], UNIPROT, 0
    while url and got < pool:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), sep="\t")
        frames.append(df)
        got += len(df)
        # UniProt paginates through the Link header
        url = r.links.get("next", {}).get("url")
        params = None
        time.sleep(0.3)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="proteins per stratum")
    ap.add_argument("--pool", type=int, default=1000, help="candidates fetched per stratum before sampling")
    ap.add_argument("--min-len", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="data/proteins.tsv")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    out = []
    for stratum, q in strata_queries(a.min_len, a.max_len).items():
        df = fetch(q, a.pool)
        print(f"{stratum:16s} candidates={len(df)}", file=sys.stderr)
        if len(df) < a.n:
            sys.exit(f"Only {len(df)} candidates for {stratum}; loosen the query.")
        # one protein per organism where possible, to limit E. coli / yeast dominance
        df = df.sample(frac=1, random_state=rng.randint(0, 10**6))
        dedup = df.drop_duplicates("Organism")
        pick = dedup if len(dedup) >= a.n else df
        pick = pick.head(a.n).copy()
        pick["stratum"] = stratum
        out.append(pick)

    res = pd.concat(out, ignore_index=True).rename(columns={
        "Entry": "accession", "Protein names": "protein_name", "Organism": "organism",
        "Length": "length", "EC number": "ec_true", "Function [CC]": "function_cc",
        "Protein existence": "existence", "Annotation": "annotation_score", "Sequence": "sequence",
    })
    need = {"accession", "organism", "length", "ec_true", "sequence"}
    if not need <= set(res.columns):
        sys.exit(f"Unexpected UniProt column names {list(res.columns)}; update the rename map.")
    res.to_csv(a.out, sep="\t", index=False)
    print(res.groupby("stratum").size().to_string(), file=sys.stderr)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
