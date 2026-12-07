"""Module 1 - features: 02_embed_genes.

Build X: one vector per knocked-down gene.

Tasks
1. Download UniProt proteins for each gene in the common knockdown list
2. cellshift.features.esm2_embed for the 8M model first; 35M/150M/650M only if time allows.
3. cellshift.features.random_features with the same width (control).
4. Writes X_esm2_{size}.npz and X_random.npz (keys = gene symbols).

"""
import argparse
import yaml
import numpy as np
import json

from pathlib import Path
from cellshift.features import fetch_sequences, esm2_embed, random_features


OUT = Path("data/processed")
SEQ_FILE = Path("data/raw/uniprot_seq.json")
GENS_FILE = Path("data/processed/common_knockdowns.npy")

def get_protein_sequences(genes):
    if SEQ_FILE.exists():
        return json.loads(SEQ_FILE.read_text())
    seqs = fetch_sequences(genes)
    SEQ_FILE.parent.mkdir(parents=True,exist_ok=True)
    SEQ_FILE.write_text(json.dumps(seqs))
    return seqs

def get_genes(path: Path):
    return list(np.load(path))

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    with open(ap.parse_args().config) as f:
        cfg = yaml.safe_load(f)


    genes = get_genes(GENS_FILE)
    seqs = get_protein_sequences(genes)
    missing = [gene for gene in genes if gene not in seqs]
    print(len(seqs), "found", len(missing), "missing:", missing[:20])


    long = sum(len(s) > 1022 for s in seqs.values())
    print(long, "proteins longer than 1022 (will be truncated)")

    emb = esm2_embed(seqs)                        # {gene: 320 numbers}, 8M model
    genes_ok = sorted(emb)                        # genes that got a vector
    rand = random_features(genes_ok, dim=320)     # same width, pure noise (control)

    np.savez(OUT / "X_esm2_8M.npz", **emb)
    np.savez(OUT / "X_random.npz", **rand)
    print(len(emb), "embedded,", len(rand), "random")

if __name__ == "__main__":
    main()
