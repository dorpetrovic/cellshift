"""Module 1 - data: 01_build_pseudobulk.

Build y: one row per (cell line, knockdown), one column per measured gene.

Tasks
1. Load each screen (cellshift.data.load_replogle / load_nadig).
2. Normalize to counts per 10k, then pseudobulk_lfc() per line.
3. On-target QC: keep knockdowns whose own gene dropped (see week1_k562.on_target_ok).
4. Keep knockdowns and genes present in all four lines; harmonize gene symbols.
Writes data/processed/{line}_lfc.npy, {line}_knockdowns.npy, genes.npy, and a QC table
(cells per knockdown, knockdowns kept per line) to reports/qc_counts.csv.
NOTE: the 2000 "most variable" genes are picked later, on training rows only.
"""
import argparse
from pathlib import Path

import numpy as np
import scanpy as sc
import yaml

from cellshift.data import load_nadig, load_replogle, pseudobulk_lfc

LINES = ["K562", "RPE1", "HepG2", "Jurkat"] 
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

def load_and_normalize(line):
    """
    Load and normalize data.
    Args: 
        - line: "K562", "RPE1", "HepG2", "Jurkat"
    """
    if line in ("K562","RPE1"):
        data = load_replogle(line)   # downloads once, then cached
        sc.pp.normalize_total(data, target_sum=1e4) 
    elif line in ("Jurkat","HepG2"):
        data = load_nadig(line)
    else:
        raise ValueError(f"unknown line: {line}")

    pert = data.obs["perturbation"].values
    kds, lfc = pseudobulk_lfc(data.X,pert,pseudocount=1.0)
    _, lfc_qc = pseudobulk_lfc(data.X, pert, pseudocount=0.1)
    genes = np.array(data.var_names,dtype=object)

    np.save(OUT/f"{line}_knockdowns.npy",kds)
    np.save(OUT/f"{line}_lfc.npy", lfc)
    np.save(OUT/f"{line}_lfc_qc.npy", lfc_qc)
    np.save(OUT/f"{line}_genes.npy",genes)

    del data

def keep_knockdowns(output_folder: Path):
    kept = {}
    for line in LINES:
        lfc_qc = np.load(output_folder/f"{line}_lfc_qc.npy")
        knockdowns = np.load(output_folder/f"{line}_knockdowns.npy", allow_pickle=True)
        genes = np.load(output_folder/f"{line}_genes.npy",allow_pickle=True)

        idx = {gene:i for i,gene in enumerate(genes)}
        keep = []

        for i,k in enumerate(knockdowns):
            if k not in idx:
                continue
            if lfc_qc[i,idx[k]] <= - 0.5:
                keep.append(k)
        kept[line] = set(keep)

        print(line, "kept", len(keep), "of", len(knockdowns))

    return kept

def common_knockdowns(kept):
    return sorted(kept["K562"] & kept["RPE1"] & kept["HepG2"] & kept["Jurkat"])

def save_common(output_folder: Path, common_kd):
    
    genes = {line: np.load(output_folder / f"{line}_genes.npy", allow_pickle=True) for line in LINES}
    common_genes = sorted(set.intersection(*(set(g) for g in genes.values())))
    print("shared genes:", len(common_genes))

    for line in LINES:
        lfc = np.load(output_folder / f"{line}_lfc.npy")          # +1 table
        kds = np.load(output_folder / f"{line}_knockdowns.npy", allow_pickle=True)
        row = {k: i for i, k in enumerate(kds)}
        col = {g: i for i, g in enumerate(genes[line])}
        rows = [row[k] for k in common_kd]
        cols = [col[g] for g in common_genes]
        cut = lfc[np.ix_(rows, cols)]
        np.save(output_folder / f"{line}_lfc_common.npy", cut)
        print(line, cut.shape)

    np.save(output_folder / "common_knockdowns.npy", np.array(common_kd, dtype=str))
    np.save(output_folder / "common_genes.npy", np.array(common_genes, dtype=str))

        
def main() -> None:

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--no-data-load", 
                    help="Use this in case the data is already loaded", 
                    action="store_true")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if not args.no_data_load:
        for line in cfg["lines"]:
            load_and_normalize(line)

    kept = keep_knockdowns(OUT)
    common_kds = common_knockdowns(kept)
    print("Shared knockdowns among all cell-lines:", len(common_kds))
    save_common(OUT, common_kds)

if __name__ == "__main__":
    main()
