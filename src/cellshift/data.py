"""Loading the four CRISPRi screens and turning cells into pseudobulk changes.

Heavy dependencies (anndata, scanpy, pertpy) are imported inside functions so the
core library and its tests stay light.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CONTROL_LABELS = ("non-targeting", "control", "non_targeting", "NT")


def pseudobulk_lfc(X, perturbation, control_labels=CONTROL_LABELS, pseudocount = 1.0, min_cells = 20):
    """Per-knockdown log-fold-change of mean normalized expression versus controls.

    X: (n_cells, n_genes) normalized counts of each gene per cell.
    perturbation: per-cell knockdown label.
    Returns (knockdowns, lfc) where lfc is (n_knockdowns, n_genes).
    """
    perturbation = np.asarray(perturbation, dtype=object)
    is_ctrl = np.isin(perturbation, control_labels)
    if not is_ctrl.any():
        raise ValueError("no control cells found; check control_labels")
    ctrl_mean = np.asarray(X[is_ctrl].mean(axis=0)).ravel()
    kds, rows = [], []
    for k in sorted(set(perturbation[~is_ctrl])):
        m = perturbation == k
        if m.sum() < min_cells:
            continue
        mean_k = np.asarray(X[m].mean(axis=0)).ravel()
        kds.append(k)
        rows.append(np.log2(mean_k + pseudocount) - np.log2(ctrl_mean + pseudocount))
    return np.array(kds, dtype=object), np.vstack(rows)


def load_replogle(line):
    """
    K562 essential or RPE1 screen via pertpy. Returns an AnnData.
    Choose either K562 cell line or RPE1"""
    import pertpy as pt  

    loaders = {"K562": pt.data.replogle_2022_k562_essential, "RPE1": pt.data.replogle_2022_rpe1}
    return loaders[line]()


def load_nadig(line: str, cache_dir: str | Path = "data/raw"):
    """HepG2 or Jurkat screen from GEO GSE264667.
    line can be hepg2 or jurkat"""

    import anndata as ad
    import scanpy as sc

    lines = ["hepg2","jurkat"]
    line = line.lower()

    if line not in lines:
        raise ValueError("The given line is wrong! It can either be hepg2 for HepG2 or jurkat for Jurkat!")

    path = Path(cache_dir) / f"GSE264667_{line}_raw_singlecell_01.h5ad"

    if not path.exists():
        raise FileNotFoundError(f"{path} not found! Download it from GEO GSE264667!")
    adata = ad.read_h5ad(path)
    adata.obs['perturbation'] = adata.obs['gene']
    adata.var_names = adata.var["gene_name"].astype(str)
    adata.var_names_make_unique()
    sc.pp.normalize_total(adata)

    return adata

