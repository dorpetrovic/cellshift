"""Loading the four CRISPRi screens and turning cells into pseudobulk changes.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

CONTROL_LABELS = ("non-targeting", "control", "non_targeting", "NT")


def pseudobulk_lfc(X, perturbation, control_labels=CONTROL_LABELS, pseudocount = 1.0, min_cells = 20):
    """Per-knockdown log-fold-change of mean normalized expression versus controls.

    X: (n_cells, n_genes) normalized counts of each gene per cell.
    perturbation: per-cell knockdown label.
    Returns (knockdowns, lfc) where lfc is (n_knockdowns, n_genes).

    The pseudocode 0.1 is chosen as the +1 initially one was discarding too many genes.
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
    """Load a HepG2 or Jurkat screen from GEO GSE264667, downloading it if needed."""

    import anndata as ad
    import requests
    import scanpy as sc

    lines = ["hepg2","jurkat"]
    line = line.lower()

    if line not in lines:
        raise ValueError("The given line is wrong! It can either be hepg2 for HepG2 or jurkat for Jurkat!")

    path = Path(cache_dir) / f"GSE264667_{line}_raw_singlecell_01.h5ad"

    if not path.exists():
        url = (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/"
                                f"GSE264667/suppl/{path.name}"
        )

        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)

        try:
            with requests.get(url, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                expected_size = response.headers.get("Content-Length")
                downloaded_size = 0
                with temp_path.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
                            downloaded_size += len(chunk)
                if expected_size is not None and downloaded_size != int(expected_size):
                    raise OSError(
                        f"Incomplete download for {path}: expected {expected_size} "
                        f"bytes, received {downloaded_size}"
                    )
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)

    adata = ad.read_h5ad(path)
    adata.obs['perturbation'] = adata.obs['gene']
    adata.var_names = adata.var["gene_name"].astype(str)
    adata.var_names_make_unique()
    sc.pp.normalize_total(adata,target_sum=1e4)

    return adata

