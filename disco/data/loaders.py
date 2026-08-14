"""
Data loaders for Visium and CODEX inputs.
Returns AnnData objects in DiSCo-compatible format.
"""
from __future__ import annotations
from pathlib import Path
import anndata as ad
import scanpy as sc


def load_visium(path: str | Path, min_counts: int = 100) -> ad.AnnData:
    """
    Load 10x Visium data from a Space Ranger output directory.
    Performs basic QC filtering and normalization.
    """
    adata = sc.read_visium(path)
    sc.pp.filter_cells(adata, min_counts=min_counts)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def load_codex(path: str | Path, cell_type_col: str = "cell_type") -> ad.AnnData:
    """
    Load CODEX spatial proteomics data from a CSV/h5ad file.
    Expects columns: x, y, cell_type, and protein expression columns.

    For Schurch 2020 CRC CODEX: download from
    https://data.mendeley.com/datasets/mpjzbtfgfr/1
    """
    path = Path(path)
    if path.suffix == ".h5ad":
        adata = ad.read_h5ad(path)
    elif path.suffix == ".csv":
        import pandas as pd
        import numpy as np

        df = pd.read_csv(path)
        coord_cols = ["x", "y"]
        meta_cols = [c for c in df.columns if c in [cell_type_col, "patient", "sample", "TMA_xy", "Group"]]
        expr_cols = [c for c in df.columns if c not in coord_cols + meta_cols]

        adata = ad.AnnData(
            X=df[expr_cols].values.astype(np.float32),
            obs=df[meta_cols].reset_index(drop=True),
        )
        adata.var_names = expr_cols
        adata.obsm["X_spatial"] = df[coord_cols].values.astype(np.float32)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    if cell_type_col in adata.obs:
        adata.obs[cell_type_col] = adata.obs[cell_type_col].astype("category")

    return adata
