"""
L-R database loading via liana-py.
Returns list of (ligand_gene, receptor_gene) string pairs.
"""
from __future__ import annotations


def load_lrdb(database: str = "CellChatDB", organism: str = "human") -> list[tuple[str, str]]:
    """
    Load ligand-receptor pairs from liana-py.

    Args:
        database: one of "CellChatDB", "NicheNet", "CellPhoneDB", "consensus"
        organism: "human" or "mouse"

    Returns:
        List of (ligand, receptor) gene name tuples.
    """
    try:
        import liana
        resource = liana.resource.select_resource(database)
        pairs = list(zip(resource["ligand"], resource["receptor"]))
        return pairs
    except ImportError:
        raise ImportError("Install liana-py: pip install liana")


def lr_indices(lr_pairs: list[tuple[str, str]], gene_names: list[str]) -> list[tuple[int, int]]:
    """Convert gene name pairs to gene index pairs for a given AnnData."""
    gene_idx = {g: i for i, g in enumerate(gene_names)}
    result = []
    for lig, rec in lr_pairs:
        if lig in gene_idx and rec in gene_idx:
            result.append((gene_idx[lig], gene_idx[rec]))
    return result
