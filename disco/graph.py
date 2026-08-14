"""
Component 2: Directed heterogeneous spatial graph construction.

Nodes  = virtual cells (from deconvolution or CODEX directly)
Edges  = directed sender→receiver, gated by ligand/receptor co-expression
         and spatial proximity via RBF kernel
"""
import torch
import numpy as np
from torch_geometric.data import HeteroData
from torch_geometric.nn import radius


def build_directed_graph(
    positions: torch.Tensor,        # (N, 2) cell x/y coords
    expression: torch.Tensor,       # (N, G) gene expression
    cell_types: torch.Tensor,       # (N,) integer cell type labels
    lr_pairs: list[tuple[int, int]],# [(ligand_idx, receptor_idx), ...]
    type_names: list[str],          # cell type names indexed by cell_types
    r_max: float = 200.0,           # max communication radius (μm)
    sigma_spatial: float = 100.0,   # RBF bandwidth (μm)
    edge_threshold: float = 0.05,   # min edge weight to keep
) -> HeteroData:
    """
    Build a directed heterogeneous PyG graph for cell-cell communication.

    Edge weight: w_{ij}^{lr} = sigmoid(x_i[l]) * sigmoid(x_j[r]) * rbf(dist)
    Direction: i (sender, expresses ligand l) → j (receiver, expresses receptor r)
    """
    data = HeteroData()

    # store nodes per cell type
    for ct_idx, ct_name in enumerate(type_names):
        mask = (cell_types == ct_idx)
        if mask.sum() == 0:
            continue
        data[ct_name].x = expression[mask]
        data[ct_name].pos = positions[mask]
        data[ct_name].orig_idx = torch.where(mask)[0]

    # build directed edges for each (sender_type, receiver_type) pair
    for s_idx, s_name in enumerate(type_names):
        if s_name not in data.node_types:
            continue
        s_mask = (cell_types == s_idx)
        s_pos = positions[s_mask]
        s_orig = torch.where(s_mask)[0]

        for r_idx, r_name in enumerate(type_names):
            if r_name not in data.node_types:
                continue
            r_mask = (cell_types == r_idx)
            r_pos = positions[r_mask]
            r_orig = torch.where(r_mask)[0]

            # radius graph: find all (sender, receiver) pairs within r_max
            # assign_index returns (receiver_local, sender_local)
            assign = radius(r_pos, s_pos, r=r_max)
            if assign.shape[1] == 0:
                continue
            s_local = assign[0]  # sender local indices
            r_local = assign[1]  # receiver local indices

            # spatial RBF weight
            dist = torch.norm(s_pos[s_local] - r_pos[r_local], dim=1)
            rbf = torch.exp(-dist**2 / (2 * sigma_spatial**2))

            # accumulate edge features across all L-R pairs
            edge_feats_list = []
            valid_mask_any = torch.zeros(s_local.shape[0], dtype=torch.bool)

            for lig_idx, rec_idx in lr_pairs:
                lig_expr = torch.sigmoid(expression[s_orig[s_local], lig_idx])
                rec_expr = torch.sigmoid(expression[r_orig[r_local], rec_idx])
                w = lig_expr * rec_expr * rbf

                valid = w > edge_threshold
                valid_mask_any |= valid
                edge_feats_list.append(
                    torch.stack([lig_expr, rec_expr, rbf, w], dim=1)
                )

            if not valid_mask_any.any():
                continue

            # keep only edges with at least one active L-R pair
            keep = valid_mask_any
            edge_index = torch.stack([s_local[keep], r_local[keep]], dim=0)
            edge_attr = torch.stack(
                [f[keep] for f in edge_feats_list], dim=1
            )  # (E_kept, |LR|, 4)

            data[s_name, "comm", r_name].edge_index = edge_index
            data[s_name, "comm", r_name].edge_attr = edge_attr

    return data
