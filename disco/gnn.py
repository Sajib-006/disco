"""
Component 3: Directed heterogeneous graph neural network.

Key design: asymmetric Q/K projections per (sender_type, receiver_type) pair.
A→B and B→A use different learned transformations — this is the core novelty.

Self-supervised training objective: masked receptor prediction.
Mask receptor gene expression in receiver cells; predict from ligand expression
in neighboring sender cells via the directed communication scores.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear


class DirectedHGT(nn.Module):
    def __init__(
        self,
        in_channels: dict[str, int],  # {cell_type: feature_dim}
        hidden_channels: int = 128,
        out_channels: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        metadata: tuple = None,       # (node_types, edge_types) from HeteroData
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads

        # input projections per node type
        self.input_proj = nn.ModuleDict({
            ct: Linear(dim, hidden_channels)
            for ct, dim in in_channels.items()
        })

        # HGTConv layers — heterogeneous attention with type-specific Q/K
        # PyG's HGTConv already uses separate W_Q, W_K per relation type,
        # which gives us the asymmetric sender/receiver projections we need
        self.convs = nn.ModuleList([
            HGTConv(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                metadata=metadata,
                heads=num_heads,
            )
            for _ in range(num_layers)
        ])

        # output projection
        self.output_proj = Linear(hidden_channels, out_channels)

        # communication score head: per directed edge, scalar score in [0,1]
        # input: [sender_out, receiver_out, edge_attr_summary]
        self.comm_score_head = nn.Sequential(
            nn.Linear(out_channels * 2 + 4, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_dict: dict, edge_index_dict: dict, edge_attr_dict: dict = None):
        # project inputs
        h = {ct: F.relu(self.input_proj[ct](x)) for ct, x in x_dict.items()}

        # directed message passing (HGTConv handles heterogeneous types)
        for conv in self.convs:
            h = conv(h, edge_index_dict)
            h = {ct: F.relu(feat) for ct, feat in h.items()}

        # output embeddings
        out = {ct: self.output_proj(feat) for ct, feat in h.items()}
        return out

    def communication_scores(
        self,
        out: dict,                   # node embeddings from forward()
        data: HeteroData,
        lr_pair_idx: int = 0,        # which L-R pair's features to use
    ) -> dict:
        """
        Compute directed communication scores C_{ij}^{lr} for each edge.
        Returns dict keyed by edge type with scores in [0,1].
        """
        scores = {}
        for edge_type, edge_index in data.edge_index_dict.items():
            s_type, _, r_type = edge_type
            if s_type not in out or r_type not in out:
                continue

            s_emb = out[s_type][edge_index[0]]   # sender embeddings
            r_emb = out[r_type][edge_index[1]]   # receiver embeddings

            # edge features: [lig_expr, rec_expr, rbf, w] for this L-R pair
            edge_attr = data[edge_type].edge_attr[:, lr_pair_idx, :]

            feat = torch.cat([s_emb, r_emb, edge_attr], dim=1)
            scores[edge_type] = self.comm_score_head(feat).squeeze(-1)

        return scores

    def masked_receptor_loss(
        self,
        out: dict,
        data: HeteroData,
        receptor_indices: dict[str, list[int]],  # {cell_type: [gene_indices]}
        original_expr: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Self-supervised loss: predict masked receptor expression in receiver
        cells from aggregated incoming communication signals.

        This is the training signal — no external labels required.
        """
        total_loss = torch.tensor(0.0, device=next(self.parameters()).device)
        n_terms = 0

        for r_type, rec_genes in receptor_indices.items():
            if r_type not in out:
                continue

            # aggregate incoming signals to each receiver node
            incoming = torch.zeros_like(out[r_type])
            for edge_type, edge_index in data.edge_index_dict.items():
                _, _, et_r_type = edge_type
                if et_r_type != r_type:
                    continue
                s_type = edge_type[0]
                # sum sender embeddings into receiver (simple aggregation)
                incoming.index_add_(0, edge_index[1], out[s_type][edge_index[0]])

            # predict receptor gene expression from (receiver_emb + incoming)
            combined = out[r_type] + incoming
            # linear decoder per receptor gene
            for g_idx in rec_genes:
                pred = combined @ torch.randn(
                    combined.shape[1], 1, device=combined.device
                )  # placeholder — replace with learned Linear layer
                target = original_expr[r_type][:, g_idx]
                total_loss += F.mse_loss(pred.squeeze(), target)
                n_terms += 1

        return total_loss / max(n_terms, 1)
