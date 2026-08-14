"""
DiSCo: Directed Spatial Communication inference.

End-to-end model combining:
  1. Graph construction (directed, L-R gated)
  2. Directed HGT message passing
  3. Target gene decoder
  4. Multi-sample differential communication
"""
import torch
import torch.nn as nn
from anndata import AnnData

from .graph import build_directed_graph
from .gnn import DirectedHGT
from .target import TargetDecoder
from .diffcomm import aggregate_scores, differential_communication


class DiSCo(nn.Module):
    def __init__(
        self,
        adata: AnnData,
        lr_pairs: list[tuple[int, int]],
        cell_type_key: str = "cell_type",
        spatial_key: str = "spatial",
        r_max: float = 200.0,
        hidden_channels: int = 128,
        out_channels: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        n_target_genes: int = 500,
        nichennet_prior: torch.Tensor = None,
    ):
        super().__init__()
        self.adata = adata
        self.lr_pairs = lr_pairs
        self.cell_type_key = cell_type_key
        self.r_max = r_max

        cell_types = adata.obs[cell_type_key].cat.categories.tolist()
        n_genes = adata.n_vars

        self.gnn = DirectedHGT(
            in_channels={ct: n_genes for ct in cell_types},
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_heads=num_heads,
            num_layers=num_layers,
        )

        self.target_decoder = TargetDecoder(
            n_lr_pairs=len(lr_pairs),
            n_target_genes=n_target_genes,
            n_latent=out_channels,
            nichennet_prior=nichennet_prior,
        )

    def build_graph(self, sample_idx: list[int] = None):
        import torch
        import numpy as np

        obs = self.adata.obs
        X = torch.tensor(self.adata.X.toarray() if hasattr(self.adata.X, "toarray") else self.adata.X, dtype=torch.float32)
        pos = torch.tensor(self.adata.obsm[f"X_{self.adata.uns.get('spatial_key', 'spatial')}"], dtype=torch.float32)
        ct_codes = torch.tensor(obs[self.cell_type_key].cat.codes.values, dtype=torch.long)
        type_names = obs[self.cell_type_key].cat.categories.tolist()

        self._graph = build_directed_graph(
            positions=pos,
            expression=X,
            cell_types=ct_codes,
            lr_pairs=self.lr_pairs,
            type_names=type_names,
            r_max=self.r_max,
        )
        return self._graph

    def forward(self, graph=None):
        if graph is None:
            graph = self._graph
        x_dict = {nt: graph[nt].x for nt in graph.node_types}
        out = self.gnn(x_dict, graph.edge_index_dict)
        return out, graph
