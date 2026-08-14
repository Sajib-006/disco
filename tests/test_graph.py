"""Smoke tests for directed graph construction."""
import torch
import pytest
from disco.graph import build_directed_graph


def make_dummy_data(n_cells=50, n_genes=20, n_types=3):
    positions = torch.rand(n_cells, 2) * 1000
    expression = torch.rand(n_cells, n_genes)
    cell_types = torch.randint(0, n_types, (n_cells,))
    type_names = [f"type_{i}" for i in range(n_types)]
    lr_pairs = [(0, 1), (2, 3), (4, 5)]
    return positions, expression, cell_types, type_names, lr_pairs


def test_graph_builds():
    pos, expr, ct, names, lr = make_dummy_data()
    graph = build_directed_graph(pos, expr, ct, lr, names, r_max=500.0)
    assert graph is not None
    assert len(graph.node_types) > 0


def test_graph_has_directed_edges():
    pos, expr, ct, names, lr = make_dummy_data()
    graph = build_directed_graph(pos, expr, ct, lr, names, r_max=500.0)
    # edges should be directed: (sender, comm, receiver) types
    for edge_type in graph.edge_types:
        assert edge_type[1] == "comm"
        s, r = edge_type[0], edge_type[2]
        # reverse edge is a different type — not symmetric
        reverse = (r, "comm", s)
        if reverse in graph.edge_types:
            fwd_idx = graph[edge_type].edge_index
            rev_idx = graph[reverse].edge_index
            # forward and reverse should not be identical
            assert not (fwd_idx.shape == rev_idx.shape and
                        torch.equal(fwd_idx[0], rev_idx[1]))
