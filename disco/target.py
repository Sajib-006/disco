"""
Component 4: Downstream target gene inference.

Maps directed communication scores → transcriptional response in receiver cells.
gamma[lr, g] = how much L-R signal lr induces target gene g.

Differs from NicheNet: spatial, continuous, jointly trained with GNN.
NicheNet prior used as soft regularizer (sign constraint only).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TargetDecoder(nn.Module):
    def __init__(
        self,
        n_lr_pairs: int,
        n_target_genes: int,
        n_latent: int = 64,
        nichennet_prior: torch.Tensor = None,  # (n_lr_pairs, n_target_genes), signs {-1,0,+1}
        lambda_prior: float = 0.1,
    ):
        super().__init__()
        self.n_lr = n_lr_pairs
        self.n_genes = n_target_genes
        self.lambda_prior = lambda_prior

        # gamma: (n_lr_pairs, n_target_genes) — core learnable parameter
        self.gamma = nn.Parameter(torch.zeros(n_lr_pairs, n_target_genes))
        nn.init.normal_(self.gamma, std=0.01)

        # cell-intrinsic baseline decoder
        self.baseline = nn.Linear(n_latent, n_target_genes)

        if nichennet_prior is not None:
            self.register_buffer("prior", nichennet_prior.float())
        else:
            self.prior = None

    def forward(
        self,
        signal: torch.Tensor,        # (N_cells, n_lr_pairs) aggregated incoming signal
        latent_z: torch.Tensor,      # (N_cells, n_latent) cell intrinsic state
    ) -> torch.Tensor:
        """
        Predict target gene expression:
            log(mu_g) = baseline(z) + signal @ gamma
        Returns log-mean expression (N_cells, n_target_genes).
        """
        intrinsic = self.baseline(latent_z)              # (N, G)
        induced = signal @ self.gamma                     # (N, G)
        return intrinsic + induced

    def prior_loss(self) -> torch.Tensor:
        """
        Penalize gamma values whose sign contradicts the NicheNet prior.
        ReLU(-prior * gamma) > 0 only when sign is wrong.
        """
        if self.prior is None:
            return torch.tensor(0.0)
        return self.lambda_prior * F.relu(-self.prior * self.gamma).sum()

    def reconstruction_loss(
        self,
        pred_log_mu: torch.Tensor,   # (N, G)
        observed: torch.Tensor,      # (N, G) raw counts
        theta: float = 10.0,         # NegBin dispersion
    ) -> torch.Tensor:
        """NegBin log-likelihood loss for target gene expression."""
        mu = torch.exp(pred_log_mu).clamp(min=1e-6)
        # NegBin NLL: -log NB(x; mu, theta)
        nll = (
            torch.lgamma(observed + theta)
            - torch.lgamma(torch.tensor(theta))
            - torch.lgamma(observed + 1)
            + theta * torch.log(theta / (theta + mu))
            + observed * torch.log(mu / (theta + mu))
        )
        return -nll.mean()

    def spatial_induction_map(
        self,
        signal: torch.Tensor,        # (N_cells, n_lr_pairs)
        lr_idx: int,
        gene_idx: int,
    ) -> torch.Tensor:
        """
        Induction_j^{lr→g} = S_j^{lr} * gamma[lr, g]
        Returns per-cell induction score for visualization.
        """
        return signal[:, lr_idx] * self.gamma[lr_idx, gene_idx]
