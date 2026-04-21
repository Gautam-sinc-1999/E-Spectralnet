import torch
import numpy as np
import torch.nn as nn


class SpectralNetModel(nn.Module):
    def __init__(self, architecture: dict, input_dim: int):
        super(SpectralNetModel, self).__init__()
        self.architecture = architecture
        self.layers = nn.ModuleList()
        self.input_dim = input_dim

        current_dim = self.input_dim
        for i, layer in enumerate(self.architecture):
            next_dim = layer
            if i == len(self.architecture) - 1:
                self.layers.append(
                    nn.Sequential(nn.Linear(current_dim, next_dim), nn.Tanh())
                )
            else:
                self.layers.append(
                    nn.Sequential(nn.Linear(current_dim, next_dim), nn.LeakyReLU())
                )
            current_dim = next_dim

    def _make_orthonorm_weights(self, Y: torch.Tensor) -> torch.Tensor:
        """
        Orthonormalize output using QR + pseudo-inverse for stability.
        Handles singular matrices safely (important for synthetic data).
        """
        m = Y.shape[0]

        # QR decomposition
        _, R = torch.linalg.qr(Y)

        # Add epsilon to diagonal (stability against singularity)
        eps = 1e-6
        R = R + eps * torch.eye(R.size(0), device=R.device)

        # Use pseudo-inverse instead of inverse (handles singular matrices)
        R_inv = torch.linalg.pinv(R)

        orthonorm_weights = np.sqrt(m) * R_inv
        return orthonorm_weights

    def forward(self, x: torch.Tensor, should_update_orth_weights: bool = True) -> torch.Tensor:
        """
        Forward pass with safe orthonormalization.
        """
        for layer in self.layers:
            x = layer(x)

        Y_tilde = x

        # Update orthonormal weights during training
        if should_update_orth_weights:
            self.orthonorm_weights = self._make_orthonorm_weights(Y_tilde)

        # Ensure weights exist during inference
        if not hasattr(self, 'orthonorm_weights'):
            self.orthonorm_weights = self._make_orthonorm_weights(Y_tilde)

        Y = Y_tilde @ self.orthonorm_weights
        return Y
