"""Optimized Multi-LoRA implementation."""

import torch
import torch.nn as nn


class OptimizedMultiLoRALinear(nn.Module):
    """
    Optimized Multi-LoRA Linear layer.

    Avoids torch.bmm by using batch-wise indexing and matmul.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_loras: int = 5,
        lora_rank: int = 4,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_loras = num_loras
        self.lora_rank = lora_rank

        # Base linear layer
        self.base_linear = nn.Linear(in_features, out_features)

        # LoRA adapters
        self.lora_A = nn.Parameter(
            torch.randn(num_loras, in_features, lora_rank) * 0.01
        )
        self.lora_B = nn.Parameter(
            torch.zeros(num_loras, lora_rank, out_features)
        )

    def forward(self, x: torch.Tensor, lora_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using optimized indexing.

        Args:
            x: [batch_size, in_features]
            lora_index: [batch_size]

        Returns:
            [batch_size, out_features]
        """
        batch_size = x.size(0)
        base_output = self.base_linear(x)

        # Create batch indices for advanced indexing
        batch_indices = torch.arange(batch_size, device=x.device)

        # Optimized approach: use advanced indexing without bmm
        # selected_A: [batch_size, in_features, rank]
        selected_A = self.lora_A[lora_index]
        selected_B = self.lora_B[lora_index]

        # Compute with einsum (might be faster)
        hidden = torch.einsum('bi,bir->br', x, selected_A)
        lora_output = torch.einsum('br,bro->bo', hidden, selected_B)

        return base_output + lora_output


class ManualGatherLoRA(nn.Module):
    """
    Manual gather without bmm - using loop.

    Surprisingly, explicit loop might be faster due to better kernel fusion.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_loras: int = 5,
        lora_rank: int = 4,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_loras = num_loras
        self.lora_rank = lora_rank

        self.base_linear = nn.Linear(in_features, out_features)
        self.lora_A = nn.Parameter(
            torch.randn(num_loras, in_features, lora_rank) * 0.01
        )
        self.lora_B = nn.Parameter(
            torch.zeros(num_loras, lora_rank, out_features)
        )

    def forward(self, x: torch.Tensor, lora_index: torch.Tensor) -> torch.Tensor:
        """Forward with manual gather."""
        batch_size = x.size(0)
        base_output = self.base_linear(x)

        # Pre-allocate output
        lora_output = torch.zeros_like(base_output)

        # Manual gather - process each unique index
        unique_indices = torch.unique(lora_index)

        for idx in unique_indices:
            mask = lora_index == idx
            x_subset = x[mask]

            # Compute for this LoRA only
            hidden = x_subset @ self.lora_A[idx]
            output_subset = hidden @ self.lora_B[idx]

            lora_output[mask] = output_subset

        return base_output + lora_output
