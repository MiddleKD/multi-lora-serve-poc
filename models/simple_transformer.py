"""Simple transformer layer for POC."""

import torch
import torch.nn as nn
from .multi_lora import MultiLoRALinear


class SimpleTransformer(nn.Module):
    """
    Extremely simple transformer-like model for POC.

    Architecture:
        Input -> MultiLoRALinear -> Output

    Args:
        hidden_dim: Hidden dimension size
        num_loras: Number of LoRA adapters
        lora_rank: Rank of LoRA matrices
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_loras: int = 5,
        lora_rank: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_loras = num_loras
        self.lora_rank = lora_rank

        # Single linear layer with multi-LoRA support
        self.linear = MultiLoRALinear(
            in_features=hidden_dim,
            out_features=hidden_dim,
            num_loras=num_loras,
            lora_rank=lora_rank,
        )

    def forward(self, x: torch.Tensor, lora_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape [batch_size, hidden_dim]
            lora_index: LoRA index tensor of shape [batch_size] with values in [0, num_loras-1]

        Returns:
            Output tensor of shape [batch_size, hidden_dim]
        """
        return self.linear(x, lora_index)
