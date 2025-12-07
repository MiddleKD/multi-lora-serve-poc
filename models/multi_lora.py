"""Multi-LoRA implementation using Gather for ONNX compatibility."""

import torch
import torch.nn as nn


class MultiLoRALinear(nn.Module):
    """
    Linear layer with multiple LoRA adapters.

    Uses Gather (indexing) for efficient LoRA selection.
    - All LoRA weights remain in GPU memory
    - Only the selected LoRA is computed (not all LoRAs)
    - ONNX compatible via Gather operator

    Args:
        in_features: Input feature dimension
        out_features: Output feature dimension
        num_loras: Number of LoRA adapters (default: 5)
        lora_rank: Rank of LoRA matrices (default: 4)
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

        # LoRA adapters: each LoRA has two matrices A and B
        # LoRA computation: x @ A @ B
        # Shape: [num_loras, in_features, rank]
        self.lora_A = nn.Parameter(
            torch.randn(num_loras, in_features, lora_rank) * 0.01
        )
        # Shape: [num_loras, rank, out_features]
        self.lora_B = nn.Parameter(
            torch.zeros(num_loras, lora_rank, out_features)
        )

    def forward(self, x: torch.Tensor, lora_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with LoRA selection using Gather.

        Args:
            x: Input tensor of shape [batch_size, in_features]
            lora_index: LoRA selection index of shape [batch_size] with values in [0, num_loras-1]

        Returns:
            Output tensor of shape [batch_size, out_features]
        """
        # Base linear transformation
        base_output = self.base_linear(x)  # [batch_size, out_features]

        # Gather selected LoRA weights using indexing
        # This becomes ONNX Gather operator - only selected LoRAs are computed!
        # lora_A: [num_loras, in_features, rank]
        # lora_index: [batch_size]
        selected_A = self.lora_A[lora_index]  # [batch_size, in_features, rank]
        selected_B = self.lora_B[lora_index]  # [batch_size, rank, out_features]

        # Compute LoRA output: x @ A @ B
        # x: [batch_size, in_features]
        # selected_A: [batch_size, in_features, rank]
        # Use batch matrix multiplication (bmm)
        hidden = torch.bmm(
            x.unsqueeze(1),  # [batch_size, 1, in_features]
            selected_A  # [batch_size, in_features, rank]
        ).squeeze(1)  # [batch_size, rank]

        # hidden: [batch_size, rank]
        # selected_B: [batch_size, rank, out_features]
        lora_output = torch.bmm(
            hidden.unsqueeze(1),  # [batch_size, 1, rank]
            selected_B  # [batch_size, rank, out_features]
        ).squeeze(1)  # [batch_size, out_features]

        # Final output: base + LoRA
        output = base_output + lora_output

        return output
