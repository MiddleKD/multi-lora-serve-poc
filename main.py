"""Test script for Multi-LoRA model."""

import torch
from models import SimpleTransformer
from export.to_onnx import export_to_onnx
from export.verify_onnx import verify_onnx_model


def test_pytorch_model():
    """Test PyTorch model with all LoRA indices."""
    print("=" * 60)
    print("Testing PyTorch Multi-LoRA Model")
    print("=" * 60)

    # Model configuration
    batch_size = 3
    hidden_dim = 128
    num_loras = 5
    lora_rank = 4

    # Create model
    model = SimpleTransformer(
        hidden_dim=hidden_dim,
        num_loras=num_loras,
        lora_rank=lora_rank,
    )
    model.eval()

    print(f"\nModel Configuration:")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Num LoRAs: {num_loras}")
    print(f"  LoRA rank: {lora_rank}")

    # Test with all LoRA indices
    print(f"\nTesting all {num_loras} LoRA indices...")
    dummy_input = torch.randn(batch_size, hidden_dim)

    for lora_idx in range(num_loras):
        lora_index = torch.tensor([lora_idx] * batch_size)

        with torch.no_grad():
            output = model(dummy_input, lora_index)

        print(f"  LoRA {lora_idx}: output shape = {output.shape}, "
              f"mean = {output.mean():.4f}, std = {output.std():.4f}")

    # Test with mixed indices in a batch
    print(f"\nTesting mixed LoRA indices in batch...")
    mixed_indices = torch.tensor([0, 2, 4])

    with torch.no_grad():
        output = model(dummy_input, mixed_indices)

    print(f"  Indices {mixed_indices.tolist()}: output shape = {output.shape}")
    print(f"  Output stats: mean = {output.mean():.4f}, std = {output.std():.4f}")

    print("\n✅ PyTorch model test passed!\n")

    return model, dummy_input


def test_onnx_export(model):
    """Test ONNX export."""
    print("=" * 60)
    print("Testing ONNX Export")
    print("=" * 60)

    hidden_dim = 128
    num_loras = 5

    # Export to ONNX
    onnx_path = export_to_onnx(
        model=model,
        output_path="multi_lora_model.onnx",
        hidden_dim=hidden_dim,
        num_loras=num_loras,
    )

    print()
    return onnx_path, model


def main():
    """Main test function."""
    # Configuration
    hidden_dim = 128
    num_loras = 5
    lora_rank = 4

    # Step 1: Create and test PyTorch model
    print("=" * 60)
    print("Creating PyTorch Model")
    print("=" * 60)

    model = SimpleTransformer(
        hidden_dim=hidden_dim,
        num_loras=num_loras,
        lora_rank=lora_rank,
    )
    model.eval()
    print(f"✅ Model created\n")

    # Test PyTorch model
    test_pytorch_model()

    # Step 2: Export to ONNX (using the same model)
    onnx_path, exported_model = test_onnx_export(model)

    # Step 3: Verify ONNX model (using the same model that was exported)
    print("=" * 60)
    print("Verifying ONNX Model")
    print("=" * 60)

    verify_onnx_model(
        pytorch_model=exported_model,
        onnx_path=onnx_path,
        hidden_dim=hidden_dim,
        num_loras=num_loras,
    )


if __name__ == "__main__":
    main()
