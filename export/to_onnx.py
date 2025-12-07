"""ONNX export utilities."""

import torch
import onnx
from pathlib import Path


def export_to_onnx(
    model: torch.nn.Module,
    output_path: str = "model.onnx",
    hidden_dim: int = 128,
    num_loras: int = 5,
    save_pytorch_model: bool = True,
):
    """
    Export PyTorch model to ONNX format.

    Important: Uses all LoRA indices during export to ensure
    all LoRA weights are included in the ONNX graph.

    Args:
        model: PyTorch model to export
        output_path: Path to save ONNX model
        hidden_dim: Hidden dimension size
        num_loras: Number of LoRA adapters
        save_pytorch_model: If True, save PyTorch model for verification
    """
    model.eval()

    # Save PyTorch model weights for verification
    if save_pytorch_model:
        pytorch_path = output_path.replace('.onnx', '.pth')
        torch.save(model.state_dict(), pytorch_path)
        print(f"💾 Saved PyTorch weights: {pytorch_path}")

    # Create dummy inputs that cover ALL LoRA indices
    # This ensures all LoRA weights are included in the exported graph
    batch_size = num_loras
    dummy_input = torch.randn(batch_size, hidden_dim)
    dummy_lora_index = torch.arange(num_loras)  # [0, 1, 2, 3, 4]

    print(f"Exporting to ONNX...")
    print(f"  Output path: {output_path}")
    print(f"  Batch size: {batch_size}")
    print(f"  LoRA indices: {dummy_lora_index.tolist()}")

    # Export to ONNX
    torch.onnx.export(
        model,
        (dummy_input, dummy_lora_index),
        output_path,
        input_names=["input", "lora_index"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch"},
            "lora_index": {0: "batch"},
            "output": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    print(f"✅ ONNX export completed: {output_path}")

    # Verify ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print(f"✅ ONNX model verification passed")

    # Print model info
    print(f"\nONNX Model Info:")
    print(f"  Inputs: {[inp.name for inp in onnx_model.graph.input]}")
    print(f"  Outputs: {[out.name for out in onnx_model.graph.output]}")
    print(f"  Initializers (weights): {len(onnx_model.graph.initializer)}")

    # List all initializer names (to verify LoRA weights are included)
    print(f"\nWeight names:")
    for init in onnx_model.graph.initializer:
        print(f"    {init.name}: shape = {list(init.dims)}")

    return output_path
