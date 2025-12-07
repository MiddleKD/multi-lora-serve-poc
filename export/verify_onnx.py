"""ONNX model verification utilities."""

import torch
import onnxruntime as ort
import numpy as np


def verify_onnx_model(
    pytorch_model: torch.nn.Module,
    onnx_path: str,
    hidden_dim: int = 128,
    num_loras: int = 5,
    load_weights: bool = True,
):
    """
    Verify ONNX model against PyTorch model.

    Tests all LoRA indices to ensure:
    1. All LoRA weights are present
    2. Outputs match between PyTorch and ONNX

    Args:
        pytorch_model: Original PyTorch model
        onnx_path: Path to ONNX model
        hidden_dim: Hidden dimension size
        num_loras: Number of LoRA adapters
        load_weights: If True, load weights from saved PyTorch model
    """
    print(f"Verifying ONNX model: {onnx_path}")

    # Load PyTorch model weights if available
    if load_weights:
        pytorch_path = onnx_path.replace('.onnx', '.pth')
        try:
            pytorch_model.load_state_dict(torch.load(pytorch_path, weights_only=True))
            print(f"📥 Loaded PyTorch weights from: {pytorch_path}")
        except FileNotFoundError:
            print(f"⚠️  PyTorch weights not found: {pytorch_path}")
            print(f"   Using random weights - results may not match!")

    pytorch_model.eval()

    # Load ONNX model
    ort_session = ort.InferenceSession(onnx_path)

    # Print ONNX runtime info
    print(f"\nONNX Runtime Info:")
    print(f"  Inputs: {[inp.name for inp in ort_session.get_inputs()]}")
    print(f"  Outputs: {[out.name for out in ort_session.get_outputs()]}")

    # Test with all LoRA indices
    print(f"\n Testing all {num_loras} LoRA indices...")
    batch_size = 3
    test_input = torch.randn(batch_size, hidden_dim)

    max_diff = 0.0
    all_passed = True

    for lora_idx in range(num_loras):
        lora_index = torch.tensor([lora_idx] * batch_size, dtype=torch.long)

        # PyTorch inference
        pytorch_model.eval()
        with torch.no_grad():
            pytorch_output = pytorch_model(test_input, lora_index)

        # ONNX inference
        onnx_inputs = {
            "input": test_input.numpy().astype(np.float32),
            "lora_index": lora_index.numpy().astype(np.int64),
        }
        onnx_output = ort_session.run(None, onnx_inputs)[0]

        # Compare outputs
        diff = np.abs(pytorch_output.numpy() - onnx_output).max()
        max_diff = max(max_diff, diff)

        passed = diff < 1e-5
        status = "✅" if passed else "❌"

        print(f"  {status} LoRA {lora_idx}: max diff = {diff:.2e}")

        if not passed:
            all_passed = False

    print(f"\n{'='*60}")
    if all_passed:
        print(f"✅ All LoRA indices passed! Max diff: {max_diff:.2e}")
        print("ONNX model verification successful!")
    else:
        print(f"❌ Some LoRA indices failed! Max diff: {max_diff:.2e}")
        print("ONNX model verification failed!")
    print(f"{'='*60}\n")

    return all_passed
