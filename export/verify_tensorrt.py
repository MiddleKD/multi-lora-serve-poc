"""TensorRT engine verification utilities."""

import numpy as np

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False


def verify_tensorrt_engine(
    onnx_outputs: dict,
    engine_path: str,
    test_inputs: dict,
    num_loras: int = 5,
):
    """
    Verify TensorRT engine against ONNX outputs.

    Args:
        onnx_outputs: Dict of ONNX outputs for each LoRA index
        engine_path: Path to TensorRT engine
        test_inputs: Dict of test inputs
        num_loras: Number of LoRA adapters
    """
    if not TRT_AVAILABLE:
        print("\n⚠️  TensorRT/PyCUDA not available. Skipping TensorRT verification.")
        print("To enable TensorRT, install:")
        print("  - TensorRT: https://developer.nvidia.com/tensorrt")
        print("  - pycuda: pip install pycuda")
        return False

    print(f"Verifying TensorRT engine: {engine_path}")

    # Load TensorRT engine
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f, trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())

    # Create execution context
    context = engine.create_execution_context()

    # Allocate buffers
    h_input = test_inputs['input']
    h_output = np.empty_like(onnx_outputs[0])

    # Allocate device memory
    d_input = cuda.mem_alloc(h_input.nbytes)
    d_lora_index = cuda.mem_alloc(8)  # int64
    d_output = cuda.mem_alloc(h_output.nbytes)

    # Test with all LoRA indices
    print(f"\nTesting all {num_loras} LoRA indices...")

    max_diff = 0.0
    all_passed = True

    for lora_idx in range(num_loras):
        h_lora_index = np.array([lora_idx] * h_input.shape[0], dtype=np.int64)

        # Copy inputs to device
        cuda.memcpy_htod(d_input, h_input)
        cuda.memcpy_htod(d_lora_index, h_lora_index)

        # Run inference
        bindings = [int(d_input), int(d_lora_index), int(d_output)]
        context.execute_v2(bindings)

        # Copy output back to host
        cuda.memcpy_dtoh(h_output, d_output)

        # Compare with ONNX output
        diff = np.abs(onnx_outputs[lora_idx] - h_output).max()
        max_diff = max(max_diff, diff)

        passed = diff < 1e-4
        status = "✅" if passed else "❌"

        print(f"  {status} LoRA {lora_idx}: max diff = {diff:.2e}")

        if not passed:
            all_passed = False

    print(f"\n{'='*60}")
    if all_passed:
        print(f"✅ All LoRA indices passed! Max diff: {max_diff:.2e}")
        print("TensorRT engine verification successful!")
    else:
        print(f"❌ Some LoRA indices failed! Max diff: {max_diff:.2e}")
        print("TensorRT engine verification failed!")
    print(f"{'='*60}\n")

    return all_passed
