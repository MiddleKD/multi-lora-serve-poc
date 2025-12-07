"""TensorRT build utilities using polygraphy."""

import subprocess
import sys
from pathlib import Path


def build_tensorrt_engine(
    onnx_path: str = "multi_lora_model.onnx",
    engine_path: str = "multi_lora_model.trt",
    fp16: bool = False,
):
    """
    Build TensorRT engine from ONNX model using polygraphy.

    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save TensorRT engine
        fp16: Whether to use FP16 precision

    Returns:
        Path to TensorRT engine
    """
    print(f"Building TensorRT engine using polygraphy...")
    print(f"  ONNX model: {onnx_path}")
    print(f"  Output engine: {engine_path}")
    print(f"  FP16: {fp16}")

    # Build polygraphy command
    cmd = [
        "polygraphy", "convert",
        onnx_path,
        "--convert-to", "trt",
        "-o", engine_path,
    ]

    if fp16:
        cmd.extend(["--fp16"])

    # Add verbose output
    cmd.extend(["--verbose"])

    print(f"\nRunning command:")
    print(f"  {' '.join(cmd)}\n")

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )

        print(result.stdout)
        if result.stderr:
            print("Warnings/Info:")
            print(result.stderr)

        print(f"\n✅ TensorRT engine built successfully: {engine_path}")
        return engine_path

    except subprocess.CalledProcessError as e:
        print(f"\n❌ TensorRT build failed!")
        print(f"Error output:")
        print(e.stderr)
        sys.exit(1)

    except FileNotFoundError:
        print(f"\n❌ polygraphy command not found!")
        print(f"Please install: pip install polygraphy")
        print(f"And ensure TensorRT is installed")
        sys.exit(1)


if __name__ == "__main__":
    build_tensorrt_engine()
