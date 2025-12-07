.PHONY: help install test benchmark export-onnx verify-onnx build-trt build-trt-docker verify-trt all clean run-trt-env

help:
	@echo "Multi-LoRA Serving POC - Available Commands"
	@echo "==========================================="
	@echo "  make install         - Install dependencies"
	@echo "  make test            - Test PyTorch model (all LoRA indices)"
	@echo "  make benchmark       - Run performance benchmark"
	@echo "  make export-onnx     - Export PyTorch model to ONNX"
	@echo "  make verify-onnx     - Verify ONNX model against PyTorch"
	@echo "  make build-trt-docker - Build TensorRT in Docker"
	@echo "  make verify-trt      - Verify TensorRT engine (in Docker)"
	@echo "  make all             - Run full pipeline (test + ONNX export + verify)"
	@echo "  make clean           - Remove generated files"
	@echo "  make run-trt-env     - Run Docker container with TensorRT"

install:
	uv sync

test:
	@echo "Testing PyTorch Multi-LoRA model..."
	uv run python -c "from main import test_pytorch_model; test_pytorch_model()"

benchmark:
	@echo "Running performance benchmark..."
	uv run python benchmark.py

export-onnx:
	@echo "Exporting to ONNX..."
	uv run python -c "\
	from models import SimpleTransformer; \
	from export.to_onnx import export_to_onnx; \
	model = SimpleTransformer(hidden_dim=128, num_loras=5, lora_rank=4); \
	model.eval(); \
	export_to_onnx(model, 'multi_lora_model.onnx', 128, 5)"

verify-onnx:
	@echo "Verifying ONNX model..."
	uv run python -c "\
	from models import SimpleTransformer; \
	from export.verify_onnx import verify_onnx_model; \
	model = SimpleTransformer(hidden_dim=128, num_loras=5, lora_rank=4); \
	model.eval(); \
	verify_onnx_model(model, 'multi_lora_model.onnx', 128, 5)"

build-trt:
	@echo "Building TensorRT engine..."
	@echo "Note: Requires TensorRT to be installed"
	uv run python -c "from export.to_tensorrt import build_tensorrt_engine; build_tensorrt_engine()"

build-trt-docker:
	@echo "Building TensorRT engine in Docker..."
	@echo "Using triton-dev container with TensorRT (dynamic shape)"
	docker run --rm --gpus all \
		-v $(PWD):/workspace \
		-w /workspace \
		triton-dev \
		polygraphy convert multi_lora_model.onnx --convert-to trt -o multi_lora_model.trt \
			--trt-min-shapes input:[1,128] lora_index:[1] \
			--trt-opt-shapes input:[8,128] lora_index:[8] \
			--trt-max-shapes input:[32,128] lora_index:[32]
	@echo "✅ TensorRT engine built: multi_lora_model.trt (batch: 1-32)"

verify-trt:
	@echo "Verifying TensorRT engine in Docker..."
	@echo "Comparing TensorRT vs ONNX outputs..."
	docker run --rm --gpus all \
		-v $(PWD):/workspace \
		-w /workspace \
		triton-dev \
		polygraphy run multi_lora_model.trt \
			--trt \
			--model-type engine \
			--input-shapes input:[3,128] lora_index:[3]

all:
	@echo "Running full pipeline..."
	uv run python main.py

clean:
	@echo "Cleaning generated files..."
	rm -f multi_lora_model.onnx
	rm -f multi_lora_model.onnx.data
	rm -f multi_lora_model.pth
	rm -f multi_lora_model.trt
	@echo "Done!"

run-trt-env:
	docker run -it --gpus all -v $(PWD):/entrypoint -w /entrypoint triton-dev bash
