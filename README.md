# Multi-LoRA Serving POC

간단한 Multi-LoRA 추론 시스템 POC (Proof of Concept)

## 핵심 설계

### Multi-LoRA with Gather
- **5개의 LoRA adapters** (모두 GPU 메모리에 상주)
- **Gather 방식**: `lora_A[lora_index]`로 선택된 LoRA만 계산
- **선택되지 않은 LoRA**: 계산 안 됨 (weight는 메모리에 유지)
- **ONNX/TensorRT 호환**: Gather operator 사용

### 구조
```
SimpleTransformer
└── MultiLoRALinear
    ├── base_linear (Linear layer)
    ├── lora_A [5, in_features, rank]  # 5개 LoRA A matrices
    └── lora_B [5, rank, out_features] # 5개 LoRA B matrices
```

## 빠른 시작

```bash
# 의존성 설치
make install

# 전체 파이프라인 실행 (PyTorch + ONNX)
make all

# 개별 실행
make test          # PyTorch 모델 테스트
make export-onnx   # ONNX export
make verify-onnx   # ONNX 검증
```

## TensorRT 빌드

TensorRT가 설치된 환경에서:

```bash
# Python 스크립트 사용
make build-trt

# 또는 polygraphy 직접 사용
make build-trt-polygraphy

# Docker 환경 (TensorRT 포함)
make run-trt-env
```

## 검증 결과

### PyTorch
- ✅ 모든 5개 LoRA index 테스트 통과
- ✅ Mixed indices batch 지원

### ONNX
- ✅ 모든 LoRA weights 포함 확인
  - `val_0: [5, 128, 4]` (lora_A)
  - `val_8: [5, 4, 128]` (lora_B)
- ✅ 출력 일치 검증: max diff = 5.96e-07

### TensorRT
- 📝 TensorRT 환경에서 테스트 가능

## 프로젝트 구조

```
multi_lora_serve/
├── models/
│   ├── multi_lora.py          # Gather 방식 Multi-LoRA
│   └── simple_transformer.py  # Simple Transformer
├── export/
│   ├── to_onnx.py            # ONNX export
│   ├── verify_onnx.py        # ONNX 검증
│   ├── to_tensorrt.py        # TensorRT 빌드
│   └── verify_tensorrt.py    # TensorRT 검증
├── main.py                    # 전체 파이프라인
├── Makefile                   # 편의 명령어
└── README.md
```

## 코드 예시

```python
from models import SimpleTransformer
import torch

# 모델 생성
model = SimpleTransformer(hidden_dim=128, num_loras=5, lora_rank=4)
model.eval()

# 추론
x = torch.randn(3, 128)           # [batch_size, hidden_dim]
lora_index = torch.tensor([0, 2, 4])  # [batch_size]

output = model(x, lora_index)     # [batch_size, hidden_dim]
```

## 의존성

- PyTorch >= 2.0.0
- ONNX >= 1.15.0
- ONNXRuntime >= 1.16.0
- Polygraphy >= 0.49.0
- TensorRT >= 10.0 (optional, TensorRT 빌드용)

## 명령어

```bash
make help          # 사용 가능한 명령어 보기
make install       # 의존성 설치
make test          # PyTorch 테스트
make export-onnx   # ONNX export
make verify-onnx   # ONNX 검증
make build-trt     # TensorRT 빌드
make all           # 전체 파이프라인
make clean         # 생성 파일 제거
```
