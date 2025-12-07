"""Benchmark different LoRA implementations."""

import torch
import torch.nn as nn
import time
from models.multi_lora import MultiLoRALinear
from models.multi_lora_optimized import OptimizedMultiLoRALinear, ManualGatherLoRA


class BaseOnlyLinear(nn.Module):
    """Base linear layer without LoRA."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TraditionalLoRA(nn.Module):
    """Traditional LoRA with single adapter loaded."""

    def __init__(self, in_features: int, out_features: int, rank: int = 4):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.linear(x)
        lora_out = x @ self.lora_A @ self.lora_B
        return base_out + lora_out


class MaskingLoRA(nn.Module):
    """LoRA with masking (computes all LoRAs, then masks)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_loras: int = 5,
        rank: int = 4,
    ):
        super().__init__()
        self.num_loras = num_loras
        self.linear = nn.Linear(in_features, out_features)
        self.lora_A = nn.Parameter(torch.randn(num_loras, in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(num_loras, rank, out_features))

    def forward(self, x: torch.Tensor, lora_index: torch.Tensor) -> torch.Tensor:
        base_out = self.linear(x)

        # Compute ALL LoRAs
        batch_size = x.size(0)
        lora_outputs_list = []

        for i in range(self.num_loras):
            hidden = x @ self.lora_A[i]  # [B, D] @ [D, R] = [B, R]
            lora_out = hidden @ self.lora_B[i]  # [B, R] @ [R, D] = [B, D]
            lora_outputs_list.append(lora_out)

        # Stack: [N, B, D] -> transpose to [B, N, D]
        lora_outputs = torch.stack(lora_outputs_list, dim=0).transpose(0, 1)

        # Masking
        mask = torch.nn.functional.one_hot(
            lora_index, num_classes=self.num_loras
        ).float()  # [B, N]
        mask = mask.unsqueeze(2)  # [B, N, 1]
        selected = (lora_outputs * mask).sum(dim=1)  # [B, D]

        return base_out + selected


def benchmark_model(model, x, lora_index=None, warmup=10, iterations=100, device="cpu"):
    """Benchmark a model."""
    model = model.to(device)
    x = x.to(device)
    if lora_index is not None:
        lora_index = lora_index.to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            if lora_index is not None:
                _ = model(x, lora_index)
            else:
                _ = model(x)

    # Benchmark
    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(iterations):
            if lora_index is not None:
                _ = model(x, lora_index)
            else:
                _ = model(x)

    if device == "cuda":
        torch.cuda.synchronize()

    end = time.perf_counter()
    avg_time = (end - start) / iterations * 1000  # ms

    return avg_time


def main():
    """Run benchmarks."""
    print("=" * 80)
    print("Multi-LoRA Implementation Benchmark")
    print("=" * 80)

    # Configuration
    batch_size = 32
    hidden_dim = 512
    num_loras = 5
    lora_rank = 8
    iterations = 1000
    warmup = 100

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Hidden dim: {hidden_dim}")
    print(f"LoRA rank: {lora_rank}")
    print(f"Num LoRAs: {num_loras}")
    print(f"Iterations: {iterations}")

    # Create test input
    x = torch.randn(batch_size, hidden_dim)
    lora_index = torch.randint(0, num_loras, (batch_size,))

    # Models
    base_only = BaseOnlyLinear(hidden_dim, hidden_dim)
    traditional = TraditionalLoRA(hidden_dim, hidden_dim, lora_rank)
    gather = MultiLoRALinear(hidden_dim, hidden_dim, num_loras, lora_rank)
    gather_opt = OptimizedMultiLoRALinear(hidden_dim, hidden_dim, num_loras, lora_rank)
    gather_manual = ManualGatherLoRA(hidden_dim, hidden_dim, num_loras, lora_rank)
    masking = MaskingLoRA(hidden_dim, hidden_dim, num_loras, lora_rank)

    print("\n" + "=" * 80)
    print("Benchmark Results")
    print("=" * 80)

    # Benchmark
    results = []

    print("\n1. Base Only (no LoRA)")
    time_base = benchmark_model(base_only, x, None, warmup, iterations, device)
    print(f"   Average time: {time_base:.4f} ms")
    results.append(("Base Only", time_base, 1.0))

    print("\n2. Traditional LoRA (single adapter)")
    time_trad = benchmark_model(traditional, x, None, warmup, iterations, device)
    speedup_trad = time_base / time_trad
    print(f"   Average time: {time_trad:.4f} ms")
    print(f"   Slowdown vs Base: {time_trad/time_base:.2f}x")
    results.append(("Traditional LoRA", time_trad, time_trad / time_base))

    print("\n3. Gather LoRA (current - bmm)")
    time_gather = benchmark_model(gather, x, lora_index, warmup, iterations, device)
    print(f"   Average time: {time_gather:.4f} ms")
    print(f"   Slowdown vs Base: {time_gather/time_base:.2f}x")
    print(f"   vs Traditional: {time_gather/time_trad:.2f}x")
    results.append(("Gather LoRA (bmm)", time_gather, time_gather / time_base))

    print("\n4. Gather LoRA (optimized - einsum)")
    time_gather_opt = benchmark_model(gather_opt, x, lora_index, warmup, iterations, device)
    print(f"   Average time: {time_gather_opt:.4f} ms")
    print(f"   Slowdown vs Base: {time_gather_opt/time_base:.2f}x")
    print(f"   vs Traditional: {time_gather_opt/time_trad:.2f}x")
    print(f"   vs Gather (bmm): {time_gather_opt/time_gather:.2f}x 🚀")
    results.append(("Gather LoRA (einsum)", time_gather_opt, time_gather_opt / time_base))

    print("\n5. Gather LoRA (manual loop)")
    time_gather_manual = benchmark_model(gather_manual, x, lora_index, warmup, iterations, device)
    print(f"   Average time: {time_gather_manual:.4f} ms")
    print(f"   Slowdown vs Base: {time_gather_manual/time_base:.2f}x")
    print(f"   vs Traditional: {time_gather_manual/time_trad:.2f}x")
    print(f"   vs Gather (bmm): {time_gather_manual/time_gather:.2f}x 🚀")
    results.append(("Gather LoRA (manual)", time_gather_manual, time_gather_manual / time_base))

    print("\n6. Masking LoRA (compute all, then mask)")
    time_mask = benchmark_model(masking, x, lora_index, warmup, iterations, device)
    print(f"   Average time: {time_mask:.4f} ms")
    print(f"   Slowdown vs Base: {time_mask/time_base:.2f}x")
    print(f"   vs Gather: {time_mask/time_gather:.2f}x")
    results.append(("Masking LoRA", time_mask, time_mask / time_base))

    # Summary
    print("\n" + "=" * 80)
    print("Summary (sorted by speed)")
    print("=" * 80)
    results.sort(key=lambda x: x[1])

    print(f"\n{'Method':<25} {'Time (ms)':<15} {'Slowdown vs Base':<20}")
    print("-" * 60)
    for name, time_ms, slowdown in results:
        print(f"{name:<25} {time_ms:>10.4f}      {slowdown:>10.2f}x")

    # Analysis
    print("\n" + "=" * 80)
    print("Analysis")
    print("=" * 80)

    print("\n📊 Theoretical Complexity:")
    print(f"   Base Only:      O(B·D²)           = O({batch_size}·{hidden_dim}²)")
    print(f"   Traditional:    O(B·D² + 2BDR)    = O({batch_size}·{hidden_dim}² + 2·{batch_size}·{hidden_dim}·{lora_rank})")
    print(f"   Gather LoRA:    O(B·D² + 2BDR)    = O({batch_size}·{hidden_dim}² + 2·{batch_size}·{hidden_dim}·{lora_rank})")
    print(f"   Masking LoRA:   O(B·D² + 2N·BDR)  = O({batch_size}·{hidden_dim}² + 2·{num_loras}·{batch_size}·{hidden_dim}·{lora_rank})")

    print("\n💡 Key Insights:")
    print("   - Base Only is fastest (no LoRA overhead)")
    print("   - Traditional ≈ Gather in computation")
    print("   - Gather has extra memory access overhead (indexing)")
    print("   - Masking is ~5x slower (computes all LoRAs)")

    print("\n✅ Conclusion:")
    gather_overhead = (time_gather / time_trad - 1) * 100
    if gather_overhead < 10:
        print(f"   Gather overhead is acceptable ({gather_overhead:.1f}%)")
        print("   ✅ Use Gather LoRA for multi-adapter scenarios")
    else:
        print(f"   Gather overhead is significant ({gather_overhead:.1f}%)")
        print("   ⚠️  Consider optimization or traditional approach")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
