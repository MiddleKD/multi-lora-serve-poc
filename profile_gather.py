"""Profile Gather operation overhead."""

import torch
import time


def profile_operation(name, func, iterations=1000, warmup=100):
    """Profile an operation."""
    # Warmup
    for _ in range(warmup):
        func()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iterations):
        func()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end = time.perf_counter()
    avg_time = (end - start) / iterations * 1000  # ms

    print(f"{name:<40} {avg_time:>10.4f} ms")
    return avg_time


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # Setup
    batch_size = 32
    hidden_dim = 512
    rank = 8
    num_loras = 5

    x = torch.randn(batch_size, hidden_dim, device=device)
    lora_A = torch.randn(num_loras, hidden_dim, rank, device=device)
    lora_B = torch.randn(num_loras, rank, hidden_dim, device=device)
    lora_index = torch.randint(0, num_loras, (batch_size,), device=device)

    print("=" * 60)
    print("Profiling Individual Operations")
    print("=" * 60)
    print()

    # 1. Pure Gather operation
    def gather_only():
        selected_A = lora_A[lora_index]
        selected_B = lora_B[lora_index]
        return selected_A, selected_B

    time_gather = profile_operation("1. Gather only", gather_only)

    # 2. Gather + reshape
    def gather_reshape():
        selected_A = lora_A[lora_index]
        selected_B = lora_B[lora_index]
        x_expanded = x.unsqueeze(1)
        return selected_A, selected_B, x_expanded

    time_gather_reshape = profile_operation("2. Gather + unsqueeze", gather_reshape)

    # 3. Current bmm approach
    def current_bmm():
        selected_A = lora_A[lora_index]
        selected_B = lora_B[lora_index]
        hidden = torch.bmm(x.unsqueeze(1), selected_A).squeeze(1)
        output = torch.bmm(hidden.unsqueeze(1), selected_B).squeeze(1)
        return output

    time_bmm = profile_operation("3. Current (Gather + bmm)", current_bmm)

    # 4. Alternative: einsum
    def einsum_approach():
        selected_A = lora_A[lora_index]
        selected_B = lora_B[lora_index]
        hidden = torch.einsum('bd,bdr->br', x, selected_A)
        output = torch.einsum('br,brd->bd', hidden, selected_B)
        return output

    time_einsum = profile_operation("4. Alternative (Gather + einsum)", einsum_approach)

    # 5. Alternative: vectorized matmul
    def vectorized_matmul():
        selected_A = lora_A[lora_index]
        selected_B = lora_B[lora_index]
        # [B,D] * [B,D,R] -> [B,R]
        hidden = (x.unsqueeze(2) * selected_A).sum(dim=1)
        # [B,R] * [B,R,D] -> [B,D]
        output = (hidden.unsqueeze(2) * selected_B).sum(dim=1)
        return output

    time_vec = profile_operation("5. Alternative (Gather + vectorized)", vectorized_matmul)

    # 6. For comparison: Traditional (single LoRA)
    single_A = lora_A[0]
    single_B = lora_B[0]

    def traditional():
        hidden = x @ single_A
        output = hidden @ single_B
        return output

    time_trad = profile_operation("6. Traditional (single LoRA, no gather)", traditional)

    print()
    print("=" * 60)
    print("Analysis")
    print("=" * 60)
    print()

    gather_overhead = time_gather / time_trad * 100
    bmm_overhead = (time_bmm - time_gather) / time_trad * 100
    total_overhead = time_bmm / time_trad * 100

    print(f"Traditional baseline:           {time_trad:.4f} ms")
    print(f"Pure Gather overhead:           {time_gather:.4f} ms ({gather_overhead:.1f}%)")
    print(f"bmm overhead:                   {time_bmm - time_gather:.4f} ms ({bmm_overhead:.1f}%)")
    print(f"Total (Gather + bmm):           {time_bmm:.4f} ms ({total_overhead:.1f}%)")
    print()

    print("Alternatives:")
    einsum_speedup = time_bmm / time_einsum
    vec_speedup = time_bmm / time_vec
    print(f"  einsum:       {time_einsum:.4f} ms ({einsum_speedup:.2f}x vs current)")
    print(f"  vectorized:   {time_vec:.4f} ms ({vec_speedup:.2f}x vs current)")

    print()
    print("=" * 60)
    print("Conclusion")
    print("=" * 60)
    print()

    if bmm_overhead > gather_overhead:
        print("⚠️  bmm overhead is LARGER than Gather overhead!")
        print("   → The problem is not Gather, but torch.bmm")
        print("   → Consider using einsum or vectorized matmul")
    else:
        print("✅ Gather overhead is the main bottleneck")
        print("   → This is expected for scattered memory access")

    # Verify correctness
    print()
    print("Verifying correctness...")
    with torch.no_grad():
        out_bmm = current_bmm()
        out_einsum = einsum_approach()
        out_vec = vectorized_matmul()

        diff_einsum = (out_bmm - out_einsum).abs().max().item()
        diff_vec = (out_bmm - out_vec).abs().max().item()

        print(f"  bmm vs einsum:      max diff = {diff_einsum:.2e}")
        print(f"  bmm vs vectorized:  max diff = {diff_vec:.2e}")

        if diff_einsum < 1e-5 and diff_vec < 1e-5:
            print("✅ All methods produce identical results!")
        else:
            print("⚠️  Methods produce different results!")


if __name__ == "__main__":
    main()
