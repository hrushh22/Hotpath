# Pre-registration

Written before any speed comparison was run. Changes after that are added at the end with a date and a reason.

## Q1: do the fused kernels beat PyTorch? (K1 and K3)

**Hardware and software:** Kaggle T4, PyTorch 2.16.0, Triton 3.9.0. The same runs are repeated on a Colab L4 and reported separately.

**Contenders:** PyTorch eager, `torch.compile` with default settings, and the Hotpath kernel. The PyTorch code is `hotpath.kernels.reference`, which follows the Qwen3 model code.

**Inputs:** the shapes Qwen3-1.7B uses. K1 has rows of 2048 values, K3 has rows of 6144. The number of rows (tokens processed together) is 1, 32, 128, 512 and 2048. fp16 on both GPUs, and bf16 on the L4 as well.

**Primary comparison:** Hotpath against `torch.compile`, fp16, 512 rows, on the T4. One for K1 and one for K3. Everything else is descriptive.

**Method:** 30 interleaved rounds in random order after warm-up, medians, and a 95% bootstrap interval over rounds. The whole measurement runs in three fresh processes with different seeds.

**Decision rule:**
- **Faster:** the whole interval is above 1.02 in all three processes.
- **Slower:** the whole interval is below 0.98 in all three processes.
- **No clear difference:** anything else.

The 2% margin is there because timing a program against itself on this GPU gave ratios between 0.9989 and 1.0042 (`results/probe/`). Smaller differences wouldn't matter in practice either.

**Expectation, stated in advance:** a clear gain over eager. Against `torch.compile` the gain may be small or absent, because it can fuse the same steps.

## Still to be written, each before its first measurement

- Q1 for K2 (4-bit weights): inputs and the existing kernel to compare with
- Q2: the kernels inside Qwen3-1.7B
- Q3 and Q4: the tuner
- Serving comparison

## Changes

- **2026-12-23, before any speed result:** the Colab L4 runs are dropped, and everything runs on Kaggle. Q1 therefore covers the T4 in fp16 only. The primary comparisons are unchanged.
