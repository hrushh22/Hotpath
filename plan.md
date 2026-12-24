# Hotpath: plan

**Status:** approved 2026-12-23. M0 in progress.
**Owner:** Hrushik Mehta

Hotpath makes LLM inference faster on hardware anyone can get for free, and proves each gain with measurements. It has two parts:

1. **Kernels.** Custom GPU kernels written in Triton, tested against PyTorch and explained with profiler evidence.
2. **Tuner.** A command-line tool that detects the machine, builds llama.cpp in several ways, and recommends the fastest build and settings with a confidence interval.

## 1. Questions this project answers

These are fixed before any final measurement, in `evals/preregistration.md`.

| # | Question | Primary measurement |
|---|---|---|
| Q1 | Do the fused kernels beat PyTorch eager and `torch.compile`? | Median time ratio per kernel on a T4, at input sizes fixed in advance |
| Q2 | Does a kernel speedup survive inside a real model? | Tokens/s with and without the kernel in Qwen3-1.7B |
| Q3 | How much speed does a generic llama.cpp build lose? | Tokens/s, tuned build vs llama.cpp's own portable default, on each machine. A build with every CPU feature off is a second, weaker reference. |
| Q4 | Does the tuner find a near-best setup without trying everything? | Gap to the best setup from a full search, and time spent |

A kernel that loses to `torch.compile` is reported as a loss, with the reason.

## 2. Scope

### Part 1: kernels

| Kernel | What it does | Why it is here |
|---|---|---|
| K1 | RMSNorm fused with the residual add | Small and limited by memory speed. Shows what fusion saves. |
| K2 | 4-bit weight unpacking fused with matrix multiply (W4A16) | The hard one. Limited by both memory and compute, and used in real quantized serving. |
| K3 | SwiGLU gate: activation and multiply in one pass | Common in current LLMs. Tests whether fusion still helps next to large matrix multiplies. |

Each kernel gets:
- **Correctness tests** against a plain PyTorch reference, over shapes, strides, odd sizes and data types, with the tolerance written down and justified.
- **Benchmarks** against PyTorch eager and `torch.compile`. K2 is also compared with an existing open-source 4-bit kernel.
- **A roofline-style plot**: achieved memory bandwidth against the peak measured on the same GPU, not the datasheet number.
- **A profiler explanation** of the bottleneck and of how many kernel launches were saved.

### Part 2: tuner

`hotpath detect` → `hotpath build` → `hotpath bench` → `hotpath recommend`

- **Detect:** CPU instruction sets, cores, memory, GPU model and driver.
- **Build:** a pinned llama.cpp commit in several variants: portable, one instruction set at a time, native, CUDA for all GPUs, and CUDA for this GPU only.
- **Bench:** `llama-bench` for prompt processing and generation, across Q4_K_M and Q8_0, batch sizes, thread counts and flash attention on/off.
- **Recommend:** a search that drops weak setups early, then reports the winner, its confidence interval, and any setups that are statistically tied with it.

**How it differs from existing tools.** `llama-optimus`, `llama-dyno` and `llama-parameter-scout` already tune settings at run time. Hotpath also tunes how llama.cpp is compiled, and reports uncertainty instead of a single best number. M0 checks these tools hands-on before the README makes that claim.

### Part 3: serving comparison

The same model on llama.cpp server and vLLM, at 1, 4 and 16 concurrent requests: throughput, and p50 and p95 latency. TensorRT-LLM is added if it runs on the free GPU. Otherwise the report says why it doesn't.

The two servers use different quantization formats, so the report compares each at its own format and at fp16, and never presents the gap as purely a server difference.

Qwen publishes no 4-bit or fp16 GGUF files for Qwen3-1.7B. They are made from the official weights with llama.cpp's own tools, and vLLM quantizes the same weights with bitsandbytes when it loads them.

### Part 4: one upstream pull request

One useful fix, test or benchmark for llama.cpp, vLLM, SGLang, torchao or Triton. It should come from a real problem found while building Hotpath. It follows that project's contribution rules in full, including its disclosure rules. Merging depends on the maintainers, so the goal is "opened and responsive", not "merged".

### Out of scope

- Training or fine-tuning models.
- Multi-GPU inference.
- Any code, data or results from university lab projects. Hotpath is an independent project with its own code and measurements.

## 3. Hardware and free resources

| Resource | Used for | Limit to plan around |
|---|---|---|
| Kaggle, T4 GPU | Main GPU results, kernels, CUDA builds, serving | About 30 GPU hours a week. The account page has the exact figure. |
| Google Colab, L4 GPU | Second GPU, and bf16 results | 100 compute units a month on the existing student plan. Needs an open browser tab. |
| Kaggle CPU sessions | x86 builds and CPU benchmarks | The CPU model can change between sessions, so it is recorded each time. |
| GitHub Actions | Tests, lint and build checks | Shared machines: never used for published speed numbers. |
| Apple M4 Mac | Optional ARM CPU results | Only when no other job is running. |
| GitHub Pages | Results site | Static files only. |

Software: PyTorch, Triton, llama.cpp, vLLM and Qwen3 models (Apache-2.0). Every version and model revision is pinned. Licenses are recorded in `THIRD_PARTY.md`.

Four facts that shape the design, checked on 2026-12-23:
- **Triton doesn't officially support the T4.** Its README lists compute capability 8.0 and up, and the T4 is 7.5. M0 tests whether kernels still compile and pass there. If not, the kernel results move to the L4 and the T4 is kept for llama.cpp and serving.
- **vLLM and the newest PyTorch don't mix.** vLLM 0.35.0 requires PyTorch 2.14.0, while PyTorch 2.16.0 uses Triton 3.9. Kernels and serving get separate environments.
- **The T4 has no native bf16 support.** fp16 is the main data type there, and bf16 is measured on the L4.
- **NVIDIA's own pages conflict on Nsight Compute support**, and free cloud machines may block GPU counters. M0 tests this first.

## 4. How we measure

- Warm up, then repeat. GPU timings wait for the GPU to finish before the clock stops.
- Setups run in random order, interleaved, so heat and noisy neighbours don't favour one of them.
- Report median, spread and a 95% bootstrap confidence interval. The unit is the run, not the single token.
- Results from different sessions are never pooled without a check that they agree.
- Every run saves a manifest: hardware, driver, versions, commit, exact command and seed.
- Every number in the README is generated from a file in `results/`. CI fails if they disagree.
- Speed is only reported when the output is right: kernels pass their tolerance tests, and model output is compared before and after the swap.

## 5. Milestones

| # | Work | Done when |
|---|---|---|
| M0 | Repo, CI, pinned environments, and a feasibility check on Kaggle and Colab | A trivial Triton kernel runs on a T4. We know which profilers and which TensorRT path work. Existing tuners have been tried. |
| M1 | Measurement library: timing, statistics, manifests, bandwidth probe | Timing the same code twice shows no false difference at the expected rate |
| M2 | K1 and K3 with tests, benchmarks and plots | Tests pass on T4 and L4, and results are generated by script |
| M3 | K2 with tests, benchmarks and profiler report | Same as M2, plus a written bottleneck explanation |
| M4 | Kernels inside Qwen3-1.7B | Q2 answered, with an output check |
| M5 | Tuner: detect, build, bench, recommend | One command gives a recommendation on a fresh machine |
| M6 | Full search on at least two machines | Q3 and Q4 answered |
| M7 | Serving comparison | Throughput and latency table with p50 and p95 |
| M8 | Upstream pull request | Opened, with tests, and review comments answered |
| M9 | Results site, README, demo GIF, "What failed" | Site works in a fresh browser and all checks are green |

M2 to M4 (kernels) and M5 to M6 (tuner) don't depend on each other and can run side by side. M8 starts as soon as a real upstream problem turns up.

**GPU budget:** at most 20 Kaggle GPU hours and 50 Colab compute units. Going over needs a decision first.

## 6. Demo

A static site on GitHub Pages, always on and free:
- Pick a machine and model, and see the recommended build and what the generic build costs you.
- Explore each kernel's speed across input sizes, with the bandwidth plot.
- Every chart links to its raw result file.

It shows recorded measurements and says so. It doesn't pretend to benchmark the visitor's computer.

## 7. Repository layout

```
hotpath/
├── plan.md  README.md  decisions.md  THIRD_PARTY.md
├── src/hotpath/
│   ├── kernels/     Triton kernels and PyTorch references
│   ├── measure/     timing, statistics, manifests
│   ├── tuner/       detect, build, bench, recommend
│   └── serving/     load generator and server launchers
├── tests/           CPU-only tests run in CI, GPU tests are marked
├── jobs/            Kaggle and Colab run scripts
├── evals/           pre-registration and CI gates
├── results/         small result files and manifests only
└── site/            GitHub Pages site
```

Models, builds and profiler traces stay out of git.

## 8. Risks

| Risk | What we do |
|---|---|
| `torch.compile` already fuses K1 and K3 as well as we can | Report it honestly. K2 is where a custom kernel has the best chance. |
| Triton kernels don't work on the T4 | Use the L4 as the main kernel GPU, within the Colab budget |
| K2 is slower than existing kernels | Publish the comparison and explain the gap with the profiler |
| Profilers are blocked on free GPUs | Use PyTorch's profiler and the bandwidth probe, and state what couldn't be measured |
| Free machines are noisy or change between sessions | Interleaved runs, manifests, and no pooling without a check |
| TensorRT-LLM doesn't run on a T4 | Record the attempt and compare the other two servers |
| The upstream PR is not merged | It's outside our control. The PR and the review discussion still count. |

## 9. Done means

- [ ] Q1 to Q4 are answered, whichever way the results go
- [ ] All kernels pass correctness tests on two GPU types
- [ ] Tuned vs generic results exist for at least two machines, with confidence intervals
- [ ] At least one bottleneck is explained with profiler evidence
- [ ] One upstream pull request is open
- [ ] Site is live, CI is green, and README numbers match `results/`
- [ ] `decisions.md`, `THIRD_PARTY.md` and "What failed" are written

## References

- [Triton](https://github.com/triton-lang/triton)
- [llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) and [contribution rules](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- [vLLM contribution guide](https://docs.vllm.ai/en/latest/contributing/)
- [Nsight Compute GPU support](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/gpu-support.html)
- [llama-optimus](https://pypi.org/project/llama-optimus), [llama-dyno](https://pypi.org/project/llama-dyno/), [llama-parameter-scout](https://pypi.org/project/llama-parameter-scout/)
