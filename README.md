# Hotpath

Make LLM inference faster on hardware anyone can get for free, and prove each gain with measurements.

**[Open the interactive demo](https://hrushh22.github.io/Hotpath/)**

![The demo: data moved by PyTorch and by one Hotpath kernel, then weights being packed into 4 bits](docs/demo.gif)

A GPU spends much of its time moving numbers in and out of memory. Hotpath attacks that from two sides:

- **Kernels:** three GPU programs written in Triton that do several steps in one trip through memory.
- **Tuner:** a command-line tool that builds llama.cpp in several ways and finds the fastest build and settings for a machine.

It also compares two ways to serve the same model, llama.cpp server and vLLM.

## Results

<!-- results: written by `python -m hotpath.publish readme` -->

| Comparison | Result | Speedup in each run [widest 95% interval] |
|---|---|---|
| Best llama.cpp setup against the default, Qwen3-1.7B-Q4_K_M.gguf on AMD EPYC 7B12, session 1 (same build, so the settings alone) | **faster** | 1.18x [1.17, 1.18] |
| Quick search against full search, Qwen3-1.7B-Q4_K_M.gguf on AMD EPYC 7B12, session 1 | **near-best** | full search's pick is 1.00x [0.99, 1.01] |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q8_0.gguf on AMD EPYC 7B12, session 1 (same build, so the settings alone) | **faster** | 1.17x [1.17, 1.18] |
| Quick search against full search, Qwen3-1.7B-Q8_0.gguf on AMD EPYC 7B12, session 1 | **near-best** | full search's pick is 0.99x [0.99, 1.00] |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q4_K_M.gguf on Intel(R) Xeon(R) CPU @ 2.20GHz, session 2 (same build, so the settings alone) | **faster** | 1.18x [1.18, 1.18] |
| Quick search against full search, Qwen3-1.7B-Q4_K_M.gguf on Intel(R) Xeon(R) CPU @ 2.20GHz, session 2 | **near-best** | both picked the same setup |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q8_0.gguf on Intel(R) Xeon(R) CPU @ 2.20GHz, session 2 (same build, so the settings alone) | **faster** | 1.18x [1.18, 1.19] |
| Quick search against full search, Qwen3-1.7B-Q8_0.gguf on Intel(R) Xeon(R) CPU @ 2.20GHz, session 2 | **near-best** | both picked the same setup |

Above 1x means faster. A result only counts as a difference beyond 2%, in every run.

Not measured yet: kernel speed, speed inside Qwen3-1.7B, serving comparison.

<!-- end of results -->

Losses are listed like wins. The comparisons and the rules for calling something faster were [written down first](evals/preregistration.md).

## The kernels

| Kernel | What it does | Compared with |
|---|---|---|
| K1 | Adds the residual and applies RMSNorm in one pass | `torch.compile`, PyTorch |
| K2 | Multiplies by 4-bit weights without unpacking them to memory | bitsandbytes, fp16 weights, unpacking first |
| K3 | Applies the SwiGLU gate in one pass | `torch.compile`, PyTorch |

The [code](src/hotpath/kernels) is tested on the GPU against a float64 calculation, over odd sizes, strides and number formats.

## Tune llama.cpp on your machine

```bash
make setup
uv run hotpath detect                             # what this machine has
uv run hotpath build                              # compile llama.cpp in every way that runs here
uv run hotpath recommend --model model.gguf       # search, then measure the winner again on fresh runs
```

You need git, CMake and a C++ compiler. The result names the winner, its speedup over the default build with a 95% interval, and every setup that is statistically tied with it.

On two different Kaggle CPUs (AMD EPYC 7B12 and Intel Xeon 2.20 GHz), with a 4-bit and an 8-bit Qwen3-1.7B:

- **Threads mattered, the build didn't.** The best setup was 1.17x to 1.18x faster than the defaults. The gain came from using all 4 logical cores instead of the 2 physical ones.
- **Compiling for the exact CPU (`native`) never won.** With the best settings for each, it took 0% to 5% longer than the default AVX2 build. Neither CPU has AVX-512, where the build might matter more.
- **A build without modern CPU features is very slow.** With every feature off, the 4-bit model took 17 to 22 times as long, and the 8-bit model about 4 times.
- **The quick search took about 37% of the full search's time** and its picks were as good.

## How it is measured

- Contenders take turns in random order, after warm-up. A speedup is a ratio of medians with a 95% bootstrap interval.
- "Faster" means more than 2% faster in every separate run.
- Timing the same code against itself on the T4 gave 1 false alarm in 40, about what a 95% interval should give.
- A speedup inside the model only counts if the model's output is unchanged.
- Every result file records the hardware, driver, versions and commit. CI fails if the table above doesn't match those files.

Everything ran on free Kaggle machines, so the kernel results cover one GPU type, the T4.

## What failed

- **Triton 3.2 can't compile bf16 on the T4.** That is the last series that listed support for this generation. Versions 3.6 and 3.9 work, although the T4 isn't on their list ([decision 3](decisions.md)).
- **Kaggle refused a job and the script kept waiting for it.** Kaggle's command line reports success even when the weekly GPU quota is used up. The runner now reads the message and stops.
- **The tuner first compared itself with too weak a build.** With every CPU feature off, almost anything looks fast. The baseline is now llama.cpp's own portable default ([decision 4](decisions.md)).

## Reproduce it

```bash
make check                                            # lint, types, tests, README numbers
make site                                             # the demo at http://localhost:8000
uv run --group kaggle python scripts/kaggle_job.py kernel-speed --wait
```

The last command needs a Kaggle account and `KAGGLE_API_TOKEN`. The other jobs are `kernel-tests`, `model-speed`, `tuner-gpu` and `serving`.

More: [plan](plan.md), [decisions](decisions.md), [pre-registration](evals/preregistration.md), [third-party software](THIRD_PARTY.md).

## License

MIT
