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
| K1 (residual add and RMSNorm in one kernel) against `torch.compile` | **no clear difference** | 0.99x, 1.03x, 1.00x [0.96, 1.06] |
| K3 (SwiGLU gate in one kernel) against `torch.compile` | **no clear difference** | 1.01x, 1.01x, 1.01x [1.00, 1.01] |
| K2 (multiply by 4-bit weights) against bitsandbytes | **faster** | 1.51x, 1.58x, 1.61x [1.50, 1.75] |
| Qwen3-1.7B writing text with K1 and K3, against the original | **no clear difference** | 0.98x, 0.98x, 0.98x [0.96, 0.99] |
| Qwen3-1.7B writing text with all three kernels, against the original | **slower** | 0.90x, 0.89x, 0.89x [0.88, 0.91] |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q4_K_M on AMD EPYC 7B12 (same build, so the settings alone) | **faster** | 1.18x [1.17, 1.18] |
| Quick search against full search, Qwen3-1.7B-Q4_K_M on AMD EPYC 7B12 | **near-best** | full search's pick is 1.00x [0.99, 1.01] |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q8_0 on AMD EPYC 7B12 (same build, so the settings alone) | **faster** | 1.17x [1.17, 1.18] |
| Quick search against full search, Qwen3-1.7B-Q8_0 on AMD EPYC 7B12 | **near-best** | full search's pick is 0.99x [0.99, 1.00] |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q4_K_M on Intel Xeon 2.20 GHz (same build, so the settings alone) | **faster** | 1.18x [1.18, 1.18] |
| Quick search against full search, Qwen3-1.7B-Q4_K_M on Intel Xeon 2.20 GHz | **near-best** | both searches picked the same setup |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q8_0 on Intel Xeon 2.20 GHz (same build, so the settings alone) | **faster** | 1.18x [1.18, 1.19] |
| Quick search against full search, Qwen3-1.7B-Q8_0 on Intel Xeon 2.20 GHz | **near-best** | both searches picked the same setup |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q4_K_M on Tesla T4 | **no clear difference** | 1.01x [1.01, 1.01] |
| Quick search against full search, Qwen3-1.7B-Q4_K_M on Tesla T4 | **near-best** | both searches picked the same setup |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q8_0 on Tesla T4 | **no clear difference** | 1.01x [1.01, 1.02] |
| Quick search against full search, Qwen3-1.7B-Q8_0 on Tesla T4 | **near-best** | both searches picked the same setup |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q4_K_M on Intel Xeon Gold 6142 2.60 GHz (same build, so the settings alone) | **faster** | 1.17x, 1.15x [1.14, 1.18] |
| Quick search against full search, Qwen3-1.7B-Q4_K_M on Intel Xeon Gold 6142 2.60 GHz | **near-best** | both searches picked the same setup |
| Best llama.cpp setup against the default, Qwen3-1.7B-Q8_0 on Intel Xeon Gold 6142 2.60 GHz (same build, so the settings alone) | **faster** | 1.24x, 1.07x [1.06, 1.25] |
| Quick search against full search, Qwen3-1.7B-Q8_0 on Intel Xeon Gold 6142 2.60 GHz | **near-best** | both searches picked the same setup |
| Best llama.cpp setup against the default, Qwen3-8B-Q4_K_M on Intel Xeon Gold 6142 2.60 GHz | **faster** | 1.24x [1.24, 1.25] |
| Best llama.cpp setup against the default, Qwen3-8B-Q8_0 on Intel Xeon Gold 6142 2.60 GHz | **faster** | 1.08x [1.07, 1.08] |
| vLLM against llama.cpp server, fp16, 16 requests at a time | **slower** | 0.83x, 0.84x [0.83, 0.85] |
| One CPU against both, Qwen3-1.7B-Q4_K_M on Intel Xeon Gold 6142 2.60 GHz | **faster** | 1.17x [1.16, 1.18] |
| One CPU against both, Qwen3-1.7B-Q8_0 on Intel Xeon Gold 6142 2.60 GHz | **faster** | 1.40x [1.39, 1.41] |
| One CPU against both, Qwen3-8B-Q4_K_M on Intel Xeon Gold 6142 2.60 GHz | **no clear difference** | 1.03x [1.01, 1.04] |
| One CPU against both, Qwen3-8B-Q8_0 on Intel Xeon Gold 6142 2.60 GHz | **faster** | 1.13x [1.12, 1.18] |
| llama.cpp server on a CPU, tuned for one request against its defaults, 16 requests at a time | **no clear difference** | 0.96x, 0.98x [0.93, 1.00] |

Above 1x means faster. A result only counts as a difference beyond 2%, in every run.

<!-- end of results -->

Losses are listed like wins. The comparisons and the rules for calling something faster were [written down first](evals/preregistration.md).

## The kernels

| Kernel | What it does | Compared with |
|---|---|---|
| K1 | Adds the residual and applies RMSNorm in one pass | `torch.compile`, PyTorch |
| K2 | Multiplies by 4-bit weights. A single row skips unpacking them to memory; many rows unpack them in one pass | bitsandbytes, fp16 weights, unpacking first |
| K3 | Applies the SwiGLU gate in one pass | `torch.compile`, PyTorch |

The [code](src/hotpath/kernels) is tested on the GPU against a float64 calculation, over odd sizes, strides and number formats.

### Why K2 wins alone and loses inside the model

K2 multiplies one row 1.5x to 1.6x as fast as bitsandbytes, yet Qwen3-1.7B writes text about 10% slower with all three kernels. We profiled it on the T4 ([raw data](results/kernels/bottleneck_t4.json)):

| Version | Time per token | Until the last launch | GPU busy | GPU operations | GPU clock |
|---|---|---|---|---|---|
| Original | 35.3 ms | 35.4 ms | 22.5 ms | 1,589 | 1515 MHz |
| K1 and K3 | 36.4 ms | 36.3 ms | 21.8 ms | 1,337 | 1515 MHz |
| All three, 4-bit weights | 40.0 ms | 39.7 ms | 21.3 ms | 1,337 | 1125 MHz |

- **Python sets the pace.** Starting the GPU operations takes as long as the whole step, so the GPU waits and a faster kernel can't show.
- **K2 costs more to start:** 42 µs against 21 µs for PyTorch's multiply. With 196 multiplies per token that predicts 4.0 ms more. Adding K2 to the other two kernels cost 3.7 ms.
- **The GPU slows itself down.** With 4-bit weights it ran at 1125 MHz instead of 1515 MHz, which hides part of what K2 saves.
- **Not explained:** K1 is cheaper to start than the steps it replaces, so K1 and K3 should have saved about 0.7 ms. They cost 1.0 ms.

So on this GPU, for one user and a model this size, starting fewer operations from Python matters more than faster kernels. Runtimes such as llama.cpp avoid that cost by not using Python for each step.

Prompt reading is different: with 512 tokens at once each operation is larger, and K1 and K3 made it 1.05x as fast.

## Tune llama.cpp on your machine

```bash
make setup
uv run hotpath detect                             # what this machine has
uv run hotpath build                              # compile llama.cpp in every way that runs here
uv run hotpath recommend --model model.gguf       # search, then measure the winner again on fresh runs
```

You need git, CMake and a C++ compiler. The result names the winner, its speedup over the default build with a 95% interval, and every setup that is statistically tied with it.

### On CPUs

The search ran on three CPUs with a 4-bit and an 8-bit Qwen3-1.7B: two small Kaggle machines (AMD EPYC 7B12 and Intel Xeon 2.20 GHz, 4 threads each) and a server with two Intel Xeon Gold 6142 CPUs (64 threads, with AVX-512). The server also ran the larger Qwen3-8B, once.

- **Threads mattered most.** For the 1.7B model every winner used llama.cpp's default AVX2 build, so all of the gain came from the number of threads.
- **No thread count is right everywhere.** The small machines were fastest with every thread. The server wanted all 64 for three of its four model files, but only 16 for the 8-bit 1.7B model.
- **Compiling for the exact CPU (`native`) paid off only with the larger model.** On the 4-bit 8B model it was 1.06x as fast as the default build with the same settings, out of 1.24x in total. On the 8-bit 8B model the build's share was under 2%, too small to count. On the 1.7B model `native` took 0% to 5% longer.
- **AVX-512 is a trade.** On the 1.7B model, with 16 or 32 threads, it read prompts up to 1.22x as fast but took up to 9% longer to write. So it helps most when reading takes a large share of the time.
- **On the two-CPU server, one CPU often beat both.** 16 threads kept on one CPU were 1.13x to 1.40x as fast as 32 threads left to the system for three of four model files, with no clear difference for the fourth. Writing gets faster when the threads and the model share one CPU's memory. Reading the 8B prompt still went faster with both. The tuner doesn't search over this yet.
- **Settings tuned for one request don't help a busy server.** With 16 requests at a time, llama.cpp server on that machine reached 0.96x and 0.98x of its default throughput with the tuner's pick, which isn't a clear difference. With one request at a time it was about 4% faster. Tune for the load you expect.
- **A build without modern CPU features is very slow.** With every feature off, the 4-bit model took 7 to 22 times as long and the 8-bit model 2 to 4 times.
- **On the CPUs, the quick search took 30% to 37% of the full search's time** and its picks were as good.
- **One gain isn't stable.** For the 8-bit model on the server, the best setup took about the same time in both runs, but the defaults didn't. So the speedup was 1.24x in one run and 1.07x in the other. Runs kept on one CPU barely varied, so where the system puts threads and memory is a likely cause, but we didn't test that directly.

### On a GPU

On the T4 the defaults were already good. The tuner's pick was about 1% faster, which is too small to count.

- **Building for one GPU type only saves build time.** `cuda-this-gpu` ran at the same speed as the default CUDA build, but compiled in 35 minutes instead of 158 on Kaggle's 4 threads.
- **Leave flash attention on.** Turning it off took 13% to 15% longer at the default micro-batch. llama.cpp's "auto" already turns it on.
- **The quick search picked the same setup as the full one,** in 60% of the time for the 4-bit model and 38% for the 8-bit model.

## Two servers: llama.cpp and vLLM

Both served Qwen3-1.7B on one T4, with 512 prompt tokens and 128 output tokens per request. Output tokens per second, from the two passes ([raw data](results/serving)):

| Requests at a time | llama.cpp, fp16 | vLLM, fp16 | llama.cpp, 4-bit | vLLM, 4-bit |
|---|---|---|---|---|
| 1 | 60, 60 | 54, 54 | 110, 110 | 36, 36 |
| 4 | 174, 173 | 148, 148 | 214, 214 | 57, 57 |
| 16 | 336, 332 | 279, 279 | 366, 359 | 77, 77 |

- **vLLM was slower on this GPU.** We expected it to win with 16 requests at a time, but it reached 0.83x and 0.84x of llama.cpp's throughput.
- **A likely reason is the GPU's age.** FlashAttention 2 needs a newer GPU than the T4, so vLLM used its Triton attention code instead. K2 showed that Triton doesn't use the T4's matrix units. We didn't test this cause directly, and a newer GPU could reverse the result.
- **4-bit weights made vLLM slower than its own fp16,** at every load. It used bitsandbytes and llama.cpp used Q4_K_M, so the 4-bit columns compare formats as well as servers.

No request failed. Both servers kept their default scheduling, and vLLM's compiler was on. When 16 requests arrived together, some waited briefly for vLLM to read their prompts. Its cache never came close to full. We didn't tune either server for this load. TensorRT-LLM was in the plan as an optional third server, but we didn't try it.

## How it is measured

- Contenders take turns in random order, after warm-up. A speedup is a ratio of medians with a 95% bootstrap interval.
- "Faster" means more than 2% faster in every separate run.
- Timing the same code against itself on the T4 gave 1 false alarm in 40, about what a 95% interval should give.
- A speedup inside the model only counts if the model's output is unchanged.
- Every result file records the hardware, driver, versions and commit. CI fails if the table above doesn't match those files.

The GPU work and two of the CPUs are free Kaggle machines, so the kernel results cover one GPU type, the T4. The large CPU server was borrowed.

## What failed

- **K2's first path for many rows was about 70 times slower than fp16 weights.** Triton 3.9 doesn't use the T4's matrix units (tensor cores), but PyTorch's library does. K2 now unpacks the weights in one pass and lets PyTorch multiply ([decision 10](decisions.md)). It still loses to bitsandbytes at 32 rows.
- **K2 didn't make the model faster.** The reason is above.
- **Nsight Compute isn't allowed on Kaggle's GPUs,** so there are no hardware counters. We used PyTorch's profiler and our own timings.
- **Our first two profiles were wrong.** The profiler slowed down a timing that ran after it, and the GPU changed its clock between versions. The final one times first, profiles last and records the clock.
- **Triton 3.2 can't compile bf16 on the T4.** That is the last series that listed support for this generation. Versions 3.6 and 3.9 work, although the T4 isn't on their list ([decision 3](decisions.md)).
- **Kaggle refused a job and the script kept waiting for it.** Kaggle's command line reports success even when the weekly GPU quota is used up. The runner now reads the message and stops.
- **The tuner first compared itself with too weak a build.** With every CPU feature off, almost anything looks fast. The baseline is now llama.cpp's own portable default ([decision 4](decisions.md)).
- **We expected vLLM to win under load, and it lost.** The numbers are above.
- **Two predictions about the CPU server were off.** We expected 64 threads to be no better than 32, but 64 won for three of four model files. We also expected AVX-512 to help. The build with only AVX-512 added never won, although `native`, which includes it, won on the 8B model.

## Reproduce it

```bash
make check                                            # lint, types, tests, README numbers
make site                                             # the demo at http://localhost:8000
uv run --group kaggle python scripts/kaggle_job.py kernel-speed --wait
```

On a large Linux server, `HOTPATH_COMMIT=$(git rev-parse HEAD) python3 scripts/cpu_server.py FOLDER` runs the CPU experiments and keeps everything it creates in that folder.

The Kaggle command needs an account and `KAGGLE_API_TOKEN`. The other jobs are `kernel-tests`, `kernel-tuning`, `model-speed`, `bottleneck`, `tuner-gpu` and `serving`.

More: [plan](plan.md), [decisions](decisions.md), [pre-registration](evals/preregistration.md), [third-party software](THIRD_PARTY.md).

## License

MIT
