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

## Q2: does the gain survive inside a real model?

**Model:** Qwen3-1.7B at a fixed revision, fp16, on a Kaggle T4, through the transformers library.

**Variants:** the original model, the same model with K1 and K3 in every layer ("fused"), and the model with 4-bit weights through K2 plus K1 and K3 ("w4").

**Workloads:** reading a prompt of 512 tokens, and generating 32 tokens one by one after 128 tokens of context. Every variant is fed the same tokens.

**Primary comparisons:** generation speed, fused against original, and w4 against original. Prompt reading is descriptive.

**Method and decision rule:** as in Q1, with 30 rounds in each of three fresh processes.

**Output check:** a speedup only counts if the output is unchanged. Over the text, the most likely next token must agree at 99% of positions and the mean KL divergence must be below 0.001. The fused model is compared with the original. The w4 model is compared with the same 4-bit weights unpacked to fp16, because rounding the weights changes the answers whatever kernel is used. How much the rounding itself changes the answers is reported separately.

**Expectation, stated in advance:** a small gain at most for fused, because matrix multiplies and Python overhead take most of the time. w4 has more room while generating.

## Q1 for K2: does multiplying by 4-bit weights directly pay off?

**Hardware and software:** as in Q1, plus bitsandbytes 0.51.0.

**Contenders:**
- **Hotpath:** K2 with 4-bit weights and one fp16 scale for every 128 weights. One row uses the "row" path and more rows use the "expand" path (see Changes, 2026-12-25).
- **bitsandbytes:** `Linear4bit` with `fp4` weights and its default settings, called the way a user would call it. It stores one fp32 scale for every 64 weights, so it reads about 9% more bytes per weight (0.5625 against 0.516).
- **fp16:** the same matrix, not quantized, through `torch.nn.functional.linear`.
- **Unpack:** K2's weights turned back into an fp16 matrix on every call, then multiplied.

**Inputs:** the 2048 to 6144 layer of Qwen3-1.7B, fp16, with 1, 32, 128 and 512 rows.

**Primary comparison:** Hotpath against bitsandbytes with one row, which is what happens for every generated token. Everything else is descriptive.

**Block sizes** are chosen before this benchmark, on a 1024 to 3072 matrix that isn't part of it (`results/kernels/tuning_t4.json` and `tuning_expand_t4.json`).

**Method and decision rule:** as in Q1.

**Expectation, stated in advance:** clearly faster than unpacking first, and faster than fp16 for one row, because a quarter of the bytes are read. Against bitsandbytes the result is open: its newest version has a kernel tuned for the T4. With many rows, Hotpath may well lose.

**Limit:** the two 4-bit formats round weights differently. This compares speed, not model quality.

## Q3 and Q4 on the T4: the tuner

**Machine:** Kaggle T4 session, one GPU, llama.cpp at the pinned commit.

**Baseline:** the `cuda-all` build with llama.cpp's default settings (batch 2048, micro-batch 512, flash attention "auto", every layer on the GPU).

**Search space, per model file:** 16 setups. Two builds (`cuda-all` and `cuda-this-gpu`), micro-batch 256, 512, 1024 and 2048, and flash attention on and off. Batch 2048, 2 CPU threads and every layer on the GPU stay fixed.

**Models:** Qwen3-1.7B in Q4_K_M and Q8_0, each searched separately.

**Workload:** 2048 prompt tokens and 128 generated tokens. The score is the time for both.

**Q3, primary comparison:** the quick search's pick against the baseline, on 20 fresh rounds after the search. **Faster** if the whole 95% interval is above 1.02, **slower** if it is below 0.98, otherwise **no clear difference**. One result per model file. The same settings on the baseline build are reported too, because that separates the build from the settings.

**Q4, primary comparison:** the quick search (successive halving) against a full search with 10 rounds of every setup, both measured again on the fresh rounds. The quick search is **near-best** if the whole interval for "full search's pick over quick search's pick" is below 1.05. The time both searches took is reported.

**Expectation, stated in advance:** little or no gain from building for one GPU type, because llama.cpp already compiles code for each generation. A larger micro-batch may help with long prompts.

## Serving: llama.cpp server against vLLM

**Hardware and software:** one Kaggle T4, llama.cpp at the pinned commit built for this GPU, vLLM 0.35.0.

**Workload:** 512 random prompt tokens and 128 output tokens per request, greedy, no prompt caching. 1, 4 and 16 requests at a time, 10 rounds of each in random order.

**Weights:** fp16 on both servers, and each server's own 4-bit format (GGUF Q4_K_M, and bitsandbytes in vLLM).

**Order:** each server and format runs twice. The second pass runs in the opposite order, to expose drift.

**Primary comparison:** output tokens per second at fp16 with 16 requests at a time, vLLM over llama.cpp. A server is **faster** only if the whole 95% interval is beyond the 2% margin in both passes. Otherwise there is **no clear difference**. Everything else is descriptive, including every 4-bit result, because there the weight format differs as well as the server.

**Failures:** a request that fails counts as failed and adds no tokens. A server that can't run on the T4 is reported as that, with its error.

**Expectation, stated in advance:** vLLM ahead with 16 requests at a time, and little difference or llama.cpp ahead with one.

## Q3 and Q4 on a CPU: the tuner

**Machines:** two separate Kaggle CPU sessions with 4 logical cores. Kaggle decides which CPU each one gets. Both are reported, whether or not the CPUs differ, and their samples are never pooled.

**Trial run:** one session measured each setup once (`results/tuner/smoke_kaggle_cpu.json`). Builds without AVX took up to 178 seconds a run, against about 10 for the AVX2 build. They are left out of the search because of that. The trial's samples are not reused.

**Baseline:** the `avx2` build, llama.cpp's own portable default, with its default settings (batch 2048, micro-batch 512, one thread per physical core, flash attention "auto").

**Search space, per model file:** the builds `avx2`, `avx512`, `avx512vnni`, `amx` and `native`, as far as the CPU supports them. For each: micro-batch 128 and 512, one thread per physical or per logical core, and flash attention on and off.

**Models:** Qwen3-1.7B in Q4_K_M and Q8_0, each searched separately.

**Workload:** 256 prompt tokens and 64 generated tokens. The score is the time for both.

**Primary comparisons and decision rules:** the same as on the T4, for Q3 and for Q4.

**Second reference, descriptive:** the builds `portable` (every CPU feature off), `sse42` and `avx` against `avx2`, all with 2 threads and otherwise default settings, 64 prompt tokens, 16 generated tokens and 10 interleaved rounds.

**Expectation, stated in advance, after seeing the trial:** on a CPU without AVX-512, `native` and `avx2` should be close, and most of the gain should come from the number of threads. With AVX-512 the build itself may matter more.

## Q3 and Q4 on a larger CPU server

**Machine:** a borrowed server with two Intel Xeon Gold 6142 CPUs: 32 cores, 64 threads, AVX-512 without VNNI, no GPU.

**Search:** as on the Kaggle CPUs, with 16, 32 and 64 threads. That makes 36 setups per model file. The baseline is again the `avx2` build with default settings, so 32 threads. The whole search runs twice with different seeds. The runs are reported separately and their samples are never pooled.

**Primary comparisons and decision rules:** as before, for Q3 and for Q4. A gain counts for this machine only if both runs agree.

**Second reference, descriptive:** as before, with 32 threads.

**Larger model:** Qwen3-8B in Q4_K_M and Q8_0, official files, the same 36 setups, quick search only. It answers Q3 for that model and says nothing about Q4.

**One CPU or both:** the `avx2` build with default settings, 16 and 32 threads, all four model files, 10 interleaved rounds. Threads and memory are either left to the operating system, kept on one CPU, or have their memory spread over both. The model is read into memory for every run, because a mapped file stays where an earlier run put it. Primary comparison, per model file: 16 threads kept on one CPU against 32 threads left to the operating system, with the same 2% margin. The rest is descriptive.

**Several requests at once:** llama.cpp server with Qwen3-1.7B Q4_K_M, 256 random prompt tokens and 64 output tokens per request, 1, 4 and 16 requests at a time, 10 rounds. The default server (`avx2` build, no tuning flags) is compared with the first search's pick (its build, threads, micro-batch and flash attention). Each runs twice, the second time in the opposite order. Primary comparison: output tokens per second with 16 requests at a time. A difference counts only if the whole interval is beyond the 2% margin in both passes.

**Limit:** in the searches the model file is mapped, as llama.cpp does by default, so which CPU's memory holds it is left to chance. The placement test shows how much that can matter.

**Expectation, stated in advance:** AVX-512 helps with reading the prompt and does little for writing, which is limited by memory speed. 64 threads are no better than 32. For the small model, one CPU may be as fast as two. Settings tuned for one request may not be the best for 16.

## Changes

- **2026-12-23, before any speed result:** the Colab L4 runs are dropped, and everything runs on Kaggle. Q1 therefore covers the T4 in fp16 only. The primary comparisons are unchanged.
- **2026-12-24, before any speed result:** added the plans for K2, for the tuner on the T4, and for serving.
- **2026-12-24, before the CPU search:** added its plan, after the trial run described there.
- **2026-12-24, before any run on it:** added the plan for the larger CPU server.
- **2026-12-25, after K2's block-size run and before any speed benchmark:** K2 no longer uses its "block" path for many rows. With 256 rows its best block size took 4.79 ms, against 0.07 ms for the fp16 matrix, because Triton 3.9 does not use tensor cores on the T4. Many rows now use "expand": one pass unpacks the weights into a temporary matrix, and PyTorch multiplies by it. The primary comparison, one row, is unchanged.
- **2026-12-25, after the kernel and full-model speed results:** added a profiling run (`hotpath.kernels.bottleneck`) to explain why K2's gain disappears inside the model. It is descriptive and changes no verdict.
