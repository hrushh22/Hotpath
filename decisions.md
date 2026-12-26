# Decisions

## 1. One repository for kernels and tuner
- **Options:** two repositories, or one.
- **Choice:** one. Both parts share the same timing, statistics and manifest code.
- **Would change it:** the tuner gaining users who don't want the GPU code.

## 2. Resample rounds, not single calls
- **Options:** treat each call as a sample, or each round of interleaved runs.
- **Choice:** rounds. Neighbouring calls share the same machine state, so treating them as independent gives intervals that are too narrow.
- **Would change it:** evidence that rounds are themselves strongly correlated. Then we resample blocks of rounds.

## 3. Kernels run on the T4 with the newest Triton
- **Problem:** Triton's README lists NVIDIA support as compute capability 8.0 and up. The T4 is 7.5, so the free Kaggle GPU isn't officially supported.
- **Options:** keep the T4 if the kernels compile and pass there, move the main kernel results to the Colab L4 (8.9), or use an older Triton version on the T4.
- **Evidence:** on a Kaggle T4, a test kernel matched PyTorch exactly in fp32, fp16 and bf16 with Triton 3.9.0 and 3.6.0. Triton 3.2.0 failed to compile bf16. Results are in `results/probe/`.
- **Choice:** the T4 with PyTorch 2.16.0 and Triton 3.9.0. It is the only GPU type, because everything runs on Kaggle.
- **Would change it:** a kernel that Triton miscompiles on the T4. Every kernel is tested there against a float64 calculation, because upstream doesn't test this GPU.

## 4. What counts as a generic llama.cpp build
- **Problem:** with `GGML_NATIVE=OFF`, llama.cpp still turns on everything up to AVX2 on x86. A build with every CPU feature off is much weaker than what people really use.
- **Options:** compare against the build with everything off, or against upstream's own portable default.
- **Choice:** upstream's default is the main baseline. The build with everything off is reported as a second reference. Decided before any measurement.
- **Would change it:** upstream changing its default.

## 5. Pick the winner and measure it on different runs
- **Problem:** the best of many noisy results looks faster than it is.
- **Choice:** the tuner searches with successive halving, then measures the winner, the other finalists and the baseline again on fresh rounds. Only the fresh rounds are reported.
- **Limit:** ties are judged pair by pair at 95%, with no correction for several comparisons.
- **Would change it:** a machine so stable that the two estimates always agree.

## 6. Q4_K_M and Q8_0 never compete on speed
- **Choice:** one search per model file, because the two give different output quality.

## 7. bitsandbytes is what K2 has to beat
- **Problem:** beating "unpack first" is easy and proves little.
- **Options:** torchao, bitsandbytes, or only our own unpacking baseline.
- **Choice:** bitsandbytes, called as a user would call it. It is widely used, also stores weights in 4 bits, and its newest version has a kernel tuned for the T4.
- **Limit:** its format keeps a scale for every 64 weights and ours for every 128, so the comparison is about speed, not model quality.
- **Would change it:** a faster open-source 4-bit kernel that supports the T4.

## 8. A fair serving workload
- **Choice:** random token ids as prompts, unique per request, with prompt caching off on both servers. Prompt and output lengths are then identical everywhere, and no server can reuse earlier work.
- **Limit:** two servers can't be interleaved on one GPU, so each runs as its own block. The blocks are repeated in the opposite order to check for drift.
- **Would change it:** a question about cache behaviour, which needs its own workload.

## 9. Placement runs read the model into memory
- **Problem:** llama.cpp maps the model file by default. On a machine with two CPUs, the mapped file stays in the memory of whichever CPU first loaded it, so pinning later runs would not move it.
- **Options:** clear the system's file cache between runs, which needs root and affects everyone on the machine, or load the model without mapping.
- **Choice:** load without mapping, for every contender in that test. The searches keep the default, because that is what users get.
- **Would change it:** llama.cpp placing a mapped model on purpose.

## 10. K2 unpacks to memory when there are many rows
- **Problem:** the kernel that multiplied many rows directly by 4-bit weights was about 70 times slower than the fp16 matrix on the T4 (`results/kernels/tuning_t4.json`). Triton 3.9 only uses tensor cores from compute capability 8.0, and the T4 is 7.5.
- **Options:** write the multiply in CUDA C++, publish K2 as it was, or unpack in one pass and let PyTorch's library multiply.
- **Choice:** unpack in one pass. The library already uses the T4's tensor cores, and with many rows the unpacking is shared by all of them. The slow path stays in the code, tested, for the comparison.
- **Limit:** it needs memory for one unpacked matrix during each call.
- **Would change it:** a GPU of compute capability 8.0 or newer, where Triton does use tensor cores.
