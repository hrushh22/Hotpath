# Decisions

## 1. One repository for kernels and tuner
- **Options:** two repositories, or one.
- **Choice:** one. Both parts share the same timing, statistics and manifest code.
- **Would change it:** the tuner gaining users who don't want the GPU code.

## 2. Resample rounds, not single calls
- **Options:** treat each call as a sample, or each round of interleaved runs.
- **Choice:** rounds. Neighbouring calls share the same machine state, so treating them as independent gives intervals that are too narrow.
- **Would change it:** evidence that rounds are themselves strongly correlated. Then we resample blocks of rounds.

## 3. Which GPU the kernels target first (open)
- **Problem:** Triton's README lists NVIDIA support as compute capability 8.0 and up. The T4 is 7.5, so the free Kaggle GPU isn't officially supported.
- **Options:** keep the T4 if the kernels compile and pass there, move the main kernel results to the Colab L4 (8.9), or use an older Triton version on the T4.
- **How it gets decided:** `hotpath.probe` runs a kernel against PyTorch on a T4 with three setups: Kaggle's own, the newest PyTorch and Triton, and PyTorch 2.6 with Triton 3.2.
