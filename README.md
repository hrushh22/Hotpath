# Hotpath

Make LLM inference faster on hardware anyone can get for free, and prove each gain with measurements.

- **Kernels:** fused GPU kernels written in Triton, tested against PyTorch and explained with profiler evidence.
- **Tuner:** a command-line tool that finds the fastest llama.cpp build and settings for a machine, with a confidence interval.

**Status:** early build. The tuner and serving benchmark are written but have not run on real hardware yet, and there are no speed results. The full plan is in [plan.md](plan.md).

## Quickstart

```bash
make setup
make check
```

`make probe` runs the feasibility check on a free Kaggle T4. It needs a Kaggle account and `KAGGLE_API_TOKEN`.

## How results are measured

Contenders run interleaved in random order, after warm-up. Speedups are ratios of medians with a 95% bootstrap confidence interval over rounds. Every result is saved with a manifest of the hardware, driver, versions and commit.

## License

MIT. Third-party software is listed in [THIRD_PARTY.md](THIRD_PARTY.md).
