Synthetic data for the tests. Nothing here was measured.

The JSON files copy the field names of `llama-bench -o json` at the pinned llama.cpp commit (only the fields the tuner
reads, plus a few for context). The timings and the hardware names are made up. `truncated.json` imitates a run that
exits half way through.
