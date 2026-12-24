# Third-party software

Nothing here is copied into this repository. Licenses are re-checked when a version is pinned.

| Project | Used for | License |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | Reference implementations and baselines | BSD-3-Clause |
| [Triton](https://github.com/triton-lang/triton) | Kernel language and compiler | MIT |
| [NumPy](https://github.com/numpy/numpy) | Statistics | BSD-3-Clause |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Inference engine the tuner builds | MIT |
| [vLLM](https://github.com/vllm-project/vllm) | Serving comparison | Apache-2.0 |
| [vllm-bnb-plugin](https://github.com/vllm-project/vllm-bnb-plugin) | 4-bit weights in vLLM | Apache-2.0 |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | 4-bit weights in vLLM, and what kernel K2 is compared with | MIT |

## Models

Downloaded from the publisher's own Hugging Face account at a fixed revision. The serving benchmark checks every file against a pinned hash.

| Model | Revision | License |
|---|---|---|
| [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `70d244cc86cc` | Apache-2.0 |
| [Qwen/Qwen3-1.7B-GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) (Q8_0) | `90862c4b9d27` | Apache-2.0 |
| [Qwen/Qwen3-1.7B-GPTQ-Int8](https://huggingface.co/Qwen/Qwen3-1.7B-GPTQ-Int8) | `382fed3fa21d` | Apache-2.0 |
