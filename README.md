# Thermal-Aware Dynamic KV-Cache Scaling (TA-KVS)

Thermal-Aware Dynamic KV-Cache Scaling for Energy-Efficient Local LLM Inference.

When an AI model writes text on a laptop, it keeps a memory of earlier words called the
**KV-cache**. A bigger cache means more data to move and possibly more heat. TA-KVS watches
the graphics card (GPU) temperature and shrinks the cache when it gets hot.

| Level | Cache precision | Max length (tokens, roughly word pieces) | Used when |
|---|---|---|---|
| 0 | FP16 (16-bit) | 16384 | start |
| 1 | 8-bit | 16384 | |
| 2 | 4-bit | 16384 | |
| 3 | 4-bit, old tokens removed | 8192 | hottest |

At 68 °C or more it goes up one level. Below 65 °C it goes down one. In between it stays.
It waits at least 20 s between changes.

**Status:** benchmarked on RTX 3050 6GB Laptop GPU (all 4 suites + perplexity complete; see [Results](#results-rtx-3050-6gb-laptop-llama-32-3b-instruct-q4_k_m)).

## Replication

### Hardware used
NVIDIA GeForce RTX 3050 6GB Laptop GPU, Windows.

### 1. Install the tools
- [Python](https://www.python.org/downloads/) 3.11 or newer
- [Git](https://git-scm.com/downloads) and a current NVIDIA driver
- [llama.cpp build b13731](https://github.com/ggml-org/llama.cpp/releases/tag/b13731), the program
  that runs the model. On Windows download the x64 CUDA zip and the matching CUDA DLL zip,
  and unzip both into one folder.

In `config.toml`, set `server` and `perplexity` to the full paths, using `/`, for example
`"C:/llama/llama-server.exe"`.

### 2. Get the code and libraries
Windows PowerShell:

    git clone https://github.com/Suiturus/Thermal-Aware-KV-Cache-Dynamic-Scaler.git
    cd Thermal-Aware-KV-Cache-Dynamic-Scaler
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

On Linux, activate with `source .venv/bin/activate`. If Windows blocks the activate script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first.

### 3. Model and dataset
Model: [Llama-3.2-3B-Instruct, Q4_K_M](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF)
(2.02 GB, Llama 3.2 license).

    hf download bartowski/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-Q4_K_M.gguf --local-dir models

Dataset: [WikiText-2 raw, test split](https://huggingface.co/datasets/Salesforce/wikitext).

    python benchmarks/download_data.py

The needle test (hidden codes) is generated from this text with a fixed seed.

### 4. Hyperparameters
All are in [`config.toml`](config.toml).

| Setting | Value |
|---|---|
| Upper / lower temperature | 68 °C / 65 °C |
| Cooldown between level changes | 20 s |
| Tokens between temperature checks | 128 |
| Oldest tokens always kept | 64 |
| Window filled after an eviction | 75% |
| Context-only baseline steps | 4096 / 8192 / 12288 tokens |
| Sampling temperature | 0 (always the most likely token) |
| Seed | 42 |
| GPU layers | 99 (all) |
| Sensor readings per second | 5 |
| Repeats / cool-down / preheat | 3 / 55 °C / 67 °C |

### 5. Run
Plug in the charger, close other programs, and keep the same power mode for every run.

Quick check:

    python -m takvs.cli --prompt "Explain why laptops get hot."

The four tests (the full set takes many hours, mostly the last one):

    python -m benchmarks.run sustained
    python -m benchmarks.run shock
    python -m benchmarks.run retention
    python -m benchmarks.run hysteresis
    python -m benchmarks.perplexity

Add `--runs 1 --policies takvs` for a shorter trial. Each run writes `summary.json`,
`timeline.csv` (temperature, power, level over time) and `output.txt` under `results/`.
Average them with:

    python -m benchmarks.summarize results/FOLDER_NAME

### Compared policies

| Name | What it does |
|---|---|
| `full` | Always level 0 |
| `static` | Always level 2 |
| `unaware` | Level depends only on text length |
| `takvs` | Level depends on GPU temperature |

## Results (RTX 3050 6GB Laptop, Llama-3.2-3B-Instruct Q4_K_M)

Averaged across 3 runs per policy (`68 °C / 65 °C` thresholds):

| Benchmark | Policy | Energy (`J/tok`) | Avg Power (`W`) | Peak Temp (`°C`) | Speed (`tok/s`) | p95 ITL (`ms`) | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| `sustained` | `full` | 1.481 | 74.34 | 71.0 | 50.19 | 22.19 | — |
| `sustained` | `static` | **1.433** | 74.35 | 71.3 | **51.88** | 21.17 | — |
| `sustained` | `unaware` | 1.496 | 70.61 | 71.3 | 47.20 | 21.16 | — |
| `sustained` | `takvs` | 1.519 | **69.25** | 71.0 | 45.58 | **19.97** | — |
| `shock` | `full` | 1.484 | 74.37 | 73.3 | 50.13 | 22.68 | — |
| `shock` | `static` | **1.432** | 74.31 | 73.0 | **51.90** | 21.21 | — |
| `shock` | `unaware` | 1.498 | 70.40 | 73.0 | 47.00 | 21.14 | — |
| `shock` | `takvs` | 1.488 | **69.39** | 73.3 | 46.64 | **19.81** | — |
| `hysteresis` | `full` | 1.481 | 74.63 | 70.7 | 50.43 | 22.26 | — |
| `hysteresis` | `static` | **1.431** | 75.06 | 70.7 | **52.51** | 21.02 | — |
| `hysteresis` | `unaware` | 1.489 | **72.05** | 70.8 | 48.38 | 21.04 | — |
| `hysteresis` | `takvs` | 1.481 | 72.19 | 71.6 | 48.91 | **19.58** | — |
| `retention` | `full` / `static` / `takvs` | — | — | — | — | — | **0.889** |
| `retention` | `unaware` | — | — | — | — | — | 0.778 |

Perplexity (WikiText-2 test, `ctx = 4096`, lower is better): `f16` = **8.5390**, `q8_0` = **8.5386**, `q4_0` = **8.6598**.

## Limitations (read before reporting results)
- **Changing level restarts the model server.** llama.cpp fixes the cache type at start-up.
  The text is then processed again, which costs time and energy. Both are included in the results.
- **Eviction is by position**, keeping the first and newest tokens (as in [4]). It does not use
  attention scores as H2O [1] does; that needs changes inside llama.cpp.
- **No 2-bit cache** (KIVI [2]). The smallest used here is 4-bit.
- **Only the GPU is measured** for temperature and energy, not the CPU, RAM or battery.
- **Perplexity** (how well the model predicts text; lower is better) covers levels 0 to 2 only.

## Test the code without a model
    python -m unittest discover -s tests

`--sensor fake` replaces the GPU sensor with made-up numbers, for debugging only.

## Related links
- Papers: [H2O](https://arxiv.org/abs/2306.14048), [KIVI](https://arxiv.org/abs/2402.02750),
  [EnerInfer](https://arxiv.org/abs/2606.23001), [Attention Sinks](https://arxiv.org/abs/2309.17453),
  [Llama 3](https://arxiv.org/abs/2407.21783), [WikiText](https://arxiv.org/abs/1609.07843)
- Data and model: [WikiText](https://huggingface.co/datasets/Salesforce/wikitext),
  [GGUF model](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF)
- Software: [llama.cpp](https://github.com/ggml-org/llama.cpp),
  [NVML](https://developer.nvidia.com/management-library-nvml)

## References
BibTeX versions are in [`references.bib`](references.bib).

[1] Z. Zhang *et al.*, "H2O: Heavy-hitter oracle for efficient generative inference of large
language models," in *Proc. NeurIPS*, 2023, arXiv:2306.14048.

[2] Z. Liu *et al.*, "KIVI: A tuning-free asymmetric 2bit quantization for KV cache," in
*Proc. ICML*, 2024, arXiv:2402.02750.

[3] B. Zou *et al.*, "EnerInfer: Energy-aware on-device LLM inference," 2026, arXiv:2606.23001.

[4] G. Xiao, Y. Tian, B. Chen, S. Han, and M. Lewis, "Efficient streaming language models with
attention sinks," in *Proc. ICLR*, 2024, arXiv:2309.17453.

[5] A. Grattafiori *et al.*, "The Llama 3 herd of models," 2024, arXiv:2407.21783.

[6] S. Merity, C. Xiong, J. Bradbury, and R. Socher, "Pointer sentinel mixture models," in
*Proc. ICLR*, 2017, arXiv:1609.07843.

[7] ggml-org, "llama.cpp," build b13731, 2026. [Online]. Available:
https://github.com/ggml-org/llama.cpp

## Citing this project
    @software{takvs2026,
      title  = {Thermal-Aware Dynamic KV-Cache Scaling for Energy-Efficient Local LLM Inference},
      author = {Nguyễn Sỹ Sơn and Nguyễn Cao Hoàng Minh and Dương Tiến An and Nguyễn Việt A},
      year   = {2026},
      url    = {https://github.com/Suiturus/Thermal-Aware-KV-Cache-Dynamic-Scaler}
    }
