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

At 80 °C or more it goes up one level. Below 70 °C it goes down one. In between it stays.
It waits at least 20 s between changes.

**Status:** prototype. No results have been measured on the target laptop yet.

## Replication

### Hardware used
NVIDIA RTX 4060 Laptop (8 GB), Intel Core i7-13700H, 16 GB RAM, 512 GB SSD.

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
Model: [Meta-Llama-3-8B-Instruct, Q4_K_M](https://huggingface.co/bartowski/Meta-Llama-3-8B-Instruct-GGUF)
(4.92 GB, Llama 3 license).

    hf download bartowski/Meta-Llama-3-8B-Instruct-GGUF Meta-Llama-3-8B-Instruct-Q4_K_M.gguf --local-dir models

Dataset: [WikiText-2 raw, test split](https://huggingface.co/datasets/Salesforce/wikitext).

    python benchmarks/download_data.py

The needle test (hidden codes) is generated from this text with a fixed seed.

### 4. Hyperparameters
All are in [`config.toml`](config.toml).

| Setting | Value |
|---|---|
| Upper / lower temperature | 80 °C / 70 °C |
| Cooldown between level changes | 20 s |
| Tokens between temperature checks | 128 |
| Oldest tokens always kept | 64 |
| Window filled after an eviction | 75% |
| Context-only baseline steps | 4096 / 8192 / 12288 tokens |
| Sampling temperature | 0 (always the most likely token) |
| Seed | 42 |
| GPU layers | 99 (all) |
| Sensor readings per second | 5 |
| Repeats / cool-down / preheat | 3 / 55 °C / 78 °C |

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
  [GGUF model](https://huggingface.co/bartowski/Meta-Llama-3-8B-Instruct-GGUF)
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
