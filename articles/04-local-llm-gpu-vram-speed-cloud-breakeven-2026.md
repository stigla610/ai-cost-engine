---
title: "Which 2026 Open-Weight LLMs Fit on Your GPU? VRAM, Bandwidth Speed, and Cloud Break-Even"
published: true
tags: localllama, ollama, gpu, llm
canonical_url: https://stigla610.github.io/ai-cost-engine/gpu-cloud-pricing.html
---

Before you buy a new GPU or spin up a cloud pod, there are three numbers that decide whether a local LLM setup is actually pleasant to use:

1. **Usable VRAM** (not sticker VRAM)
2. **Memory bandwidth** (which caps tokens per second far more than core count)
3. **Monthly break-even** (your hardware cost plus electricity vs. renting an RTX 4090, A100, or H100 by the hour)

Here is how those numbers work in 2026, with real formulas and tables you can check against your own rig on [TokenBench](https://stigla610.github.io/ai-cost-engine/vram-electricity-calculator.html).

## 1. Sticker VRAM vs. Usable VRAM

A 24 GB GPU does not give you 24 GB for model weights and KV cache. Your OS, display server, and CUDA/Metal runtime take roughly 1.0 to 1.5 GB on dedicated GPUs, and macOS keeps a larger slice of unified memory reserved for the system.

| Hardware Tier | Sticker Memory | Realistic Usable VRAM | Memory Bandwidth | Best Practical Local Class (Q4, 8K-32K ctx) |
| :--- | :--- | :--- | :--- | :--- |
| RTX 3060 12GB | 12 GB | ~11.5 GB | 360 GB/s | 8B to 14B models |
| RTX 4060 Ti 16GB | 16 GB | ~15.0 GB | 288 GB/s | 12B to 14B (or tight 22B-24B) |
| RTX 4070 Ti Super 16GB | 16 GB | ~15.0 GB | 672 GB/s | Same fit as 4060 Ti, roughly 2x faster |
| RTX 3090 / 4090 24GB | 24 GB | ~22.5 GB | 936 / 1,008 GB/s | Up to 32B Q4 (Qwen3 32B, Qwen2.5 Coder 32B) |
| RTX 5090 32GB | 32 GB | ~30.5 GB | 1,792 GB/s | 32B with 32K-64K context or Q6/Q8 24B |
| Apple M4 Pro 36GB | 36 GB Unified | ~27.0 GB | 273 GB/s | 24B to 32B Q4, quieter and slower |
| Apple M4 Max 64GB | 64 GB Unified | ~52.0 GB | 546 GB/s | 70B Q4 (Llama 3.3 70B, Qwen 72B) |
| Apple M4 Max 128GB | 128 GB Unified | ~110.0 GB | 546 GB/s | 109B-123B Q4 (Llama 4 Scout, Mistral Large) |
| NVIDIA A100 / H100 80GB | 80 GB | ~77.0 GB | 2,039 / 3,350 GB/s | 70B Q4/Q6 at high speed, long context |

A quick way to check your exact Q4/Q6/Q8/FP16 fit with KV cache overhead:

```
Q4_K_M VRAM (GB) = (params_B * 0.55) + kv_cache_GB + 1.5
```

For example, a 70B model in Q4 needs about 38.5 GB for weights alone, ~45.5 GB at 8K context, and over 55 GB to 70 GB once you push into 32K-128K context or multiple concurrent requests.

## 2. Estimating Tokens per Second From Bandwidth

For single-user decoding (batch size 1), LLM text generation is almost completely memory-bandwidth bound. Every token generated has to read the model weights from VRAM once.

A solid ballpark formula is:

```
tok/s ~= (memory_bandwidth_GBps * 0.72) / model_weights_GB
```

That explains why hardware choice matters so much for interactivity:

* **Qwen2.5 Coder 32B (Q4, ~17.6 GB weights)**
  * On an **RTX 4090 (1,008 GB/s)**: `(1008 * 0.72) / 17.6` = roughly **41 tok/s**
  * On an **RTX 5090 (1,792 GB/s)**: `(1792 * 0.72) / 17.6` = roughly **73 tok/s**
  * On an **M4 Pro (273 GB/s)**: `(273 * 0.72) / 17.6` = roughly **11 tok/s** (usable, though noticeably slower for big diffs)
* **Llama 3.3 70B (Q4, ~38.5 GB weights)**
  * On an **M4 Max 64GB (546 GB/s)**: `(546 * 0.72) / 38.5` = roughly **10 tok/s**
  * On an **H100 SXM 80GB (3,350 GB/s)**: `(3350 * 0.72) / 38.5` = roughly **62 tok/s**

If you want to skip the napkin math, the [TokenBench VRAM & Electricity Calculator](https://stigla610.github.io/ai-cost-engine/vram-electricity-calculator.html) ranks 120+ live open-weight models for 16 GPU and Mac presets with headroom badges and estimated tok/s.

## 3. Home Electricity vs. Renting Cloud GPUs

People often forget that a 450W workstation running 24/7 is not free. At the US average of **$0.18/kWh**:

* **165W rig (RTX 4060 Ti 16GB)**, 24/7: ~119 kWh/mo = **$21.38/mo**
* **350W rig (RTX 3090 / 4090)**, 24/7: ~252 kWh/mo = **$45.36/mo**
* **575W rig (RTX 5090)**, 24/7: ~414 kWh/mo = **$74.52/mo**
* **90W rig (Mac Studio M4 Max)**, 24/7: ~65 kWh/mo = **$11.66/mo**

Now compare that to on-demand Cloud GPU pricing (from [TokenBench Cloud GPU Rates](https://stigla610.github.io/ai-cost-engine/gpu-cloud-pricing.html)):

| Cloud GPU | VRAM | On-Demand Rate | 2 hrs/day (30 days) | 24/7 Monthly |
| :--- | :--- | :--- | :--- | :--- |
| RTX 4090 | 24 GB | $0.39/hr | $23.40/mo | $280.80/mo |
| RTX 5090 | 32 GB | $0.69/hr | $41.40/mo | $496.80/mo |
| L40S | 48 GB | $0.79/hr | $47.40/mo | $568.80/mo |
| A100 SXM | 80 GB | $1.39/hr | $83.40/mo | $1,000.80/mo |
| H100 SXM | 80 GB | $2.69/hr | $161.40/mo | $1,936.80/mo |
| 2x H100 | 160 GB | $5.38/hr | $322.80/mo | $3,873.60/mo |

The takeaway is simple:
* If you run **1 to 3 hours a day** or experiment with 70B+ and 100B+ models occasionally, renting beats buying by a wide margin.
* If you run a **24/7 local 14B-32B server**, a used RTX 3090 or a Mac Studio pays itself off quickly compared to keeping a cloud GPU running all month.
* If you need **400B-671B MoE models** (like DeepSeek R1/V3 or Llama 4 Maverick), check the per-model VRAM guides in the [full TokenBench directory](https://stigla610.github.io/ai-cost-engine/directory.html) before committing to hardware.

## Popular Model VRAM Guides

* [Llama 4 Scout VRAM Requirements](https://stigla610.github.io/ai-cost-engine/vram/meta-llama-llama-4-scout-vram-requirements.html)
* [GLM-4.5 VRAM Requirements](https://stigla610.github.io/ai-cost-engine/vram/z-ai-glm-4-5-vram-requirements.html)
* [Kimi K2 VRAM Requirements](https://stigla610.github.io/ai-cost-engine/vram/moonshotai-kimi-k2-vram-requirements.html)
* [Mistral Small 3.2 24B VRAM Requirements](https://stigla610.github.io/ai-cost-engine/vram/mistralai-mistral-small-3-2-24b-instruct-vram-requirements.html)
* [Phi-4 VRAM Requirements](https://stigla610.github.io/ai-cost-engine/vram/microsoft-phi-4-vram-requirements.html)

## Check Your Exact Machine in One Command

We also publish a zero-dependency Python CLI on [PyPI](https://pypi.org/project/tokenbench/) that detects `nvidia-smi`, Apple Silicon unified memory, or Windows GPUs and prints the exact `ollama run` and `vllm serve` commands for every model that fits:

```bash
pip install tokenbench && tokenbench
```

Or run it directly with zero install:

```bash
curl -sL https://stigla610.github.io/ai-cost-engine/tokenbench.py | python3 -
```

Interactive calculators, live API pricing across 440+ models, and daily-updated GPU rates are all free at [https://stigla610.github.io/ai-cost-engine/](https://stigla610.github.io/ai-cost-engine/).
