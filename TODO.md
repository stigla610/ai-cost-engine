# 📋 TokenBench Growth & Launch Todo List

## ✅ Completed
- [x] Core site upgrades (`1,554` programmatic pages, batch workload simulator, sortable columns, hardware presets, mobile layout, brand SVGs)
- [x] `tokenbench` local GPU-checker CLI (`tokenbench.py`, `pyproject.toml`) + copy-paste `ollama run` / `vllm serve` / Docker commands on open-weight model & VRAM pages
- [x] Analytics & outbound CTA click tracking hooks + local hardware buying guide + B2B sponsorship slot + `benchmarks.html` editorial hub
- [x] Hugging Face Space backlink & widget (`https://huggingface.co/spaces/stigla610/llm-vram-cost-calculator`)
- [x] GitHub Awesome-list Pull Requests (`rafska/awesome-local-llm#391`, `EndoTheDev/Awesome-Ollama#171` replacing closed `#162`; `lint.py` passes locally, awaiting maintainer CI approval)
- [x] Dev.to Article 1 published (`https://dev.to/stigla610/llm-api-vs-dedicated-cloud-gpu-break-even-math-in-2026-live-data-1n53`)
- [x] **GoatCounter** live analytics & outbound click tracking enabled (`https://stigla.goatcounter.com/`, code: `stigla`, email `stigla610@gmail.com` confirmed)
- [x] **Hashnode** publication created (`https://tokenbench-ai.hashnode.dev`) & Article 1 cross-posted (`https://tokenbench-ai.hashnode.dev/llm-api-vs-dedicated-cloud-gpu-break-even-math-in-2026-live-data`)
- [x] Added GPU utilization (20%–100%), monthly ops overhead ($0–$1,500/mo), and live input/output mix sensitivity to model calculators, index simulator, and benchmarks hub
- [x] Replied to reader feedback (@onelifevibe) on Hashnode Article 1
- [x] Article 2 published on Dev.to (`https://dev.to/stigla610/how-much-vram-do-open-weight-llms-actually-need-at-8k-vs-32k-context-241k`) & Hashnode (`https://tokenbench-ai.hashnode.dev/how-much-vram-do-open-weight-llms-actually-need-at-8k-vs-32k-context`)
- [x] Normalized homepage canonical & `sitemap.xml` root URL to `https://stigla610.github.io/ai-cost-engine/` (`b23ee61`)
- [x] Google Search Console: reset & resubmitted `sitemap.xml` and requested indexing for all 4 core hubs (`/`, `vram-electricity-calculator.html`, `benchmarks.html`, `gpu-cloud-pricing.html`)
- [x] TokenBench v2.2 product upgrades (`0ad4e62`): added live OpenRouter prompt cache hit rate (`input_cache_read`) & cached price specs, agent loop multiplier (`1×–10×`), async batch (`-50%`), customizable Hybrid Model Router (any 2 models or self-hosted RTX 4090 GPU), `USD / EUR / INR` currency switcher, CSV export, `vs. $20/$100/$200` flat-plan break-even, and PyPI CLI card (`pip install tokenbench`)
- [x] TokenBench v2.3 product upgrades (`924ccc0`): added hardware-first local LLM picker (`vram-electricity-calculator.html` with 16 GPU/Mac presets, browser WebGL GPU hint, `Q4`/`Q6`/`Q8`/`FP16` fit grades, bandwidth `~tok/s` estimates, and copyable `ollama run` commands), batch concurrency & transparent `weights + KV + overhead` VRAM math, plus interactive Cloud GPU rental budget, Spot (-35%), `$/1M tok` & buy-payback calculator + VRAM filters (`gpu-cloud-pricing.html`)

---

## 📅 Scheduled / Upcoming Content & Growth
- [x] Publish **Article 2** ([`articles/02-local-llm-vram-kv-cache-guide-2026.md`](./articles/02-local-llm-vram-kv-cache-guide-2026.md)) on Dev.to & Hashnode
- [x] Create & push `stigla610.github.io` root `robots.txt` repo *(live at `https://stigla610.github.io/robots.txt` & redirect index, HTTP 200 verified 2026-11-26)*
- [x] Sign in to **Bing Webmaster Tools** (`https://www.bing.com/webmasters`) to import site & submit `sitemap.xml` *(verified via GSC import 2026-11-26; `sitemap.xml` crawled `Success`, `1.6K` URLs discovered, `0` errors)*
- [x] Publish `tokenbench` CLI to PyPI (`pip install tokenbench` — live at `https://pypi.org/project/tokenbench/`, automated via `.github/workflows/publish-pypi.yml`)
- [ ] Community launch follow-up: `Show HN` temporarily restricted (`/showlim` on HN); `r/LocalLLaMA` (`u/GrahZaDorucak`) auto-removed post until account reaches 5 subreddit karma
- [x] Publish **Article 3** ([`articles/03-cheapest-llm-apis-ranked-by-workload-2026.md`](./articles/03-cheapest-llm-apis-ranked-by-workload-2026.md)) on Dev.to (`https://dev.to/stigla610/cheapest-production-llm-apis-in-2026-ranked-for-10m-tokensday-126n`) & Hashnode (`https://tokenbench-ai.hashnode.dev/cheapest-production-llm-apis-in-2026-ranked-for-10m-tokens-day`)
- [ ] Optional: Add `amazon_associate_tag` to [`config.json`](./config.json) for local GPU hardware commissions
- [x] Directory submissions: **SaaSHub** approved & verified (`https://www.saashub.com/tokenbench`, verified 2026-11-26; free/open-source listing + GitHub & PyPI links; reciprocal comparisons & founder comments on `compare-tokenminus-vs-tokenbench`, `compare-modelvram-vs-tokenbench`, `compare-computeunion-vs-tokenbench`, and `compare-what-llm-can-i-run-vs-tokenbench`); **AlternativeTo** & **OpenAlternative** require sign-in; **FutureTools.io** needs CAPTCHA completion; **Futurepedia** & **AIxploria** closed free listings
- [ ] Check status of open Awesome-list PRs (`rafska/awesome-local-llm#391` and `EndoTheDev/Awesome-Ollama#171` — checked 2026-12-03: `#171` rebased onto `upstream/main` at `8fa4eb2`, `Install: pip`, `+1/-0`, `scripts/lint.py` 0 errors, `mergeable: True`; `#391` still open, `0` comments)
