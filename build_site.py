import urllib.request
import json
import os
import re
import sys
import html
import shutil
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
DIST_DIR = os.path.join(BASE_DIR, "dist")

PROVIDER_NAMES = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "deepseek": "DeepSeek",
    "meta-llama": "Meta Llama",
    "meta": "Meta",
    "qwen": "Qwen",
    "mistralai": "Mistral AI",
    "x-ai": "xAI",
    "cohere": "Cohere",
    "microsoft": "Microsoft",
    "nvidia": "NVIDIA",
    "amazon": "Amazon",
    "perplexity": "Perplexity",
    "minimax": "MiniMax",
    "moonshotai": "Moonshot AI",
    "z-ai": "Z.AI (GLM)",
    "thudm": "Zhipu GLM",
    "01-ai": "01.AI",
    "nousresearch": "Nous Research",
    "allenai": "AllenAI",
    "ibm-granite": "IBM Granite",
    "baidu": "Baidu",
    "bytedance": "ByteDance",
    "bytedance-seed": "ByteDance Seed",
    "tencent": "Tencent",
    "xiaomi": "Xiaomi",
    "liquid": "Liquid AI",
    "cognitivecomputations": "Cognitive Computations",
    "sao10k": "Sao10K",
    "thedrummer": "TheDrummer",
    "gryphe": "Gryphe",
    "aion-labs": "Aion Labs",
    "inflection": "Inflection",
    "ai21": "AI21 Labs",
}

def slugify(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def format_price(val):
    if round(val, 2) == round(val, 4):
        return f"${val:,.2f}"
    if round(val, 3) == round(val, 4):
        return f"${val:,.3f}"
    return f"${val:,.4f}"

def clean_provider(model_id):
    if "/" not in model_id:
        return "AI"
    raw = model_id.split("/")[0].lstrip("~").strip().lower()
    if raw in PROVIDER_NAMES:
        return PROVIDER_NAMES[raw]
    return raw.replace("-", " ").title()

def clean_model_name(name, model_id):
    cleaned = name.strip().lstrip("~").strip()
    # Fix awkward double spaces
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned

def is_open_weight(model_id, name):
    mid = model_id.lower().lstrip("~")
    combined = f"{mid} {name.lower()}"

    # Batch, pure image, audio, or realtime endpoints are API-specific
    if any(k in mid for k in [":batch", "-image", "-audio", "-realtime"]):
        return False

    # OpenAI gpt-oss models are explicitly open-weight
    if "gpt-oss" in mid:
        return True

    # Closed proprietary API providers
    if mid.startswith(("openai/", "anthropic/", "x-ai/", "amazon/", "perplexity/", "ai21/", "inflection/", "openrouter/")):
        return False

    # Google: Gemma is open-weight, Gemini is closed proprietary API
    if mid.startswith("google/"):
        return "gemma" in mid

    # Meta: meta-llama is open-weight; meta/muse-spark-open or glimmer-30b are open
    if mid.startswith("meta/"):
        return "open" in mid or "30b" in mid or "llama" in mid
    if mid.startswith("meta-llama/"):
        return True

    # Qwen: models with explicit parameter sizes or open series (qwq, coder, vl, qwen-2.5, qwen3-14b/32b/etc.) are open-weight;
    # commercial API tiers (max, plus, turbo, flash without parameter counts) are hosted APIs
    if mid.startswith("qwen/"):
        if re.search(r"\b\d+(?:\.\d+)?[bt]\b", combined) or "qwq" in mid or "qwen-2.5" in mid or "qwen2.5" in mid:
            return True
        if any(k in mid for k in ["max", "plus", "turbo", "flash"]):
            return False
        return True

    # Mistral: mistral-medium is closed API; Mixtral, Mistral Small/Large/Nemo/Saba, Ministral, Codestral, Devstral, Voxtral, Pixtral are open-weight
    if mid.startswith("mistralai/"):
        if "mistral-medium" in mid:
            return False
        return True

    # DeepSeek: V3, R1, Chat, Reasoner, Coder, Prover are open-weight; synthetic flash-latest/pro-latest aliases are API tiers
    if mid.startswith("deepseek/"):
        if model_id.startswith("~") or "flash" in mid or "v4-pro" in mid or "pro-latest" in mid:
            return False
        return True

    # Other open-weight providers (including Kimi K2, Z.AI GLM, Cohere Command R/A, Microsoft Phi, NVIDIA Nemotron)
    if mid.startswith((
        "microsoft/phi", "microsoft/wizard", "nvidia/", "nousresearch/",
        "cognitivecomputations/", "sao10k/", "thedrummer/", "gryphe/",
        "allenai/", "ibm-granite/", "liquid/", "01-ai/", "moonshotai/kimi",
        "z-ai/glm", "thudm/glm", "cohere/command-r", "cohere/command-a"
    )):
        return True

    # If model explicitly states a parameter count in billions (e.g. 7b, 8b, 14b, 27b, 30b, 32b, 70b, 72b, 120b, 235b, 405b), it is typically open-weight
    if re.search(r"\b\d+(?:\.\d+)?b\b", combined):
        return True

    return False

def get_deploy_commands(m, base_url):
    """Map an open-weight model to Ollama, vLLM, Docker, and TokenBench CLI launch commands."""
    mid = m["id"].lower().lstrip("~")
    params_b = m["params_b"]
    tail = m["id"].split("/")[-1].split(":")[0]

    ollama_tag = tail
    hf_repo = m["id"].split(":")[0].lstrip("~")

    if mid.startswith("meta-llama/"):
        if "llama-4-maverick" in mid:
            ollama_tag, hf_repo = "llama4:maverick", "meta-llama/Llama-4-Maverick-17B-128E-Instruct"
        elif "llama-4-scout" in mid:
            ollama_tag, hf_repo = "llama4:scout", "meta-llama/Llama-4-Scout-17B-16E-Instruct"
        elif "llama-3.3-70b" in mid:
            ollama_tag, hf_repo = "llama3.3:70b", "meta-llama/Llama-3.3-70B-Instruct"
        elif "llama-3.1-70b" in mid:
            ollama_tag, hf_repo = "llama3.1:70b", "meta-llama/Llama-3.1-70B-Instruct"
        elif "llama-3.1-8b" in mid:
            ollama_tag, hf_repo = "llama3.1:8b", "meta-llama/Llama-3.1-8B-Instruct"
        elif "llama-3.2-3b" in mid:
            ollama_tag, hf_repo = "llama3.2:3b", "meta-llama/Llama-3.2-3B-Instruct"
        elif "llama-3.2-1b" in mid:
            ollama_tag, hf_repo = "llama3.2:1b", "meta-llama/Llama-3.2-1B-Instruct"
        else:
            ml = re.search(r"llama-(\d+(?:\.\d+)?)-(\d+b)", mid)
            if ml:
                ver, sz = ml.group(1), ml.group(2)
                ollama_tag = f"llama{ver}:{sz}"
                hf_repo = f"meta-llama/Llama-{ver}-{sz.upper()}-Instruct"
    elif mid.startswith("qwen/"):
        if "coder" in mid and "32b" in mid:
            ollama_tag, hf_repo = "qwen2.5-coder:32b", "Qwen/Qwen2.5-Coder-32B-Instruct"
        elif "coder" in mid and "30b" in mid:
            ollama_tag, hf_repo = "qwen3-coder:30b-a3b", "Qwen/Qwen3-Coder-30B-A3B-Instruct"
        elif "coder" in mid:
            ollama_tag, hf_repo = "qwen3-coder:480b", "Qwen/Qwen3-Coder-480B-A35B-Instruct"
        elif "qwq" in mid:
            ollama_tag, hf_repo = "qwq:32b", "Qwen/QwQ-32B"
        elif "2.5-vl-72b" in mid:
            ollama_tag, hf_repo = "qwen2.5vl:72b", "Qwen/Qwen2.5-VL-72B-Instruct"
        elif "2.5-72b" in mid:
            ollama_tag, hf_repo = "qwen2.5:72b", "Qwen/Qwen2.5-72B-Instruct"
        else:
            mq = re.search(r"qwen(\d+(?:\.\d+)?)-(\d+b)(?:-(a\d+b))?", mid)
            if mq:
                ver, sz, act = mq.group(1), mq.group(2), mq.group(3)
                ollama_tag = f"qwen{ver}:{sz}" + (f"-{act}" if act else "")
                hf_repo = f"Qwen/Qwen{ver}-{sz.upper()}" + (f"-{act.upper()}" if act else "")
    elif mid.startswith("deepseek/"):
        if "r1" in mid:
            sz = "671b" if params_b >= 100 else f"{int(round(params_b))}b"
            ollama_tag, hf_repo = f"deepseek-r1:{sz}", "deepseek-ai/DeepSeek-R1-0528"
        elif "v3" in mid or "chat" in mid:
            ollama_tag, hf_repo = "deepseek-v3", "deepseek-ai/DeepSeek-V3"
    elif mid.startswith("google/gemma"):
        mg = re.search(r"gemma-(\d+)-(\d+b)", mid)
        if mg:
            ollama_tag = f"gemma{mg.group(1)}:{mg.group(2)}"
            hf_repo = f"google/{tail}"
    elif mid.startswith("microsoft/phi"):
        if "mini" in mid or "multimodal" in mid:
            ollama_tag, hf_repo = "phi4-mini", "microsoft/Phi-4-mini-instruct"
        else:
            ollama_tag, hf_repo = "phi4:14b", "microsoft/phi-4"
    elif mid.startswith("mistralai/"):
        if "mistral-large" in mid:
            ollama_tag, hf_repo = "mistral-large:123b", "mistralai/Mistral-Large-Instruct-2411"
        elif "mistral-small" in mid:
            ollama_tag, hf_repo = "mistral-small3.2:24b", "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
        elif "codestral" in mid:
            ollama_tag, hf_repo = "codestral:22b", "mistralai/Codestral-22B-v0.1"
        elif "devstral" in mid:
            ollama_tag, hf_repo = "devstral:24b", "mistralai/Devstral-Small-2505"
        elif "mixtral-8x22b" in mid:
            ollama_tag, hf_repo = "mixtral:8x22b", "mistralai/Mixtral-8x22B-Instruct-v0.1"
        elif "mixtral-8x7b" in mid:
            ollama_tag, hf_repo = "mixtral:8x7b", "mistralai/Mixtral-8x7B-Instruct-v0.1"
        elif "ministral-8b" in mid:
            ollama_tag, hf_repo = "ministral-3:8b", "mistralai/Ministral-8B-Instruct-2410"
        elif "mistral-nemo" in mid:
            ollama_tag, hf_repo = "mistral-nemo:12b", "mistralai/Mistral-Nemo-Instruct-2407"
    elif mid.startswith("openai/gpt-oss"):
        mo = re.search(r"gpt-oss-(\d+b)", mid)
        if mo:
            ollama_tag, hf_repo = f"gpt-oss:{mo.group(1)}", f"openai/gpt-oss-{mo.group(1)}"
    elif mid.startswith("cohere/"):
        if "command-a" in mid:
            ollama_tag, hf_repo = "command-a:111b", "CohereForAI/c4ai-command-a-03-2025"
        elif "command-r-plus" in mid:
            ollama_tag, hf_repo = "command-r-plus:104b", "CohereForAI/c4ai-command-r-plus"
        elif "command-r" in mid:
            ollama_tag, hf_repo = "command-r:35b", "CohereForAI/c4ai-command-r-v01"
    elif mid.startswith("nvidia/"):
        sz = f"{int(round(params_b))}b"
        ollama_tag, hf_repo = f"nemotron:{sz}", m["id"].split(":")[0]
    elif mid.startswith(("z-ai/", "thudm/")):
        ollama_tag = "glm4:9b" if params_b <= 15 else "glm-4.5"
        hf_repo = f"zai-org/{tail}"
    elif mid.startswith("moonshotai/"):
        ollama_tag, hf_repo = "kimi-k2", "moonshotai/Kimi-K2-Instruct"

    q4 = m["vram_int4"]
    tp_gpus = 1 if q4 <= 75 else (2 if q4 <= 155 else (4 if q4 <= 310 else 8))
    max_len = min(int(m["context_length"]), 32768)

    return {
        "ollama_cmd": f"ollama run {ollama_tag}",
        "vllm_cmd": f"vllm serve {hf_repo} --max-model-len {max_len} --tensor-parallel-size {tp_gpus} --gpu-memory-utilization 0.92",
        "docker_cmd": f"docker run --gpus all -p 8000:8000 --ipc=host vllm/vllm-openai:latest --model {hf_repo} --tensor-parallel-size {tp_gpus}",
        "cli_cmd": f"curl -sL {base_url}/tokenbench.py | python3 -",
        "tp_gpus": tp_gpus,
    }

def render_cmd_box(label, cmd):
    esc_cmd = html.escape(cmd)
    return f"""
      <div class="cmd-item">
        <div class="cmd-label">{html.escape(label)}</div>
        <div class="cmd-box">
          <code>{esc_cmd}</code>
          <button type="button" class="btn-ghost cmd-copy" data-cmd="{esc_cmd}" onclick="copyCmd(this)">📋 Copy</button>
        </div>
      </div>"""

def render_deploy_card(m, config):
    if not m["is_open_weight"]:
        return ""
    base_url = config["base_url"].rstrip("/")
    cmds = get_deploy_commands(m, base_url)
    aff_runpod = config["affiliates"]["runpod"]
    aff_vast = config["affiliates"]["vastai"]
    return f"""
  <div class="card" style="margin-top:24px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px;">
      <h2 style="margin-bottom:0;">🚀 Deploy &amp; Run Commands (Ollama, vLLM &amp; Cloud GPU Docker)</h2>
      <span class="badge badge-green" style="margin-bottom:0;">Recommended TP: {cmds['tp_gpus']}x GPU</span>
    </div>
    <p style="color:var(--muted);font-size:0.9rem;margin-bottom:14px;">Copy and paste to run <strong>{html.escape(m['name'])}</strong> locally or launch an OpenAI-compatible API server on a Cloud GPU pod:</p>
    {render_cmd_box("1. Ollama (Local 4-Bit GGUF)", cmds["ollama_cmd"])}
    {render_cmd_box("2. vLLM (OpenAI-Compatible Production API)", cmds["vllm_cmd"])}
    {render_cmd_box("3. Docker / Cloud GPU Pod (RunPod & Vast.ai)", cmds["docker_cmd"])}
    {render_cmd_box("4. Local GPU Compatibility CLI Check (Detects nvidia-smi / Apple Silicon)", cmds["cli_cmd"])}
    <div style="margin-top:16px;display:flex;gap:12px;flex-wrap:wrap;">
      <a href="{html.escape(aff_runpod['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="deploy_card_runpod" class="btn-cta">Launch vLLM / Ollama Template on RunPod →</a>
      <a href="{html.escape(aff_vast['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="deploy_card_vastai" class="btn-cta btn-green">Rent Cheap GPUs on Vast.ai →</a>
    </div>
  </div>"""

def render_cli_card(config):
    base_url = config["base_url"].rstrip("/")
    pip_cmd = "pip install tokenbench && tokenbench"
    unix_cmd = f"curl -sL {base_url}/tokenbench.py | python3 -"
    win_cmd = f"irm {base_url}/tokenbench.py | python -"
    return f"""
  <div class="card" style="margin:24px 0;border-color:rgba(16,185,129,0.4);">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:6px;">
      <h2 style="margin-bottom:0;">🖥️ Check Your Local GPU in Terminal (CLI &amp; PyPI)</h2>
      <a href="https://pypi.org/project/tokenbench/" target="_blank" rel="noopener" class="badge badge-green" style="margin-bottom:0;text-decoration:none;">PyPI: pip install tokenbench · Zero Dependencies ↗</a>
    </div>
    <p style="color:var(--muted);font-size:0.9rem;margin-bottom:14px;">Install from <a href="https://pypi.org/project/tokenbench/" target="_blank" rel="noopener">PyPI</a> or run instantly without installing—auto-detects NVIDIA (<code>nvidia-smi</code>), Apple Silicon Unified Memory, or Windows GPUs and generates exact <code>ollama run</code> and <code>vllm serve</code> commands (<code>--vram 24 --ctx 32768 --live</code>).</p>
    <div style="margin-bottom:14px;">
      {render_cmd_box("Install via PyPI (Linux / macOS / Windows)", pip_cmd)}
    </div>
    <div class="grid-2" style="margin:0;gap:14px;">
      {render_cmd_box("Run Instantly — Linux / macOS (No Install)", unix_cmd)}
      {render_cmd_box("Run Instantly — Windows PowerShell (No Install)", win_cmd)}
    </div>
  </div>"""

def get_hardware_url(tier, config):
    url = f"https://www.amazon.com/s?k={tier['query']}"
    tag = (config.get("amazon_associate_tag") or "").strip()
    if tag:
        url += f"&tag={tag}"
    return url

def pick_local_hardware_tier(vram_needed, config):
    tiers = config.get("local_hardware_tiers", [])
    for t in tiers:
        if t["max_vram_gb"] >= vram_needed:
            return t, True
    return (tiers[-1] if tiers else None), False

def render_hardware_buy_card(m, config):
    tiers = config.get("local_hardware_tiers", [])
    if not tiers:
        return ""
    hw, fits_single_box = pick_local_hardware_tier(m["vram_int4"], config)
    if not hw:
        return ""
    hw_url = get_hardware_url(hw, config)
    gpu = config["gpu_tiers"][m["gpu_tier_idx"]]
    aff_cloud = config["affiliates"][gpu["provider_key"]]
    cloud_monthly = round(gpu["hourly_usd"] * 24 * 30, 2)
    elec_monthly = round((hw["watts"] / 1000.0) * 24 * 30 * 0.18, 2)

    if fits_single_box:
        if m["is_open_weight"]:
            headline = f"Buy Local Hardware vs. Rent Cloud GPU for {html.escape(m['name'])}"
            summary = (
                f"Running <strong>{html.escape(m['name'])}</strong> (~{m['vram_int4']} GB in 4-bit) fits locally on "
                f"<strong>{html.escape(hw['name'])}</strong> (~${hw['approx_price_usd']:,} upfront, ~${elec_monthly:.2f}/mo electricity at $0.18/kWh). "
                f"Or rent a <strong>{html.escape(gpu['name'])}</strong> on-demand for <strong>${gpu['hourly_usd']:.2f}/hr</strong> with zero hardware CapEx."
            )
        else:
            headline = f"Buy Local Hardware vs. Rent Cloud GPU (Open-Weight Alternative to {html.escape(m['name'])})"
            summary = (
                f"While {html.escape(m['name'])} is a proprietary API, running an <strong>open-weight ~{m['params_b']:g}B equivalent</strong> (~{m['vram_int4']} GB in 4-bit) fits locally on "
                f"<strong>{html.escape(hw['name'])}</strong> (~${hw['approx_price_usd']:,} upfront, ~${elec_monthly:.2f}/mo electricity at $0.18/kWh). "
                f"Or rent a <strong>{html.escape(gpu['name'])}</strong> on-demand for <strong>${gpu['hourly_usd']:.2f}/hr</strong> with zero hardware CapEx."
            )
        badge_txt = f"Fits Locally on {hw['max_vram_gb']}GB Tier"
    else:
        rtx24 = tiers[1] if len(tiers) > 1 else hw
        hw_url = get_hardware_url(rtx24, config)
        hw = rtx24
        elec_monthly = round((hw["watts"] / 1000.0) * 24 * 30 * 0.18, 2)
        headline = f"Cluster Hardware vs. Cloud GPU Rental (~{m['vram_int4']} GB Q4)"
        summary = (
            f"At <strong>{m['vram_int4']} GB</strong> (4-bit), this model exceeds single-GPU consumer hardware and requires a multi-GPU node or Cloud cluster "
            f"(<strong>{html.escape(gpu['name'])}</strong> at <strong>${gpu['hourly_usd']:.2f}/hr</strong>). "
            f"Want to run smaller 7B–32B distilled models locally instead? Check out a 24GB <strong>{html.escape(hw['name'])}</strong> (~${hw['approx_price_usd']:,})."
        )
        badge_txt = "Multi-GPU / Cloud Cluster Recommended"

    payback_months = round(hw["approx_price_usd"] / max(cloud_monthly - elec_monthly, 1.0), 1)
    payback_str = f"~{payback_months} months (24/7 use)" if fits_single_box and cloud_monthly > elec_monthly else "Cloud pay-as-you-go wins for burst traffic"

    return f"""
  <div class="card" style="margin-top:24px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px;">
      <h2 style="margin-bottom:0;">🛒 {headline}</h2>
      <span class="badge" style="margin-bottom:0;">{badge_txt}</span>
    </div>
    <p style="color:var(--muted);font-size:0.92rem;margin-bottom:14px;">{summary}</p>
    <div class="grid-2" style="margin:10px 0 0;">
      <div class="card" style="background:#0b0f19;padding:16px;">
        <span class="badge badge-green">Option A: Own Local Hardware</span>
        <h3 style="font-size:1.05rem;">{html.escape(hw['name'])}</h3>
        <div class="stat-row"><span>Typical Retail / Refurb Price</span><strong>~${hw['approx_price_usd']:,}</strong></div>
        <div class="stat-row"><span>24/7 Power Draw ({hw['watts']}W @ $0.18/kWh)</span><strong>~${elec_monthly:.2f}/mo</strong></div>
        <div class="stat-row"><span>Hardware Payback vs 24/7 Cloud</span><strong>{payback_str}</strong></div>
        <div style="margin-top:14px;">
          <a href="{html.escape(hw_url)}" target="_blank" rel="nofollow sponsored" data-track-cta="amazon_{hw['id']}" class="btn-cta btn-green">Check GPU Price on Amazon →</a>
        </div>
      </div>
      <div class="card" style="background:#0b0f19;padding:16px;">
        <span class="badge">Option B: On-Demand Cloud GPU</span>
        <h3 style="font-size:1.05rem;">{html.escape(gpu['name'])}</h3>
        <div class="stat-row"><span>Upfront Hardware Cost</span><strong>$0</strong></div>
        <div class="stat-row"><span>Hourly On-Demand Rate</span><strong>${gpu['hourly_usd']:.2f}/hr (${cloud_monthly:,.0f}/mo 24/7)</strong></div>
        <div class="stat-row"><span>Best For</span><strong>Burst workloads, zero maintenance</strong></div>
        <div style="margin-top:14px;">
          <a href="{html.escape(aff_cloud['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="cloud_{gpu['id']}" class="btn-cta">{html.escape(aff_cloud['cta_text'])} →</a>
        </div>
      </div>
    </div>
  </div>"""

def render_hardware_hub_section(config):
    tiers = config.get("local_hardware_tiers", [])
    if not tiers:
        return ""
    cards = ""
    for t in tiers:
        url = get_hardware_url(t, config)
        elec = round((t["watts"] / 1000.0) * 24 * 30 * 0.18, 2)
        cards += f"""
        <div class="card">
          <span class="badge badge-green">Up to {t['max_vram_gb']} GB VRAM · {t['watts']}W</span>
          <h3>{html.escape(t['name'])}</h3>
          <p style="color:var(--muted);font-size:0.88rem;margin:8px 0 12px;">{html.escape(t['best_for'])}</p>
          <div class="stat-row"><span>Est. Hardware Price</span><strong>~${t['approx_price_usd']:,}</strong></div>
          <div class="stat-row"><span>24/7 Electricity ($0.18/kWh)</span><strong>~${elec:.2f}/mo</strong></div>
          <div style="margin-top:14px;">
            <a href="{html.escape(url)}" target="_blank" rel="nofollow sponsored" data-track-cta="amazon_{t['id']}" class="btn-cta btn-green">Check Current Price on Amazon →</a>
          </div>
        </div>"""
    return f"""
  <h2 style="color:#fff;margin-top:36px;margin-bottom:8px;">🛒 Local LLM Hardware Buying Guide (Best GPUs &amp; Unified Memory Rigs)</h2>
  <p style="color:var(--muted);margin-bottom:16px;">Compare local GPU &amp; Apple Silicon tiers by usable VRAM, 24/7 electricity draw, and model capacity before buying hardware.</p>
  <div class="grid-2">
    {cards}
  </div>"""

def estimate_params_b(model_id, name):
    combined = f"{model_id} {name}".lower()

    # 1. Check MoE NxMB pattern first (e.g. 8x7b -> 47B, 8x22b -> 141B)
    m_moe = re.search(r"\b(\d+)x(\d+(?:\.\d+)?)b\b", combined)
    if m_moe:
        n_exp = float(m_moe.group(1))
        b_exp = float(m_moe.group(2))
        return round(n_exp * b_exp * 0.8, 1)

    # 2. Check Trillion parameter pattern (e.g. 2.4t -> 2400B)
    m_tril = re.search(r"\b(\d+(?:\.\d+)?)t\b", combined)
    if m_tril:
        val_t = float(m_tril.group(1))
        if 0.5 <= val_t <= 10:
            return round(val_t * 1000.0, 1)

    # 3. Check total Billion parameter pattern (ignoring active parameter tags like a3b, a17b, a22b)
    m_bil = re.search(r"(?<![a-z0-9])(\d+(?:\.\d+)?)b\b", combined)
    if m_bil:
        val = float(m_bil.group(1))
        if 0.5 <= val <= 2000:
            return val

    # 4. Known specific model families without NNb in their display name
    if "deepseek" in combined:
        if re.search(r"\b(flash|lite|mini|nano|small)\b", combined):
            return 14.0
        if any(k in combined for k in ["v3", "r1", "chat", "reasoner", "prover", "v4"]):
            return 671.0

    if "phi-4" in combined or "phi-3" in combined:
        if re.search(r"\b(mini|small|multimodal)\b", combined):
            return 3.8
        return 14.0
    if "llama-4-maverick" in combined:
        return 400.0
    if "llama-4-scout" in combined:
        return 109.0
    if "mistral-large" in combined or "pixtral-large" in combined:
        return 123.0
    if "mistral-medium" in combined:
        return 70.0
    if any(k in combined for k in ["mistral-small", "devstral", "voxtral-small"]):
        return 24.0
    if "codestral" in combined:
        return 22.0
    if "mistral-nemo" in combined or "mistral-saba" in combined:
        return 12.0
    if "command-a" in combined:
        return 111.0
    if "command-r-plus" in combined:
        return 104.0
    if "command-r" in combined:
        return 35.0
    if "kimi-k2" in combined or "kimi-k3" in combined:
        return 1000.0
    if "glm-4.5-air" in combined:
        return 106.0
    if "glm-4.5" in combined or "glm-5" in combined:
        return 355.0

    # 5. Check Nano / Lite / Micro / Mini / Flash / Haiku / Small with word boundaries BEFORE generic provider names
    if re.search(r"\b(nano|micro|lite)\b", combined):
        return 4.0
    if re.search(r"\b(mini|flash|haiku|small)\b", combined):
        return 8.0

    # 6. Flagship / Large / Pro tiers (for open-weight equivalent comparison)
    if re.search(r"\b(opus|ultra|gpt-6|grok-4|o3-pro|o4-pro)\b", combined):
        return 200.0
    if re.search(r"\b(pro|max|large|sonnet|gpt-5|gpt-4|claude|gemini-3|gemini-4|o1|o3|o4|grok)\b", combined):
        return 70.0

    return 32.0

def fetch_models():
    url = "https://openrouter.ai/api/v1/models"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "TokenBench-AutoBuilder/2.1"}
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    models = []
    seen_slugs = set()
    for item in raw.get("data", []):
        model_id = item.get("id", "")
        raw_name = item.get("name", model_id)
        name = clean_model_name(raw_name, model_id)
        pricing = item.get("pricing") or {}
        try:
            prompt_per_tok = float(pricing.get("prompt", 0) or 0)
            completion_per_tok = float(pricing.get("completion", 0) or 0)
        except (ValueError, TypeError):
            continue

        input_1m = round(prompt_per_tok * 1_000_000, 4)
        output_1m = round(completion_per_tok * 1_000_000, 4)
        if input_1m < 0 or output_1m < 0:
            continue

        cache_read_1m = None
        raw_cache_read = pricing.get("input_cache_read")
        if raw_cache_read not in (None, ""):
            try:
                cr = round(float(raw_cache_read) * 1_000_000, 4)
                if 0 <= cr < input_1m:
                    cache_read_1m = cr
            except (ValueError, TypeError):
                pass

        context_length = int(item.get("context_length") or 4096)
        slug = slugify(model_id)
        if not slug or slug in seen_slugs:
            continue
        seen_slugs.add(slug)

        provider = clean_provider(model_id)
        raw_prov = model_id.split("/")[0].lstrip("~").lower() if "/" in model_id else "other"
        supports_batch = raw_prov in ("openai", "anthropic", "google", "mistralai", "x-ai", "deepseek")
        params_b = estimate_params_b(model_id, name)
        open_weight = is_open_weight(model_id, name)
        is_secondary = any(k in model_id.lower() for k in [":batch", ":free", "-image", "-audio", "-realtime", "guard", "safeguard"]) or model_id.startswith("~")

        if params_b >= 100:
            gpu_tier_idx = 3
        elif params_b >= 65:
            gpu_tier_idx = 2
        elif params_b >= 25:
            gpu_tier_idx = 1
        else:
            gpu_tier_idx = 0

        models.append({
            "id": model_id,
            "name": name,
            "slug": slug,
            "provider": provider,
            "raw_provider": raw_prov,
            "is_open_weight": open_weight,
            "is_secondary": is_secondary,
            "params_b": params_b,
            "vram_fp16": round(params_b * 2.2, 1),
            "vram_int8": round(params_b * 1.15, 1),
            "vram_int4": round(params_b * 0.65, 1),
            "input_1m": input_1m,
            "output_1m": output_1m,
            "cache_read_1m": cache_read_1m,
            "supports_batch": supports_batch,
            "blended_1m": round((input_1m * 0.7) + (output_1m * 0.3), 4),
            "context_length": context_length,
            "description": (item.get("description") or f"Live API token pricing, VRAM requirements, and Cloud GPU break-even analysis for {name}.")[:280],
            "gpu_tier_idx": gpu_tier_idx,
        })

    paid_models = [m for m in models if m["input_1m"] > 0 or m["output_1m"] > 0]

    # Interleave across major families so the top models represent OpenAI, Anthropic, Google, DeepSeek, Llama, Qwen, Mistral, xAI, etc.
    priority_families = [
        "openai", "anthropic", "google", "deepseek",
        "meta-llama", "qwen", "mistralai", "x-ai",
        "nvidia", "cohere", "z-ai", "moonshotai", "meta", "microsoft"
    ]

    flagship_exact = {
        "openai/gpt-5": 0, "openai/gpt-4o": 1, "openai/gpt-4.1": 2, "openai/gpt-4o-mini": 3,
        "openai/o3": 4, "openai/gpt-oss-120b": 5, "openai/gpt-5-mini": 6, "openai/gpt-4": 7,
        "anthropic/claude-sonnet-4.5": 0, "anthropic/claude-opus-4.5": 1, "anthropic/claude-haiku-4.5": 2,
        "anthropic/claude-sonnet-4.6": 3, "anthropic/claude-opus-4.6": 4, "anthropic/claude-sonnet-5": 5,
        "google/gemini-2.5-pro": 0, "google/gemini-2.5-flash": 1, "google/gemma-4-31b-it": 2,
        "google/gemma-3-27b-it": 3, "google/gemma-3-12b-it": 4,
        "deepseek/deepseek-chat": 0, "deepseek/deepseek-r1-0528": 1, "deepseek/deepseek-v3.2": 2,
        "deepseek/deepseek-chat-v3.1": 3,
        "meta-llama/llama-4-maverick": 0, "meta-llama/llama-4-scout": 1,
        "meta-llama/llama-3.3-70b-instruct": 2, "meta-llama/llama-3.1-70b-instruct": 3,
        "meta-llama/llama-3.1-8b-instruct": 4,
        "qwen/qwen3-32b": 0, "qwen/qwen-2.5-72b-instruct": 1, "qwen/qwen3-235b-a22b-2507": 2,
        "qwen/qwen-2.5-coder-32b-instruct": 3, "qwen/qwen3-14b": 4,
        "mistralai/mistral-large": 0, "mistralai/mistral-small-3.2-24b-instruct": 1,
        "mistralai/codestral-2508": 2, "mistralai/mixtral-8x22b-instruct": 3,
    }

    def within_family_key(m):
        mid = m["id"].lower()
        dated = bool(re.search(r"-\d{4}-\d{2}-\d{2}", mid))
        old_gen = "gpt-3.5" in mid or "0613" in mid
        flagship_rank = flagship_exact.get(mid, 100)
        return (
            1 if m["is_secondary"] else 0,
            flagship_rank,
            1 if old_gen else 0,
            1 if dated else 0,
            m["name"]
        )

    buckets = {fam: [] for fam in priority_families}
    other_bucket = []
    for m in paid_models:
        rp = m["raw_provider"]
        if rp in buckets:
            buckets[rp].append(m)
        else:
            other_bucket.append(m)

    for fam in buckets:
        buckets[fam].sort(key=within_family_key)
    other_bucket.sort(key=within_family_key)

    # Separate primary vs secondary (:batch / ~ alias) so primary models always come first
    interleaved_primary = []
    interleaved_secondary = []

    primary_buckets = [[m for m in buckets[f] if not m["is_secondary"]] for f in priority_families]
    primary_buckets.append([m for m in other_bucket if not m["is_secondary"]])

    max_len = max((len(b) for b in primary_buckets), default=0)
    for idx in range(max_len):
        for b in primary_buckets:
            if idx < len(b):
                interleaved_primary.append(b[idx])

    for f in priority_families:
        interleaved_secondary.extend([m for m in buckets[f] if m["is_secondary"]])
    interleaved_secondary.extend([m for m in other_bucket if m["is_secondary"]])

    return interleaved_primary + interleaved_secondary

def shared_head(title, description, canonical_url, config, json_ld=None):
    base_url = config["base_url"].rstrip("/")
    schema_tag = ""
    if json_ld:
        schema_tag = f'<script type="application/ld+json">{json.dumps(json_ld)}</script>'
    gsc = config.get("google_site_verification", "").strip()
    gsc_tag = f'<meta name="google-site-verification" content="{html.escape(gsc)}" />' if gsc else ""

    analytics = config.get("analytics") or {}
    analytics_tags = []
    gc_code = (analytics.get("goatcounter_code") or "").strip()
    if gc_code:
        analytics_tags.append(
            f'<script data-goatcounter="https://{html.escape(gc_code)}.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>'
        )
    cf_tok = (analytics.get("cloudflare_token") or "").strip()
    if cf_tok:
        analytics_tags.append(
            f'<script defer src="https://static.cloudflareinsights.com/beacon.min.js" data-cf-beacon=\'{json.dumps({"token": cf_tok})}\'></script>'
        )
    ga4_id = (analytics.get("ga4_measurement_id") or "").strip()
    if ga4_id:
        analytics_tags.append(
            f'<script async src="https://www.googletagmanager.com/gtag/js?id={html.escape(ga4_id)}"></script>'
            f'<script>window.dataLayer=window.dataLayer||[];function gtag(){{dataLayer.push(arguments);}}gtag("js",new Date());gtag("config","{html.escape(ga4_id)}");</script>'
        )
    analytics_html = "\n  ".join(analytics_tags)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)}</title>
  <meta name="description" content="{html.escape(description)}" />
  <link rel="canonical" href="{html.escape(canonical_url)}" />
  <link rel="icon" type="image/svg+xml" href="{base_url}/favicon.svg" />
  <meta property="og:site_name" content="{html.escape(config['site_name'])}" />
  <meta property="og:title" content="{html.escape(title)}" />
  <meta property="og:description" content="{html.escape(description)}" />
  <meta property="og:type" content="website" />
  <meta property="og:url" content="{html.escape(canonical_url)}" />
  <meta property="og:image" content="{base_url}/og-card.svg" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{html.escape(title)}" />
  <meta name="twitter:description" content="{html.escape(description)}" />
  <meta name="twitter:image" content="{base_url}/og-card.svg" />
  {gsc_tag}
  {schema_tag}
  {analytics_html}
  <style>
    :root {{
      --bg: #0b0f19;
      --card: #131b2e;
      --card-hover: #1a2540;
      --border: #23304f;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-green: #10b981;
      --accent-purple: #818cf8;
      --warn: #f59e0b;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      max-width: 100%;
      overflow-x: hidden;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .container {{ max-width: 1180px; margin: 0 auto; padding: 0 20px; width: 100%; }}
    header {{
      border-bottom: 1px solid var(--border);
      background: rgba(11, 15, 25, 0.92);
      position: sticky;
      top: 0;
      z-index: 50;
      backdrop-filter: blur(8px);
    }}
    .nav {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 14px 0;
      flex-wrap: wrap;
      gap: 12px;
    }}
    .brand {{
      font-size: 1.25rem;
      font-weight: 800;
      color: #fff;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .brand span {{ color: var(--accent); }}
    .nav-links {{ display: flex; gap: 16px; font-size: 0.92rem; align-items: center; flex-wrap: wrap; }}
    .btn-cta {{
      background: linear-gradient(135deg, #0284c7, #4f46e5);
      color: #fff !important;
      padding: 9px 16px;
      border-radius: 8px;
      font-weight: 600;
      display: inline-block;
      transition: transform 0.15s ease, opacity 0.15s ease;
      text-decoration: none !important;
      white-space: nowrap;
      border: none;
      cursor: pointer;
    }}
    .btn-cta:hover {{ transform: translateY(-1px); opacity: 0.95; }}
    .btn-green {{
      background: linear-gradient(135deg, #059669, #10b981);
    }}
    .btn-ghost {{
      background: rgba(56, 189, 248, 0.08);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 7px 12px;
      border-radius: 8px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .btn-ghost:hover {{
      border-color: var(--accent);
      color: #fff;
      background: rgba(56, 189, 248, 0.18);
    }}
    .share-row {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px dashed var(--border);
    }}
    .hero {{ padding: 38px 0 24px; }}
    .hero h1 {{ font-size: 2.15rem; line-height: 1.25; margin-bottom: 12px; color: #fff; word-break: break-word; }}
    .hero p {{ color: var(--muted); font-size: 1.05rem; max-width: 840px; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); gap: 20px; margin: 24px 0; }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr)); gap: 18px; margin: 24px 0; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px;
      min-width: 0;
    }}
    .card h2, .card h3 {{ color: #fff; margin-bottom: 10px; }}
    .badge {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 600;
      background: rgba(56, 189, 248, 0.15);
      color: var(--accent);
      margin-bottom: 10px;
    }}
    .badge-green {{
      background: rgba(16, 185, 129, 0.15);
      color: var(--accent-green);
    }}
    .badge-warn {{
      background: rgba(245, 158, 11, 0.15);
      color: var(--warn);
    }}
    .stat-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 10px 0;
      border-bottom: 1px solid var(--border);
      font-size: 0.94rem;
      flex-wrap: wrap;
    }}
    .stat-row:last-child {{ border-bottom: none; }}
    .price-big {{ font-size: 1.75rem; font-weight: 800; color: var(--accent-green); }}
    .slider-group {{ margin-bottom: 16px; }}
    .slider-group label {{ display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 6px; font-size: 0.92rem; gap: 8px; flex-wrap: wrap; }}
    input[type="range"] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}
    input[type="text"], input[type="number"], select {{
      width: 100%;
      padding: 10px 14px;
      background: #0b0f19;
      border: 1px solid var(--border);
      color: #fff;
      border-radius: 8px;
      font-size: 0.95rem;
    }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      margin-top: 12px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.91rem; min-width: 640px; }}
    th, td {{ padding: 12px 10px; text-align: left; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-weight: 600; background: rgba(255,255,255,0.02); white-space: nowrap; }}
    th.sortable {{ cursor: pointer; user-select: none; transition: color 0.15s ease; }}
    th.sortable:hover {{ color: var(--accent); }}
    tr:hover td {{ background: rgba(255,255,255,0.02); }}
    .filter-bar {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }}
    .filter-pill {{
      background: #0b0f19;
      border: 1px solid var(--border);
      color: var(--muted);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .filter-pill:hover, .filter-pill.active {{
      border-color: var(--accent);
      color: #fff;
      background: rgba(56, 189, 248, 0.15);
    }}
    .affiliate-box {{
      background: linear-gradient(135deg, rgba(14, 165, 233, 0.12), rgba(79, 70, 229, 0.12));
      border: 1px solid var(--accent);
      border-radius: 12px;
      padding: 20px;
      margin: 24px 0;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 16px;
    }}
    .notice-box {{
      background: rgba(245, 158, 11, 0.1);
      border: 1px solid rgba(245, 158, 11, 0.4);
      border-radius: 10px;
      padding: 14px 18px;
      margin-bottom: 20px;
      font-size: 0.92rem;
      color: #fde68a;
    }}
    .cmd-item {{ margin-bottom: 12px; }}
    .cmd-item:last-child {{ margin-bottom: 0; }}
    .cmd-label {{ font-size: 0.8rem; font-weight: 600; color: var(--muted); margin-bottom: 4px; }}
    .cmd-box {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      background: #070a12;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 12px;
    }}
    .cmd-box code {{
      color: #a5f3fc;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.84rem;
      overflow-x: auto;
      white-space: nowrap;
    }}
    .cmd-copy {{ flex-shrink: 0; padding: 5px 10px; font-size: 0.78rem; }}
    footer {{
      margin-top: 60px;
      border-top: 1px solid var(--border);
      padding: 32px 0;
      color: var(--muted);
      font-size: 0.88rem;
    }}
    @media (max-width: 768px) {{
      .container {{ padding: 0 14px; }}
      .hero {{ padding: 24px 0 16px; }}
      .hero h1 {{ font-size: 1.55rem; }}
      .hero p {{ font-size: 0.95rem; }}
      .nav {{ flex-direction: column; align-items: flex-start; gap: 10px; }}
      .nav-links {{ width: 100%; gap: 8px 12px; font-size: 0.84rem; }}
      .btn-cta {{ padding: 8px 12px; font-size: 0.84rem; white-space: normal; text-align: center; }}
      .card {{ padding: 16px; }}
      .grid-2, .grid-3 {{ grid-template-columns: 1fr; gap: 14px; }}
      table {{ min-width: 540px; font-size: 0.84rem; }}
      th, td {{ padding: 9px 8px; }}
    }}
  </style>
</head>
"""

def shared_nav(prefix="", config=None):
    runpod_url = config["affiliates"]["runpod"]["url"] if config else "#"
    return f"""<body>
<header>
  <div class="container nav">
    <a href="{prefix}index.html" class="brand">⚡ Token<span>Bench</span></a>
    <nav class="nav-links">
      <a href="{prefix}index.html">API Cost Calculator</a>
      <a href="{prefix}vram-electricity-calculator.html">VRAM &amp; Electricity Calculator</a>
      <a href="{prefix}gpu-cloud-pricing.html">Cloud GPU Rates</a>
      <a href="{prefix}benchmarks.html">2026 Benchmarks &amp; Guides</a>
      <a href="{prefix}index.html#comparisons">Model Comparisons</a>
      <a href="{html.escape(runpod_url)}" target="_blank" rel="nofollow sponsored" data-track-cta="nav_runpod" class="btn-cta">Rent Cloud GPUs (From $0.20/hr)</a>
    </nav>
  </div>
</header>
"""

def shared_footer(config, updated_str, prefix=""):
    sponsor_url = (config.get("sponsor_inquiry_url") or "https://github.com/stigla610/ai-cost-engine/issues").strip()
    return f"""<footer>
  <div class="container">
    <p><strong>{html.escape(config['site_name'])}</strong> — Automatically updated daily with live API pricing, VRAM calculators &amp; cloud GPU benchmarks. Last auto-sync: {updated_str}.</p>
    <p style="margin-top:8px;">Links to cloud GPU &amp; hardware providers include partner referral links at zero extra cost to you, keeping our calculators 100% free.</p>
    <p style="margin-top:8px;">
      <a href="{prefix}index.html">All AI Models</a> ·
      <a href="{prefix}directory.html">Full A-Z Model &amp; VRAM Directory</a> ·
      <a href="{prefix}vram-electricity-calculator.html">VRAM &amp; Local GPU Electricity Calculator</a> ·
      <a href="{prefix}gpu-cloud-pricing.html">Cloud GPU Price Directory</a> ·
      <a href="{prefix}benchmarks.html">2026 Benchmarks &amp; Guides</a> ·
      <a href="{prefix}tokenbench.py">Terminal GPU Checker CLI</a> ·
      <a href="{html.escape(sponsor_url)}" target="_blank" rel="noopener">📣 Sponsor a GPU Tier / Advertise</a> ·
      <a href="{prefix}sitemap.xml">XML Sitemap</a>
    </p>
  </div>
</footer>
<script>
  function copyCmd(btn) {{
    const cmd = btn.getAttribute('data-cmd') || '';
    if (!cmd) return;
    navigator.clipboard.writeText(cmd);
    const orig = btn.textContent;
    btn.textContent = '✅ Copied!';
    setTimeout(() => btn.textContent = orig, 1800);
  }}
  (function() {{
    document.addEventListener('click', function(e) {{
      const link = e.target && e.target.closest ? e.target.closest('a[rel*="sponsored"], a[data-track-cta]') : null;
      if (!link) return;
      const ctaId = link.getAttribute('data-track-cta') || link.hostname || 'affiliate';
      try {{
        const store = JSON.parse(localStorage.getItem('tb_cta_clicks') || '{{}}');
        store[ctaId] = (store[ctaId] || 0) + 1;
        localStorage.setItem('tb_cta_clicks', JSON.stringify(store));
      }} catch (_) {{}}
      if (window.goatcounter && typeof window.goatcounter.count === 'function') {{
        window.goatcounter.count({{ path: 'cta/' + ctaId, title: 'CTA: ' + ctaId, event: true }});
      }}
      if (typeof window.gtag === 'function') {{
        window.gtag('event', 'affiliate_click', {{ event_category: 'outbound', event_label: ctaId }});
      }}
    }});
  }})();
</script>
</body>
</html>
"""

def build_model_page(m, all_models, config, updated_str):
    base_url = config["base_url"].rstrip("/")
    canonical = f"{base_url}/models/{m['slug']}.html"
    gpu = config["gpu_tiers"][m["gpu_tier_idx"]]
    aff = config["affiliates"][gpu["provider_key"]]
    alt_key = "vastai" if gpu["provider_key"] != "vastai" else "runpod"
    alt_aff = config["affiliates"][alt_key]

    daily_gpu_cost = round(gpu["hourly_usd"] * 24, 2)
    blended = max(m["blended_1m"], 0.05)
    breakeven_m_tokens_day = round(daily_gpu_cost / blended, 1)
    in_max = min(500_000_000, max(50_000_000, int(((breakeven_m_tokens_day * 1.4) // 10 + 1) * 10_000_000)))
    out_max = max(20_000_000, int(in_max * 0.4))

    in_fmt = format_price(m["input_1m"])
    out_fmt = format_price(m["output_1m"])

    if m["is_open_weight"]:
        title = f"{m['name']} API Cost Calculator & Self-Host GPU Break-Even (2026)"
        desc = f"Calculate exact {m['name']} token costs ({in_fmt}/1M input, {out_fmt}/1M output), local VRAM requirements ({m['vram_int4']}GB Q4), and Cloud GPU self-hosting break-even."
        faq_q2 = f"When is it cheaper to self-host {m['name']} on a Cloud GPU?"
        faq_a2 = f"Renting a dedicated {gpu['name']} costs roughly ${gpu['hourly_usd']}/hour (${daily_gpu_cost}/day). If your workload exceeds {breakeven_m_tokens_day}M blended tokens per day, self-hosting {m['name']} on {aff['name']} can significantly reduce your monthly inference bill."
        weights_badge = '<span class="badge badge-green">Open-Weight / Self-Hostable</span>'
        vram_label = "VRAM Needed (4-Bit Q4 / FP16)"
        vram_link_text = f"{m['vram_int4']} GB / {m['vram_fp16']} GB →"
        gpu_row_label = f"24/7 Dedicated {html.escape(gpu['name'])} Self-Host Cost"
        verdict_win_prefix = f"Self-Hosting {html.escape(m['name'])} Wins"
    else:
        title = f"{m['name']} API Cost Calculator & Open-Weight GPU Break-Even (2026)"
        desc = f"Calculate exact {m['name']} API token costs ({in_fmt}/1M input, {out_fmt}/1M output) and compare against self-hosting an open-weight GPU alternative."
        faq_q2 = f"Can you self-host {m['name']} or switch to a Cloud GPU?"
        faq_a2 = f"{m['name']} is a proprietary API model, so its weights are not downloadable. However, if your API spend exceeds ${round(daily_gpu_cost * 30):,}/month (~{breakeven_m_tokens_day}M tokens/day), running an equivalent open-weight model (Llama, Qwen, or DeepSeek) on a dedicated {gpu['name']} (${gpu['hourly_usd']}/hr) on {aff['name']} can cut costs substantially."
        weights_badge = '<span class="badge badge-warn">Proprietary Cloud API</span>'
        vram_label = f"Open-Weight Eq. VRAM (~{m['params_b']:g}B Class)"
        vram_link_text = f"~{m['vram_int4']} GB Q4 Equivalent Guide →"
        gpu_row_label = f"24/7 {html.escape(gpu['name'])} (Open-Weight Alternative)"
        verdict_win_prefix = "Switching to Open-Weight GPU Wins"

    json_ld = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": f"How much does the {m['name']} API cost per 1M tokens?",
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": f"{m['name']} costs {in_fmt} per 1M input tokens and {out_fmt} per 1M output tokens, with a context window of {m['context_length']:,} tokens."
                }
            },
            {
                "@type": "Question",
                "name": faq_q2,
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": faq_a2
                }
            }
        ]
    }

    related = [x for x in all_models if x["slug"] != m["slug"] and not x["is_secondary"]][:8]
    related_links = "".join(
        f'<li><a href="{x["slug"]}.html">{html.escape(x["name"])} Cost Calculator ({format_price(x["input_1m"])}/1M in)</a></li>'
        for x in related
    )

    cache_val = m.get("cache_read_1m")
    if cache_val is not None and m["input_1m"] > 0:
        cache_fmt = format_price(cache_val)
        cache_pct_off = round((1.0 - (cache_val / m["input_1m"])) * 100)
        cache_row_html = (
            f'\n      <div class="stat-row">\n'
            f'        <span>Cached Input Price (per 1M tokens)</span>\n'
            f'        <strong style="color:var(--accent-green)">{cache_fmt} <small style="color:var(--muted);font-weight:400;">({cache_pct_off}% off input)</small></strong>\n'
            f'      </div>'
        )
        cache_slider_html = (
            '\n      <div class="slider-group">\n'
            '        <label><span>Prompt Cache Hit Rate (Live Cache Read)</span> <span id="cacheVal">0% (no caching)</span></label>\n'
            '        <input type="range" id="cacheSlider" min="0" max="90" step="5" value="0" oninput="recalc()" />\n'
            '      </div>'
        )
    else:
        cache_row_html = ""
        cache_slider_html = ""

    page = shared_head(title, desc, canonical, config, json_ld)
    page += shared_nav(prefix="../", config=config)
    page += f"""
<main class="container">
  <section class="hero">
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <span class="badge">{html.escape(m['provider'])} Model Pricing &amp; Calculator</span>
      {weights_badge}
    </div>
    <h1>{html.escape(m['name'])} API Cost Calculator</h1>
    <p>{html.escape(m['description'])}</p>
  </section>

  <div class="grid-2">
    <div class="card">
      <h2>Interactive Monthly Spend Estimator</h2>
      <p style="color:var(--muted);font-size:0.9rem;margin-bottom:16px;">Adjust sliders to calculate your daily and monthly bill for <strong>{html.escape(m['name'])}</strong>.</p>

      <div class="slider-group">
        <label><span>Input Tokens per Day</span> <span id="inVal">2,000,000</span></label>
        <input type="range" id="inSlider" min="100000" max="{in_max}" step="100000" value="2000000" oninput="recalc()" />
      </div>

      <div class="slider-group">
        <label><span>Output Tokens per Day</span> <span id="outVal">500,000</span></label>
        <input type="range" id="outSlider" min="50000" max="{out_max}" step="50000" value="500000" oninput="recalc()" />
      </div>{cache_slider_html}

      <div id="mixInfo" style="color:var(--muted);font-size:0.84rem;margin:-8px 0 14px;">Mix: 80% input / 20% output · Blended API rate: —</div>

      <div class="slider-group">
        <label><span>GPU Utilization (Active / Peak Headroom)</span> <span id="utilVal">100% (steady 24/7)</span></label>
        <input type="range" id="utilSlider" min="20" max="100" step="5" value="100" oninput="recalc()" />
      </div>

      <div class="slider-group">
        <label><span>Monthly Ops &amp; Infra Overhead</span> <span id="opsVal">$0/mo</span></label>
        <input type="range" id="opsSlider" min="0" max="1500" step="50" value="0" oninput="recalc()" />
      </div>

      <div class="stat-row">
        <span>Estimated Daily API Cost</span>
        <strong id="dailyCost">$0.00</strong>
      </div>
      <div class="stat-row">
        <span>Estimated Monthly API Cost (30 days)</span>
        <strong id="monthlyCost" class="price-big">$0.00</strong>
      </div>
      <div class="stat-row">
        <span>vs. Flat Coding Plans ($20 / $100 / $200)</span>
        <strong id="planCompare" style="font-size:0.88rem;">—</strong>
      </div>
      <div class="stat-row">
        <span>{gpu_row_label}<small id="gpuBreakdown" style="display:block;color:var(--muted);font-size:0.8rem;font-weight:400;"></small></span>
        <strong id="gpuMonthlyCost">${round(daily_gpu_cost * 30, 2):,.2f}/mo</strong>
      </div>
      <div class="stat-row">
        <span>Live Break-Even at Your Mix &amp; Util</span>
        <strong id="liveBreakeven">—</strong>
      </div>
      <div id="verdictBox" style="margin-top:16px;padding:12px;border-radius:8px;background:rgba(16,185,129,0.12);border:1px solid var(--accent-green);font-size:0.92rem;"></div>
      <div class="share-row">
        <button type="button" class="btn-ghost" onclick="copyCalcLink(this)">🔗 Copy Shareable Link</button>
        <button type="button" class="btn-ghost" onclick="copyMarkdown(this)">📋 Copy Markdown (Reddit / GitHub)</button>
      </div>
    </div>

    <div class="card">
      <h2>Official Token Pricing &amp; Specs</h2>
      <div class="stat-row">
        <span>Model ID</span>
        <code>{html.escape(m['id'])}</code>
      </div>
      <div class="stat-row">
        <span>Provider</span>
        <strong>{html.escape(m['provider'])}</strong>
      </div>
      <div class="stat-row">
        <span>Weight Availability</span>
        <strong>{"Open-Weight (Downloadable GGUF / Safetensors)" if m["is_open_weight"] else "Proprietary Cloud API (Closed Weights)"}</strong>
      </div>
      <div class="stat-row">
        <span>Input Price (per 1M tokens)</span>
        <strong>{in_fmt}</strong>
      </div>{cache_row_html}
      <div class="stat-row">
        <span>Output Price (per 1M tokens)</span>
        <strong>{out_fmt}</strong>
      </div>
      <div class="stat-row">
        <span>Max Context Window</span>
        <strong>{m['context_length']:,} tokens</strong>
      </div>
      <div class="stat-row">
        <span>{vram_label}</span>
        <strong><a href="../vram/{m['slug']}-vram-requirements.html">{vram_link_text}</a></strong>
      </div>
      <div class="stat-row">
        <span>API vs. GPU Daily Break-Even</span>
        <strong>~{breakeven_m_tokens_day}M tokens/day</strong>
      </div>

      <div style="margin-top:20px;display:flex;gap:12px;flex-wrap:wrap;">
        <a href="{html.escape(aff['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="model_{gpu['provider_key']}" class="btn-cta">{html.escape(aff['cta_text'])}</a>
        <a href="{html.escape(alt_aff['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="model_{alt_key}" class="btn-cta btn-green">{html.escape(alt_aff['cta_text'])}</a>
      </div>
    </div>
  </div>

  <div class="affiliate-box">
    <div>
      <span class="badge badge-green">{html.escape(aff['badge'])}</span>
      <h3>Stop Overpaying for High-Volume AI Inference</h3>
      <p style="color:var(--muted);max-width:700px;">{"Running " + html.escape(m['name']) + " at scale? Deploy pre-configured vLLM or Ollama pods on dedicated H100, A100, or RTX 4090 GPUs by the second." if m["is_open_weight"] else "Spending heavily on " + html.escape(m['name']) + " API calls? Benchmark open-weight alternatives (Llama 4, Qwen 3, DeepSeek V3/R1) on dedicated H100, A100, or RTX 4090 GPUs from $0.20/hr."}</p>
    </div>
    <a href="{html.escape(aff['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="model_banner_{gpu['provider_key']}" class="btn-cta">{html.escape(aff['cta_text'])} →</a>
  </div>
  {render_deploy_card(m, config)}
  <div class="card" style="margin-top:24px;">
    <h2>Compare {html.escape(m['name'])} With Other Popular Models</h2>
    <ul style="margin-top:12px;padding-left:20px;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%, 260px),1fr));gap:8px;">
      {related_links}
    </ul>
  </div>
</main>
<script>
  const MODEL_NAME = {json.dumps(m['name'])};
  const CANONICAL_URL = {json.dumps(canonical)};
  const IN_RATE = {m['input_1m']};
  const CACHE_READ_RATE = {cache_val if cache_val is not None else 'null'};
  const OUT_RATE = {m['output_1m']};
  const GPU_HOURLY = {gpu['hourly_usd']};
  const GPU_MONTHLY = {round(daily_gpu_cost * 30, 2)};
  const IS_OPEN = {"true" if m["is_open_weight"] else "false"};
  function initFromParams() {{
    const p = new URLSearchParams(window.location.search);
    if (p.get('in')) document.getElementById('inSlider').value = p.get('in');
    if (p.get('out')) document.getElementById('outSlider').value = p.get('out');
    const cacheEl = document.getElementById('cacheSlider');
    if (cacheEl && p.get('cache')) cacheEl.value = p.get('cache');
    if (p.get('util')) document.getElementById('utilSlider').value = p.get('util');
    if (p.get('ops')) document.getElementById('opsSlider').value = p.get('ops');
    recalc();
  }}
  function recalc() {{
    const inTok = parseFloat(document.getElementById('inSlider').value);
    const outTok = parseFloat(document.getElementById('outSlider').value);
    const cacheEl = document.getElementById('cacheSlider');
    const cachePct = (cacheEl && CACHE_READ_RATE !== null) ? parseFloat(cacheEl.value) : 0;
    const utilPct = parseFloat(document.getElementById('utilSlider').value);
    const opsMo = parseFloat(document.getElementById('opsSlider').value);
    document.getElementById('inVal').textContent = inTok.toLocaleString();
    document.getElementById('outVal').textContent = outTok.toLocaleString();

    if (cacheEl && CACHE_READ_RATE !== null) {{
      document.getElementById('cacheVal').textContent = cachePct > 0
        ? `${{cachePct}}% hit ($${{CACHE_READ_RATE.toFixed(4).replace(/\\.?0+$/, '')}}/1M cached)`
        : '0% (no caching)';
    }}
    const effInRate = (CACHE_READ_RATE !== null && cachePct > 0)
      ? ((1 - cachePct / 100) * IN_RATE) + ((cachePct / 100) * CACHE_READ_RATE)
      : IN_RATE;

    const totalTok = Math.max(1, inTok + outTok);
    const inPct = Math.round((inTok / totalTok) * 100);
    const outPct = 100 - inPct;
    const blendedRate = ((inTok * effInRate) + (outTok * OUT_RATE)) / totalTok;
    document.getElementById('mixInfo').textContent = `Mix: ${{inPct}}% input / ${{outPct}}% output · Blended API rate: $${{blendedRate.toFixed(2)}}/1M tokens` + (cachePct > 0 ? ` (${{cachePct}}% cached)` : '');

    const effActiveHr = GPU_HOURLY / (utilPct / 100);
    const adjGpuMonthly = (GPU_MONTHLY / (utilPct / 100)) + opsMo;
    document.getElementById('utilVal').textContent = utilPct === 100
      ? `100% (steady 24/7 · $${{GPU_HOURLY.toFixed(2)}}/hr)`
      : `${{utilPct}}% (${{(100 / utilPct).toFixed(1)}}× peak headroom · $${{effActiveHr.toFixed(2)}}/active hr)`;
    document.getElementById('opsVal').textContent = opsMo > 0
      ? `$${{opsMo.toLocaleString()}}/mo (drivers, scaling, storage)`
      : '$0/mo';

    const daily = ((inTok / 1e6) * effInRate) + ((outTok / 1e6) * OUT_RATE);
    const monthly = daily * 30;
    document.getElementById('dailyCost').textContent = '$' + daily.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
    document.getElementById('monthlyCost').textContent = '$' + monthly.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}});

    const planEl = document.getElementById('planCompare');
    if (planEl) {{
      if (monthly < 20) {{
        planEl.innerHTML = `<span style="color:var(--accent-green)">API saves $${{(20 - monthly).toFixed(2)}}/mo vs $20 Pro plan</span>`;
      }} else if (monthly < 100) {{
        planEl.textContent = `$${{(monthly - 20).toFixed(2)}} above $20 plan · cheaper than $100 tier`;
      }} else if (monthly < 200) {{
        planEl.textContent = `$${{(monthly - 100).toFixed(2)}} above $100 tier · cheaper than $200 tier`;
      }} else {{
        planEl.innerHTML = `<span style="color:var(--warn)">Exceeds $200/mo plan — check GPU break-even</span>`;
      }}
    }}

    document.getElementById('gpuMonthlyCost').textContent = '$' + adjGpuMonthly.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}}) + '/mo';
    document.getElementById('gpuBreakdown').textContent = (utilPct === 100 && opsMo === 0)
      ? `1× dedicated GPU 24/7 @ $${{GPU_HOURLY.toFixed(2)}}/hr`
      : `$${{Math.round(GPU_MONTHLY).toLocaleString()}} base ÷ ${{utilPct}}% util + $${{opsMo.toLocaleString()}} ops`;

    const liveBeM = blendedRate > 0 ? ((adjGpuMonthly / 30) / blendedRate) : 0;
    document.getElementById('liveBreakeven').textContent = blendedRate > 0
      ? `~${{liveBeM.toFixed(1)}}M tokens/day`
      : 'Free / $0 API';

    const verdict = document.getElementById('verdictBox');
    if (monthly > adjGpuMonthly) {{
      const save = Math.round(monthly - adjGpuMonthly).toLocaleString();
      if (IS_OPEN) {{
        verdict.innerHTML = '💡 <strong>{verdict_win_prefix}:</strong> Even after ' + utilPct + '% utilization &amp; $' + opsMo.toLocaleString() + '/mo ops, renting a dedicated Cloud GPU saves roughly <strong>$' + save + '/month</strong> vs. API billing.';
      }} else {{
        verdict.innerHTML = '💡 <strong>{verdict_win_prefix}:</strong> Even after ' + utilPct + '% utilization &amp; $' + opsMo.toLocaleString() + '/mo ops, migrating high-volume tasks to a self-hosted open-weight equivalent (Llama / Qwen / DeepSeek) can save roughly <strong>$' + save + '/month</strong>.';
      }}
    }} else {{
      verdict.innerHTML = '✅ <strong>Pay-Per-Token API Wins:</strong> At this volume (' + utilPct + '% GPU utilization, $' + opsMo.toLocaleString() + '/mo ops), pay-per-token API or scale-to-zero Serverless GPUs are cheaper than a dedicated GPU instance.';
    }}
  }}
  function copyCalcLink(btn) {{
    const inTok = document.getElementById('inSlider').value;
    const outTok = document.getElementById('outSlider').value;
    const cacheEl = document.getElementById('cacheSlider');
    const cache = (cacheEl && CACHE_READ_RATE !== null) ? cacheEl.value : '0';
    const util = document.getElementById('utilSlider').value;
    const ops = document.getElementById('opsSlider').value;
    const url = CANONICAL_URL + '?in=' + inTok + '&out=' + outTok + (cache !== '0' ? '&cache=' + cache : '') + '&util=' + util + '&ops=' + ops;
    navigator.clipboard.writeText(url);
    const orig = btn.textContent;
    btn.textContent = '✅ Link Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  }}
  function copyMarkdown(btn) {{
    const inRaw = document.getElementById('inSlider').value;
    const outRaw = document.getElementById('outSlider').value;
    const cacheEl = document.getElementById('cacheSlider');
    const cache = (cacheEl && CACHE_READ_RATE !== null) ? cacheEl.value : '0';
    const util = document.getElementById('utilSlider').value;
    const ops = document.getElementById('opsSlider').value;
    const inTok = parseFloat(inRaw).toLocaleString();
    const outTok = parseFloat(outRaw).toLocaleString();
    const monthly = document.getElementById('monthlyCost').textContent;
    const gpuMo = document.getElementById('gpuMonthlyCost').textContent;
    const cacheTxt = cache !== '0' ? `, ${{cache}}% cached` : '';
    const cacheParam = cache !== '0' ? `&cache=${{cache}}` : '';
    const md = `**${{MODEL_NAME}} Cost Estimate** (${{inTok}} in / ${{outTok}} out per day${{cacheTxt}} @ ${{util}}% util, $${{ops}}/mo ops): **${{monthly}}** API vs **${{gpuMo}}** on Cloud GPU — [Calculate on TokenBench](${{CANONICAL_URL}}?in=${{inRaw}}&out=${{outRaw}}${{cacheParam}}&util=${{util}}&ops=${{ops}})`;
    navigator.clipboard.writeText(md);
    const orig = btn.textContent;
    btn.textContent = '✅ Markdown Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  }}
  initFromParams();
</script>
"""
    page += shared_footer(config, updated_str, prefix="../")
    return page

def build_vram_page(m, all_models, config, updated_str):
    base_url = config["base_url"].rstrip("/")
    vram_slug = f"{m['slug']}-vram-requirements"
    canonical = f"{base_url}/vram/{vram_slug}.html"
    gpu = config["gpu_tiers"][m["gpu_tier_idx"]]
    aff_runpod = config["affiliates"]["runpod"]
    aff_vast = config["affiliates"]["vastai"]

    in_fmt = format_price(m["input_1m"])
    out_fmt = format_price(m["output_1m"])
    slider_max = max(192, int((m["vram_fp16"] // 32 + 2) * 32))

    # Build 8 related VRAM guide links (4 closest-size open-weight + 4 top popular models)
    open_candidates = [x for x in all_models if x["is_open_weight"] and not x["is_secondary"] and x["slug"] != m["slug"]]
    closest_open = sorted(open_candidates, key=lambda x: (abs(x["params_b"] - m["params_b"]), x["blended_1m"]))
    related_vram = []
    seen_rel = set()
    for x in closest_open[:4]:
        related_vram.append(x)
        seen_rel.add(x["slug"])
    for x in all_models:
        if len(related_vram) >= 8:
            break
        if x["slug"] == m["slug"] or x["slug"] in seen_rel or x["is_secondary"]:
            continue
        related_vram.append(x)
        seen_rel.add(x["slug"])
    related_vram_cards = "".join(
        f'<a href="{x["slug"]}-vram-requirements.html" class="card" style="display:block;padding:12px 16px;text-decoration:none;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;"><strong style="color:#fff;font-size:0.92rem;">{html.escape(x["name"])}</strong>'
        f'<span class="badge {"badge-green" if x["is_open_weight"] else "badge-warn"}" style="margin:0;font-size:0.68rem;">{"Open" if x["is_open_weight"] else "API Eq."}</span></div>'
        f'<div style="color:var(--muted);font-size:0.8rem;margin-top:4px;">~{x["params_b"]:g}B · Q4: {x["vram_int4"]} GB · FP16: {x["vram_fp16"]} GB →</div></a>'
        for x in related_vram
    )

    if m["is_open_weight"]:
        title = f"{m['name']} VRAM Requirements & GPU Hardware Calculator (FP16, Q8, Q4)"
        desc = f"How much VRAM do you need to run {m['name']} locally? See exact memory requirements for FP16 ({m['vram_fp16']} GB), 8-bit ({m['vram_int8']} GB), and 4-bit GGUF/AWQ ({m['vram_int4']} GB) plus Cloud GPU rental costs."
        hero_h1 = f"{html.escape(m['name'])} VRAM Requirements &amp; GPU Guide"
        hero_p = f"Find out if your local GPU can run <strong>{html.escape(m['name'])}</strong> (~{m['params_b']:g}B parameters) in FP16, 8-bit, or 4-bit GGUF/EXL2/AWQ quantization—or rent the exact Cloud GPU needed from ${gpu['hourly_usd']}/hr."
        notice_html = ""
        card1_title = f"VRAM Required by Quantization Level (~{m['params_b']:g}B Params)"
        card2_title = f"Can My Local GPU Run {html.escape(m['name'])}?"
        faq_a = f"Running {m['name']} (~{m['params_b']:g}B parameters) requires approximately {m['vram_fp16']} GB VRAM in 16-bit (FP16/BF16), {m['vram_int8']} GB VRAM in 8-bit (Q8_0) quantization, and {m['vram_int4']} GB VRAM in 4-bit (Q4_K_M / AWQ) quantization including KV cache overhead."
    else:
        alt_models = []
        seen_provs = set()
        for cand in closest_open:
            if cand["raw_provider"] in seen_provs:
                continue
            alt_models.append(cand)
            seen_provs.add(cand["raw_provider"])
            if len(alt_models) >= 3:
                break
        alt_links_html = " · ".join(
            f'<a href="{a["slug"]}-vram-requirements.html" style="color:#fff;text-decoration:underline;"><strong>{html.escape(a["name"])}</strong> ({a["vram_int4"]} GB Q4)</a>'
            for a in alt_models
        )
        alt_block = f'<div style="margin-top:8px;">Closest open-weight alternatives you can self-host: {alt_links_html}</div>' if alt_models else ""
        title = f"Can You Run {m['name']} Locally? VRAM Equivalent & Open-Weight Alternatives"
        desc = f"{m['name']} is a proprietary Cloud API. See the exact GPU VRAM required ({m['vram_int4']} GB Q4 / {m['vram_fp16']} GB FP16) to run an equivalent ~{m['params_b']:g}B open-weight alternative locally or on RunPod/Vast.ai."
        hero_h1 = f"{html.escape(m['name'])}: Local VRAM Equivalent &amp; Self-Hosting Guide"
        hero_p = f"<strong>{html.escape(m['name'])}</strong> is a closed-weight commercial API hosted by {html.escape(m['provider'])}. Below are the exact VRAM specifications needed to self-host a comparable <strong>~{m['params_b']:g}B-class open-weight LLM</strong> (such as Meta Llama, Qwen, Mistral, or DeepSeek) in FP16, Q8, or Q4 quantization."
        notice_html = f"""
  <div class="notice-box">
    <strong>ℹ️ Closed-Weight API Notice:</strong> {html.escape(m['name'])} weights are proprietary to {html.escape(m['provider'])} and cannot be downloaded as local GGUF/Safetensors files. The calculator below shows the hardware and VRAM required to run an <strong>equivalent ~{m['params_b']:g}B parameter open-weight alternative</strong> locally or on a dedicated Cloud GPU.
    {alt_block}
    <div style="margin-top:12px;">
      <a href="{html.escape(aff_runpod['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="vram_notice_runpod" class="btn-cta">Deploy Open-Weight Equivalent on {html.escape(gpu['name'])} (${gpu['hourly_usd']:.2f}/hr) →</a>
    </div>
  </div>"""
        card1_title = f"Equivalent Open-Weight VRAM (~{m['params_b']:g}B Class Model)"
        card2_title = f"Can My GPU Run a ~{m['params_b']:g}B Open-Weight Alternative?"
        faq_a = f"{m['name']} is a closed-source API and cannot be downloaded directly. To run a comparable ~{m['params_b']:g}B parameter open-weight model locally, you need roughly {m['vram_fp16']} GB VRAM in FP16, {m['vram_int8']} GB VRAM in 8-bit (Q8_0), or {m['vram_int4']} GB VRAM in 4-bit (Q4_K_M / AWQ) quantization."

    json_ld = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": f"How much VRAM is needed to run {m['name']} or an open-weight equivalent?",
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": faq_a
                }
            }
        ]
    }

    page = shared_head(title, desc, canonical, config, json_ld)
    page += shared_nav(prefix="../", config=config)
    page += f"""
<main class="container">
  <section class="hero">
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <span class="badge">LLM VRAM &amp; Hardware Calculator</span>
      {'<span class="badge badge-green">Open-Weight Model</span>' if m["is_open_weight"] else '<span class="badge badge-warn">Proprietary API · Open-Weight Equivalent</span>'}
    </div>
    <h1>{hero_h1}</h1>
    <p>{hero_p}</p>
  </section>
  {notice_html}
  <div class="grid-2">
    <div class="card">
      <h2>{card1_title}</h2>
      <div class="stat-row">
        <span>Estimated Parameter Class</span>
        <strong>~{m['params_b']:g}B Parameters</strong>
      </div>
      <div class="stat-row">
        <span>16-Bit Full Precision (FP16 / BF16)</span>
        <strong>{m['vram_fp16']} GB VRAM</strong>
      </div>
      <div class="stat-row">
        <span>8-Bit Quantization (Q8_0 / FP8)</span>
        <strong>{m['vram_int8']} GB VRAM</strong>
      </div>
      <div class="stat-row">
        <span>4-Bit Quantization (Q4_K_M / AWQ / EXL2)</span>
        <strong style="color:var(--accent-green)">{m['vram_int4']} GB VRAM</strong>
      </div>
      <div class="stat-row">
        <span>Recommended Cloud GPU</span>
        <strong>{html.escape(gpu['name'])} (${gpu['hourly_usd']}/hr)</strong>
      </div>
      <div class="stat-row">
        <span>Cloud API Token Pricing</span>
        <strong><a href="../models/{m['slug']}.html">{in_fmt}/1M In · {out_fmt}/1M Out →</a></strong>
      </div>
      <div style="margin-top:20px;display:flex;gap:12px;flex-wrap:wrap;">
        <a href="{html.escape(aff_runpod['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="vram_runpod" class="btn-cta">{html.escape(aff_runpod['cta_text'])}</a>
        <a href="{html.escape(aff_vast['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="vram_vastai" class="btn-cta btn-green">{html.escape(aff_vast['cta_text'])}</a>
      </div>
    </div>

    <div class="card">
      <h2>{card2_title}</h2>
      <p style="color:var(--muted);font-size:0.86rem;margin-bottom:10px;">Quick-select your hardware preset or drag the slider:</p>
      <div class="filter-bar" style="margin-bottom:12px;">
        <button type="button" class="filter-pill" onclick="setGpuVram(16)">RTX 4060 Ti (16GB)</button>
        <button type="button" class="filter-pill" onclick="setGpuVram(24)">RTX 3090/4090 (24GB)</button>
        <button type="button" class="filter-pill" onclick="setGpuVram(32)">RTX 5090 (32GB)</button>
        <button type="button" class="filter-pill" onclick="setGpuVram(48)">2x 3090 / A6000 (48GB)</button>
        <button type="button" class="filter-pill" onclick="setGpuVram(64)">Mac Studio (64GB)</button>
        <button type="button" class="filter-pill" onclick="setGpuVram(80)">A100 / H100 (80GB)</button>
        <button type="button" class="filter-pill" onclick="setGpuVram(192)">Mac Ultra / 2x H100 (192GB)</button>
      </div>
      <div class="slider-group">
        <label><span>Select Your Local GPU VRAM</span> <span id="myVramLabel">24 GB VRAM</span></label>
        <input type="range" id="myVram" min="8" max="{slider_max}" step="8" value="24" oninput="checkVram()" />
      </div>
      <div id="vramVerdict" style="margin-top:16px;padding:14px;border-radius:8px;background:rgba(56,189,248,0.12);border:1px solid var(--accent);"></div>
      <p style="color:var(--muted);font-size:0.88rem;margin-top:14px;">Don't have enough local VRAM? Rent a pre-configured Ollama / vLLM PyTorch pod on RunPod or Vast.ai in 30 seconds with zero upfront hardware cost.</p>
      <div class="share-row">
        <button type="button" class="btn-ghost" onclick="copyVramLink(this)">🔗 Copy Hardware Check Link</button>
        <button type="button" class="btn-ghost" onclick="copyVramMd(this)">📋 Copy Markdown for Reddit / GitHub</button>
      </div>
    </div>
  </div>
  {render_deploy_card(m, config)}
  {render_hardware_buy_card(m, config)}
  <div class="card" style="margin-top:24px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
      <h2 style="margin-bottom:0;">Related LLM VRAM &amp; Self-Hosting Guides</h2>
      <a href="../directory.html#vram-guides" style="font-size:0.86rem;">Browse All VRAM Guides →</a>
    </div>
    <div class="grid-2" style="margin:0;gap:12px;">
      {related_vram_cards}
    </div>
  </div>
</main>
<script>
  const MODEL_NAME = {json.dumps(m['name'])};
  const CANONICAL_URL = {json.dumps(canonical)};
  const FP16 = {m['vram_fp16']};
  const INT8 = {m['vram_int8']};
  const INT4 = {m['vram_int4']};
  const GPU_NAME = {json.dumps(gpu['name'])};
  const GPU_RATE = {gpu['hourly_usd']};
  const RUNPOD_URL = {json.dumps(aff_runpod['url'])};
  const VAST_URL = {json.dumps(aff_vast['url'])};
  function setGpuVram(val) {{
    const slider = document.getElementById('myVram');
    if (val > parseFloat(slider.max)) slider.max = val;
    slider.value = val;
    checkVram();
  }}
  function checkVram() {{
    const v = parseFloat(document.getElementById('myVram').value);
    document.getElementById('myVramLabel').textContent = v + ' GB VRAM';
    const box = document.getElementById('vramVerdict');
    if (v >= FP16) {{
      box.style.background = 'rgba(16,185,129,0.12)';
      box.style.borderColor = 'var(--accent-green)';
      box.innerHTML = '✅ <strong>Full Speed (FP16 / BF16):</strong> ' + v + ' GB VRAM can run this model class at full 16-bit precision (' + FP16 + ' GB needed) with generous KV-cache context headroom.';
    }} else if (v >= INT8) {{
      box.style.background = 'rgba(16,185,129,0.10)';
      box.style.borderColor = 'var(--accent-green)';
      box.innerHTML = '🟢 <strong>Near-Lossless 8-Bit (Q8_0 / FP8):</strong> ' + v + ' GB VRAM comfortably runs 8-bit quantization (' + INT8 + ' GB needed) or 4-bit quantization (' + INT4 + ' GB needed) with large context windows.'
        + '<div style="margin-top:8px;font-size:0.86rem;"><a href="' + RUNPOD_URL + '" target="_blank" rel="nofollow sponsored" data-track-cta="vram_verdict_upgrade_runpod">Rent ' + GPU_NAME + ' ($' + GPU_RATE.toFixed(2) + '/hr) on RunPod for full FP16 / 128K context →</a></div>';
    }} else if (v >= INT4) {{
      box.style.background = 'rgba(56,189,248,0.12)';
      box.style.borderColor = 'var(--accent)';
      box.innerHTML = '⚡ <strong>Runs 4-Bit Quantized (Q4_K_M / AWQ):</strong> ' + v + ' GB VRAM can run this model class using 4-bit quantization (' + INT4 + ' GB needed). For 8-bit (' + INT8 + ' GB) or full FP16 (' + FP16 + ' GB), cloud GPUs give full headroom.'
        + '<div style="margin-top:8px;font-size:0.86rem;"><a href="' + RUNPOD_URL + '" target="_blank" rel="nofollow sponsored" data-track-cta="vram_verdict_upgrade_runpod">Rent ' + GPU_NAME + ' ($' + GPU_RATE.toFixed(2) + '/hr) on RunPod for full FP16 / 128K context →</a></div>';
    }} else {{
      box.style.background = 'rgba(245,158,11,0.12)';
      box.style.borderColor = 'var(--warn)';
      box.innerHTML = '❌ <strong>Not Enough Local VRAM:</strong> Even 4-bit quantization requires ~' + INT4 + ' GB VRAM (you selected ' + v + ' GB). Rent a pre-configured Cloud GPU for pennies per hour instead of buying expensive hardware:'
        + '<div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap;">'
        + '<a href="' + RUNPOD_URL + '" target="_blank" rel="nofollow sponsored" data-track-cta="vram_verdict_runpod" class="btn-cta">Rent ' + GPU_NAME + ' ($' + GPU_RATE.toFixed(2) + '/hr) on RunPod →</a>'
        + '<a href="' + VAST_URL + '" target="_blank" rel="nofollow sponsored" data-track-cta="vram_verdict_vastai" class="btn-cta btn-green">Rent GPUs on Vast.ai (Save up to 70%) →</a>'
        + '</div>';
    }}
  }}
  function copyVramLink(btn) {{
    const v = document.getElementById('myVram').value;
    navigator.clipboard.writeText(CANONICAL_URL + '?vram=' + v);
    const orig = btn.textContent;
    btn.textContent = '✅ Link Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  }}
  function copyVramMd(btn) {{
    const v = document.getElementById('myVram').value;
    const md = `**${{MODEL_NAME}} VRAM Requirements**: Q4: **${{INT4}} GB** · Q8: **${{INT8}} GB** · FP16: **${{FP16}} GB** — [Check GPU compatibility on TokenBench](${{CANONICAL_URL}}?vram=${{v}})`;
    navigator.clipboard.writeText(md);
    const orig = btn.textContent;
    btn.textContent = '✅ Markdown Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  }}
  (function() {{
    const p = new URLSearchParams(window.location.search);
    if (p.get('vram')) setGpuVram(parseFloat(p.get('vram')));
    else checkVram();
  }})();
</script>
"""
    page += shared_footer(config, updated_str, prefix="../")
    return vram_slug, page

def build_vram_hub_page(models, config, updated_str):
    base_url = config["base_url"].rstrip("/")
    canonical = f"{base_url}/vram-electricity-calculator.html"
    title = "LLM VRAM & GPU Power Calculator (2026): GGUF, ExLlamaV2, vLLM & Cloud Break-Even"
    desc = "Check which open-weight LLMs fit your NVIDIA, AMD, or Apple Silicon GPU in FP16, Q8, Q6 & Q4 (GGUF, EXL2, AWQ, vLLM), estimate tok/s speed & home electricity ($/kWh) vs Cloud GPUs."

    aff_runpod = config["affiliates"]["runpod"]
    aff_vast = config["affiliates"]["vastai"]

    json_ld = {
        "@context": "https://schema.org",
        "@type": "WebApplication",
        "name": "TokenBench LLM VRAM & GPU Electricity Calculator",
        "url": canonical,
        "applicationCategory": "DeveloperApplication",
        "operatingSystem": "All",
        "description": desc,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}
    }

    # Feature genuinely open-weight models first in the VRAM directory grid
    open_models = [m for m in models if m["is_open_weight"] and not m["is_secondary"]]
    other_models = [m for m in models if not m["is_open_weight"] and not m["is_secondary"]]
    featured_vram_models = (open_models + other_models)[:96]

    open_models_json = json.dumps([
        {
            "name": m["name"],
            "slug": m["slug"],
            "paramsB": m["params_b"],
            "ctx": m["context_length"],
            "ollama": get_deploy_commands(m, base_url)["ollama_cmd"],
        }
        for m in open_models[:120]
    ])

    vram_links = "".join(
        f'<a href="vram/{m["slug"]}-vram-requirements.html" class="card" style="display:block;padding:14px 18px;text-decoration:none;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;"><strong style="color:#fff;">{html.escape(m["name"])}</strong>'
        f'<span class="badge {"badge-green" if m["is_open_weight"] else "badge-warn"}" style="margin:0;font-size:0.7rem;">{"Open-Weight" if m["is_open_weight"] else "API Eq."}</span></div>'
        f'<div style="color:var(--muted);font-size:0.84rem;margin-top:6px;">~{m["params_b"]:g}B · 4-bit: {m["vram_int4"]} GB · FP16: {m["vram_fp16"]} GB →</div></a>'
        for m in featured_vram_models
    )

    page = shared_head(title, desc, canonical, config, json_ld=json_ld)
    page += shared_nav(prefix="", config=config)
    page += f"""
<main class="container">
  <section class="hero">
    <span class="badge">VRAM, Tokens/Sec &amp; Power Bill Calculator</span>
    <h1>LLM VRAM &amp; Home GPU Electricity vs. Cloud Calculator</h1>
    <p>Pick your exact GPU or Apple Silicon Mac to see which open-weight LLMs fit (with KV cache math &amp; estimated tok/s), or calculate your home electricity bill vs. Cloud GPUs.</p>
  </section>

  <div class="card" id="myHardwarePicker" style="margin-bottom:24px;border-color:rgba(56,189,248,0.45);">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
      <div>
        <span class="badge badge-green" style="margin-bottom:4px;">Hardware-First Local LLM Ranker</span>
        <h2 style="margin-bottom:2px;">What Open-Weight LLMs Fit My Machine?</h2>
      </div>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <button type="button" class="btn-ghost" onclick="detectBrowserGpu()">🔍 Detect Browser GPU</button>
        <span id="hwDetectStatus" style="font-size:0.82rem;color:var(--muted);"></span>
      </div>
    </div>
    <div class="grid-3" style="margin:12px 0;">
      <div>
        <label style="display:block;font-size:0.84rem;font-weight:600;color:var(--muted);margin-bottom:6px;">Your GPU / Apple Silicon Machine</label>
        <select id="hwPresetSelect" onchange="renderHardwareFits()"></select>
      </div>
      <div>
        <label style="display:block;font-size:0.84rem;font-weight:600;color:var(--muted);margin-bottom:6px;">Target Context Window</label>
        <select id="hwCtxSelect" onchange="renderHardwareFits()">
          <option value="8192" selected>8,192 tokens (8K)</option>
          <option value="16384">16,384 tokens (16K)</option>
          <option value="32768">32,768 tokens (32K)</option>
          <option value="65536">65,536 tokens (64K)</option>
          <option value="131072">131,072 tokens (128K)</option>
        </select>
      </div>
      <div>
        <label style="display:block;font-size:0.84rem;font-weight:600;color:var(--muted);margin-bottom:6px;">Filter Models</label>
        <input type="text" id="hwSearchInput" placeholder="e.g. qwen, llama, deepseek, gemma..." oninput="renderHardwareFits()" />
      </div>
    </div>
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
      <div id="hwSummary" style="font-size:0.9rem;color:var(--text);font-weight:600;">Loading open-weight models...</div>
      <label style="display:inline-flex;align-items:center;gap:6px;font-size:0.84rem;color:var(--muted);cursor:pointer;">
        <input type="checkbox" id="hwShowCloud" onchange="renderHardwareFits()" style="width:auto;accent-color:var(--accent);cursor:pointer;" />
        Show Cloud-Only Too
      </label>
    </div>
    <div class="table-wrap" style="max-height:420px;overflow-y:auto;">
      <table>
        <thead>
          <tr>
            <th>Open-Weight Model</th>
            <th>Params</th>
            <th>Best Fit Quant</th>
            <th>Est. VRAM (Headroom)</th>
            <th>Est. Speed</th>
            <th>Run Command</th>
          </tr>
        </thead>
        <tbody id="hwFitBody"></tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Interactive LLM VRAM Calculator</h2>
      <div class="filter-bar" style="margin-bottom:12px;">
        <button type="button" class="filter-pill" onclick="setParamPreset(8)">8B (Llama 3.1 / Qwen)</button>
        <button type="button" class="filter-pill" onclick="setParamPreset(14)">14B (Phi-4 / Qwen)</button>
        <button type="button" class="filter-pill" onclick="setParamPreset(32)">32B (Qwen3 / DeepSeek Distill)</button>
        <button type="button" class="filter-pill" onclick="setParamPreset(70)">70B (Llama 3.3 / Qwen 72B)</button>
        <button type="button" class="filter-pill" onclick="setParamPreset(123)">123B (Mistral Large)</button>
        <button type="button" class="filter-pill" onclick="setParamPreset(405)">405B (Frontier MoE)</button>
      </div>
      <div class="slider-group">
        <label><span>Model Size (Billion Parameters)</span> <span id="paramVal">70B</span></label>
        <input type="range" id="paramSlider" min="1" max="405" step="1" value="70" oninput="calcHub()" />
      </div>
      <div class="slider-group">
        <label><span>Context Window (KV Cache Tokens)</span> <span id="ctxVal">8,192 tokens</span></label>
        <input type="range" id="ctxSlider" min="2048" max="131072" step="2048" value="8192" oninput="calcHub()" />
      </div>
      <div class="slider-group">
        <label><span>Concurrent Requests (Batch Size)</span> <span id="batchVal">1× (single user)</span></label>
        <select id="batchSelect" onchange="calcHub()">
          <option value="1" selected>1 concurrent request (local single user)</option>
          <option value="2">2 concurrent requests (2× KV cache)</option>
          <option value="4">4 concurrent requests (4× KV cache)</option>
          <option value="8">8 concurrent requests (8× KV cache)</option>
        </select>
      </div>
      <div class="stat-row">
        <span>FP16 / BF16 Full Precision</span>
        <strong id="hubFp16">154.0 GB VRAM</strong>
      </div>
      <div class="stat-row">
        <span>8-Bit Quantized (Q8_0 / FP8)</span>
        <strong id="hubInt8">80.5 GB VRAM</strong>
      </div>
      <div class="stat-row">
        <span>6-Bit Quantized (Q6_K)</span>
        <strong id="hubInt6">58.0 GB VRAM</strong>
      </div>
      <div class="stat-row">
        <span>4-Bit Quantized (Q4_K_M / AWQ)</span>
        <strong id="hubInt4" style="color:var(--accent-green)">45.5 GB VRAM</strong>
      </div>
      <div class="stat-row">
        <span>Recommended GPU Tier</span>
        <strong id="hubGpuRec" style="color:var(--accent)">NVIDIA A100 80GB</strong>
      </div>
      <div id="hubMathFormula" style="margin-top:10px;padding:10px 12px;border-radius:8px;background:#0b0f19;border:1px solid var(--border);font-size:0.82rem;color:var(--muted);"></div>
      <div class="share-row">
        <button type="button" class="btn-ghost" onclick="copyHubLink(this)">🔗 Copy Shareable Link</button>
        <button type="button" class="btn-ghost" onclick="copyHubMd(this)">📋 Copy Markdown Summary</button>
      </div>
    </div>

    <div class="card">
      <h2>Home GPU Electricity Bill Calculator</h2>
      <div class="slider-group">
        <label><span>System Power Draw Under Load (Watts)</span> <span id="wattVal">550 W</span></label>
        <input type="range" id="wattSlider" min="150" max="1800" step="50" value="550" oninput="calcHub()" />
      </div>
      <div class="slider-group">
        <label><span>Electricity Rate ($ / kWh)</span> <span id="kwhVal">$0.18 / kWh</span></label>
        <input type="range" id="kwhSlider" min="0.05" max="0.60" step="0.01" value="0.18" oninput="calcHub()" />
      </div>
      <div class="slider-group">
        <label><span>Active Inference Hours per Day</span> <span id="hrsVal">24 hrs/day</span></label>
        <input type="range" id="hrsSlider" min="1" max="24" step="1" value="24" oninput="calcHub()" />
      </div>
      <div class="stat-row">
        <span>Monthly Energy Consumption</span>
        <strong id="kwhMonthly">396.0 kWh/mo</strong>
      </div>
      <div class="stat-row">
        <span>Monthly Home GPU Power Cost</span>
        <strong id="elecMonthly" class="price-big">$71.28/mo</strong>
      </div>
      <div style="margin-top:16px;display:flex;gap:12px;flex-wrap:wrap;">
        <a href="{html.escape(aff_runpod['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="vram_hub_runpod" class="btn-cta">{html.escape(aff_runpod['cta_text'])}</a>
        <a href="{html.escape(aff_vast['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="vram_hub_vastai" class="btn-cta btn-green">{html.escape(aff_vast['cta_text'])}</a>
      </div>
    </div>
  </div>
  {render_cli_card(config)}
  {render_hardware_hub_section(config)}
  <h2 style="color:#fff;margin-top:36px;margin-bottom:8px;">Open-Weight &amp; Popular Model VRAM Guides</h2>
  <p style="color:var(--muted);margin-bottom:16px;">Select any model below to view quantization memory tiers and check if your GPU can run it.</p>
  <div class="grid-3">
    {vram_links}
  </div>
</main>
<script>
  const CANONICAL_URL = {json.dumps(canonical)};
  const RUNPOD_URL = {json.dumps(aff_runpod['url'])};
  const OPEN_MODELS_DATA = {open_models_json};
  const HW_PRESETS = [
    {{ id: 'rtx3060', name: 'NVIDIA RTX 3060 (12GB)', vramGb: 12, usableGb: 11.5, bwGbps: 360, note: '11.5 GB usable · 360 GB/s' }},
    {{ id: 'rtx4060ti', name: 'NVIDIA RTX 4060 Ti (16GB)', vramGb: 16, usableGb: 15.0, bwGbps: 288, note: '15.0 GB usable · 288 GB/s' }},
    {{ id: 'rtx4070tis', name: 'NVIDIA RTX 4070 Ti Super (16GB)', vramGb: 16, usableGb: 15.0, bwGbps: 672, note: '15.0 GB usable · 672 GB/s' }},
    {{ id: 'rtx3090', name: 'NVIDIA RTX 3090 (24GB)', vramGb: 24, usableGb: 22.5, bwGbps: 936, note: '22.5 GB usable · 936 GB/s' }},
    {{ id: 'rtx4090', name: 'NVIDIA RTX 4090 (24GB)', vramGb: 24, usableGb: 22.5, bwGbps: 1008, note: '22.5 GB usable · 1,008 GB/s' }},
    {{ id: 'rtx5090', name: 'NVIDIA RTX 5090 (32GB)', vramGb: 32, usableGb: 30.5, bwGbps: 1792, note: '30.5 GB usable · 1,792 GB/s' }},
    {{ id: 'dual24', name: '2x NVIDIA RTX 3090 / 4090 (48GB)', vramGb: 48, usableGb: 45.0, bwGbps: 1008, note: '45.0 GB usable · dual-GPU' }},
    {{ id: 'l40s', name: 'NVIDIA L40S (48GB)', vramGb: 48, usableGb: 46.0, bwGbps: 864, note: '46.0 GB usable · 864 GB/s' }},
    {{ id: 'a100_80', name: 'NVIDIA A100 (80GB)', vramGb: 80, usableGb: 77.0, bwGbps: 2039, note: '77.0 GB usable · 2,039 GB/s' }},
    {{ id: 'h100_80', name: 'NVIDIA H100 SXM (80GB)', vramGb: 80, usableGb: 77.0, bwGbps: 3350, note: '77.0 GB usable · 3,350 GB/s' }},
    {{ id: 'm3_16', name: 'Apple M3 / M4 (16GB Unified)', vramGb: 16, usableGb: 12.0, bwGbps: 120, note: '12.0 GB usable after OS · 120 GB/s' }},
    {{ id: 'm4pro_24', name: 'Apple M4 Pro (24GB Unified)', vramGb: 24, usableGb: 18.0, bwGbps: 273, note: '18.0 GB usable after OS · 273 GB/s' }},
    {{ id: 'm4pro_36', name: 'Apple M3 / M4 Pro (36GB Unified)', vramGb: 36, usableGb: 27.0, bwGbps: 273, note: '27.0 GB usable after OS · 273 GB/s' }},
    {{ id: 'm4max_48', name: 'Apple M4 Max (48GB Unified)', vramGb: 48, usableGb: 36.0, bwGbps: 410, note: '36.0 GB usable after OS · 410 GB/s' }},
    {{ id: 'm4max_64', name: 'Apple M3 / M4 Max (64GB Unified)', vramGb: 64, usableGb: 52.0, bwGbps: 546, note: '52.0 GB usable after OS · 546 GB/s' }},
    {{ id: 'm4max_128', name: 'Apple M3 / M4 Max (128GB Unified)', vramGb: 128, usableGb: 110.0, bwGbps: 546, note: '110.0 GB usable after OS · 546 GB/s' }}
  ];

  function escHtml(s) {{
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }}

  function initHwPresets() {{
    const sel = document.getElementById('hwPresetSelect');
    if (!sel) return;
    sel.innerHTML = HW_PRESETS.map(p => `<option value="${{p.id}}"${{p.id === 'rtx4090' ? ' selected' : ''}}>${{escHtml(p.name)}} (${{p.note}})</option>`).join('');
  }}

  function detectBrowserGpu() {{
    const statusEl = document.getElementById('hwDetectStatus');
    let renderer = '';
    try {{
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
      if (gl) {{
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        if (ext) renderer = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '';
      }}
    }} catch (e) {{}}
    const r = renderer.toLowerCase();
    let matchedId = '';
    if (r.includes('5090')) matchedId = 'rtx5090';
    else if (r.includes('4090')) matchedId = 'rtx4090';
    else if (r.includes('4070 ti')) matchedId = 'rtx4070tis';
    else if (r.includes('4060 ti')) matchedId = 'rtx4060ti';
    else if (r.includes('3090')) matchedId = 'rtx3090';
    else if (r.includes('3060')) matchedId = 'rtx3060';
    else if (r.includes('h100')) matchedId = 'h100_80';
    else if (r.includes('a100')) matchedId = 'a100_80';
    else if (r.includes('l40s')) matchedId = 'l40s';
    else if (r.includes('apple m4 max') || r.includes('apple m3 max')) matchedId = 'm4max_64';
    else if (r.includes('apple m4 pro') || r.includes('apple m3 pro')) matchedId = 'm4pro_36';
    else if (r.includes('apple m')) matchedId = 'm3_16';

    if (matchedId) {{
      document.getElementById('hwPresetSelect').value = matchedId;
      statusEl.style.color = 'var(--accent-green)';
      statusEl.textContent = 'Detected: ' + renderer;
      renderHardwareFits();
    }} else {{
      statusEl.style.color = 'var(--muted)';
      statusEl.textContent = (renderer ? 'Browser GPU: ' + renderer + ' — ' : '') + 'pick your card above or run pip install tokenbench for exact nvidia-smi / Metal VRAM.';
    }}
  }}

  function renderHardwareFits() {{
    const sel = document.getElementById('hwPresetSelect');
    const ctxEl = document.getElementById('hwCtxSelect');
    const qEl = document.getElementById('hwSearchInput');
    const showCloudEl = document.getElementById('hwShowCloud');
    const body = document.getElementById('hwFitBody');
    const sumEl = document.getElementById('hwSummary');
    if (!sel || !ctxEl || !body) return;

    const hw = HW_PRESETS.find(p => p.id === sel.value) || HW_PRESETS[4];
    const ctx = parseFloat(ctxEl.value) || 8192;
    const q = (qEl ? qEl.value : '').toLowerCase().trim();
    const showCloud = showCloudEl ? showCloudEl.checked : false;

    const evaluated = [];
    let fitCount = 0;
    OPEN_MODELS_DATA.forEach(m => {{
      if (q && !m.name.toLowerCase().includes(q) && !m.ollama.toLowerCase().includes(q)) return;
      const p = m.paramsB;
      const kv = (ctx / 8192) * (p * 0.025) + Math.max(0, (ctx - 8192) / 8192) * (p * 0.025);
      const q4Weights = p * 0.55;
      const q6Weights = p * 0.78;
      const q8Weights = p * 1.05;
      const fp16Weights = p * 2.05;
      const overhead = 1.5;

      const tiers = [
        {{ quant: 'FP16', needed: fp16Weights + (kv * 2.0) + overhead, weights: fp16Weights }},
        {{ quant: 'Q8_0', needed: q8Weights + (kv * 1.2) + overhead, weights: q8Weights }},
        {{ quant: 'Q6_K', needed: q6Weights + (kv * 1.1) + overhead, weights: q6Weights }},
        {{ quant: 'Q4_K_M', needed: q4Weights + kv + overhead, weights: q4Weights }}
      ];

      let best = null;
      for (const t of tiers) {{
        if (hw.usableGb >= t.needed) {{
          best = t;
          break;
        }}
      }}

      if (best) {{
        fitCount++;
        const headroom = hw.usableGb - best.needed;
        const isGreat = hw.usableGb >= best.needed * 1.20;
        const estTok = Math.min(350, Math.max(1, Math.round((hw.bwGbps * 0.72) / Math.max(best.weights, 0.5))));
        evaluated.push({{
          m,
          fits: true,
          quant: best.quant,
          needed: best.needed,
          headroom,
          isGreat,
          estTok
        }});
      }} else if (showCloud) {{
        const q4Need = tiers[3].needed;
        evaluated.push({{
          m,
          fits: false,
          quant: 'Cloud GPU',
          needed: q4Need,
          headroom: hw.usableGb - q4Need,
          isGreat: false,
          estTok: 0
        }});
      }}
    }});

    evaluated.sort((a, b) => {{
      if (a.fits !== b.fits) return a.fits ? -1 : 1;
      return b.m.paramsB - a.m.paramsB;
    }});

    const totalFiltered = q
      ? OPEN_MODELS_DATA.filter(m => m.name.toLowerCase().includes(q) || m.ollama.toLowerCase().includes(q)).length
      : OPEN_MODELS_DATA.length;
    sumEl.textContent = `${{hw.name}} (${{hw.usableGb}} GB usable · ${{hw.bwGbps.toLocaleString()}} GB/s): ${{fitCount}} of ${{totalFiltered}} open-weight models fit @ ${{ctx.toLocaleString()}} ctx`;

    if (!evaluated.length) {{
      body.innerHTML = '<tr><td colspan="6" style="color:var(--muted);">No local models fit this filter/context. Try checking "Show Cloud-Only Too" or picking a larger GPU.</td></tr>';
      return;
    }}

    body.innerHTML = evaluated.map(item => {{
      const gradeBadge = item.fits
        ? (item.isGreat
            ? '<span class="badge badge-green" style="margin:0 0 0 6px;">Great</span>'
            : '<span class="badge badge-warn" style="margin:0 0 0 6px;">Tight</span>')
        : '<span class="badge" style="margin:0 0 0 6px;background:rgba(148,163,184,0.16);color:var(--muted);">Need GPU</span>';
      const headroomStr = item.fits
        ? `+${{item.headroom.toFixed(1)}} GB free`
        : `${{item.headroom.toFixed(1)}} GB short`;
      const speedStr = item.fits ? `~${{item.estTok}} tok/s` : 'Cloud GPU';
      const cmdEsc = escHtml(item.m.ollama);
      const cmdCell = item.fits
        ? `<div style="display:flex;align-items:center;gap:6px;"><code style="font-size:0.78rem;color:#a5f3fc;">${{cmdEsc}}</code><button type="button" class="btn-ghost cmd-copy" data-cmd="${{cmdEsc}}" onclick="copyCmd(this)">Copy</button></div>`
        : `<a href="${{RUNPOD_URL}}" target="_blank" rel="nofollow sponsored" data-track-cta="hw_picker_runpod" style="font-size:0.82rem;">Deploy GPU →</a> · <a href="gpu-cloud-pricing.html" style="font-size:0.82rem;color:var(--muted);">Rates</a>`;
      return `<tr>
        <td><a href="vram/${{escHtml(item.m.slug)}}-vram-requirements.html"><strong>${{escHtml(item.m.name)}}</strong></a></td>
        <td>${{item.m.paramsB}}B</td>
        <td><strong>${{escHtml(item.quant)}}</strong>${{gradeBadge}}</td>
        <td>${{item.needed.toFixed(1)}} GB <small style="color:var(--muted);">(${{headroomStr}})</small></td>
        <td>${{speedStr}}</td>
        <td>${{cmdCell}}</td>
      </tr>`;
    }}).join('');
  }}

  function setParamPreset(val) {{
    document.getElementById('paramSlider').value = val;
    calcHub();
  }}
  function calcHub() {{
    const p = parseFloat(document.getElementById('paramSlider').value);
    const ctx = parseFloat(document.getElementById('ctxSlider').value);
    const batch = parseFloat((document.getElementById('batchSelect') || {{ value: '1' }}).value) || 1;
    document.getElementById('paramVal').textContent = p + 'B';
    document.getElementById('ctxVal').textContent = ctx.toLocaleString() + ' tokens';
    const batchValEl = document.getElementById('batchVal');
    if (batchValEl) batchValEl.textContent = batch === 1 ? '1× (single user)' : `${{batch}}× concurrent (${{batch}}× KV cache)`;

    const kvBase = ((ctx / 8192) * (p * 0.025) + Math.max(0, (ctx - 8192) / 8192) * (p * 0.025)) * batch;
    const overhead = 1.5;
    const q4Weights = p * 0.55;
    const q6Weights = p * 0.78;
    const q8Weights = p * 1.05;
    const fp16Weights = p * 2.05;

    const fp16 = fp16Weights + (kvBase * 2.0) + overhead;
    const int8 = q8Weights + (kvBase * 1.2) + overhead;
    const int6 = q6Weights + (kvBase * 1.1) + overhead;
    const int4 = q4Weights + kvBase + overhead;

    document.getElementById('hubFp16').textContent = fp16.toFixed(1) + ' GB VRAM';
    document.getElementById('hubInt8').textContent = int8.toFixed(1) + ' GB VRAM';
    const int6El = document.getElementById('hubInt6');
    if (int6El) int6El.textContent = int6.toFixed(1) + ' GB VRAM';
    document.getElementById('hubInt4').textContent = int4.toFixed(1) + ' GB VRAM';

    let rec = '1x RTX 4090 (24GB)';
    if (int4 > 140) rec = '4x–8x H100 80GB Cluster';
    else if (int4 > 75) rec = '2x H100 / A100 (160GB VRAM)';
    else if (int4 > 22) rec = '1x A100 / H100 (80GB VRAM)';
    document.getElementById('hubGpuRec').textContent = rec;

    const mathEl = document.getElementById('hubMathFormula');
    if (mathEl) {{
      mathEl.innerHTML = `<strong>Math Breakdown (Q4_K_M):</strong> Weights <code>${{q4Weights.toFixed(1)}} GB</code> + KV Cache <code>${{kvBase.toFixed(1)}} GB</code> (batch ${{batch}}× @ ${{(ctx / 1024).toFixed(0)}}K) + Runtime Overhead <code>${{overhead.toFixed(1)}} GB</code> = <strong>${{int4.toFixed(1)}} GB</strong>`;
    }}

    const w = parseFloat(document.getElementById('wattSlider').value);
    const kwh = parseFloat(document.getElementById('kwhSlider').value);
    const hrs = parseFloat(document.getElementById('hrsSlider').value);
    document.getElementById('wattVal').textContent = w + ' W';
    document.getElementById('kwhVal').textContent = '$' + kwh.toFixed(2) + ' / kWh';
    document.getElementById('hrsVal').textContent = hrs + ' hrs/day';
    const monthlyKwh = (w / 1000) * hrs * 30;
    const monthlyCost = monthlyKwh * kwh;
    document.getElementById('kwhMonthly').textContent = monthlyKwh.toFixed(1) + ' kWh/mo';
    document.getElementById('elecMonthly').textContent = '$' + monthlyCost.toFixed(2) + '/mo';
  }}
  function getHubUrl() {{
    const p = document.getElementById('paramSlider').value;
    const ctx = document.getElementById('ctxSlider').value;
    const batch = (document.getElementById('batchSelect') || {{ value: '1' }}).value;
    const w = document.getElementById('wattSlider').value;
    const kwh = document.getElementById('kwhSlider').value;
    const hrs = document.getElementById('hrsSlider').value;
    return `${{CANONICAL_URL}}?p=${{p}}&ctx=${{ctx}}${{batch !== '1' ? '&batch=' + batch : ''}}&w=${{w}}&kwh=${{kwh}}&hrs=${{hrs}}`;
  }}
  function copyHubLink(btn) {{
    navigator.clipboard.writeText(getHubUrl());
    const orig = btn.textContent;
    btn.textContent = '✅ Link Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  }}
  function copyHubMd(btn) {{
    const p = document.getElementById('paramSlider').value;
    const ctx = parseFloat(document.getElementById('ctxSlider').value).toLocaleString();
    const q4 = document.getElementById('hubInt4').textContent;
    const q8 = document.getElementById('hubInt8').textContent;
    const fp16 = document.getElementById('hubFp16').textContent;
    const elec = document.getElementById('elecMonthly').textContent;
    const md = `**${{p}}B LLM VRAM & Power Estimate (@ ${{ctx}} context)**: Q4: **${{q4}}** · Q8: **${{q8}}** · FP16: **${{fp16}}** · Home Electricity: **${{elec}}** — [Interactive Calculator](${{getHubUrl()}})`;
    navigator.clipboard.writeText(md);
    const orig = btn.textContent;
    btn.textContent = '✅ Markdown Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  }}
  (function() {{
    initHwPresets();
    renderHardwareFits();
    const q = new URLSearchParams(window.location.search);
    if (q.get('p')) document.getElementById('paramSlider').value = q.get('p');
    if (q.get('ctx')) document.getElementById('ctxSlider').value = q.get('ctx');
    if (q.get('batch') && document.getElementById('batchSelect')) document.getElementById('batchSelect').value = q.get('batch');
    if (q.get('w')) document.getElementById('wattSlider').value = q.get('w');
    if (q.get('kwh')) document.getElementById('kwhSlider').value = q.get('kwh');
    if (q.get('hrs')) document.getElementById('hrsSlider').value = q.get('hrs');
    calcHub();
  }})();
</script>
"""
    page += shared_footer(config, updated_str, prefix="")
    return page

def build_comparison_page(m1, m2, config, updated_str):
    base_url = config["base_url"].rstrip("/")
    comp_slug = f"{m1['slug']}-vs-{m2['slug']}"
    canonical = f"{base_url}/compare/{comp_slug}.html"
    title = f"{m1['name']} vs {m2['name']}: API Pricing & Token Cost Comparison (2026)"
    desc = f"Interactive price comparison: {m1['name']} ({format_price(m1['input_1m'])}/1M in) vs {m2['name']} ({format_price(m2['input_1m'])}/1M in). Calculate which LLM is cheaper for your workload."

    cheaper = m1 if m1["blended_1m"] <= m2["blended_1m"] else m2
    aff_runpod = config["affiliates"]["runpod"]
    aff_do = config["affiliates"]["vastai"]

    json_ld = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": f"Is {m1['name']} cheaper than {m2['name']}?",
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": f"{cheaper['name']} has the lower blended token price. {m1['name']} costs {format_price(m1['input_1m'])}/1M input and {format_price(m1['output_1m'])}/1M output tokens, whereas {m2['name']} costs {format_price(m2['input_1m'])}/1M input and {format_price(m2['output_1m'])}/1M output tokens."
                }
            }
        ]
    }

    vram_cell_1 = f'<a href="../vram/{m1["slug"]}-vram-requirements.html">{m1["vram_int4"]} GB (Open-Weight)</a>' if m1["is_open_weight"] else f'<a href="../vram/{m1["slug"]}-vram-requirements.html">API Only (~{m1["vram_int4"]} GB eq.)</a>'
    vram_cell_2 = f'<a href="../vram/{m2["slug"]}-vram-requirements.html">{m2["vram_int4"]} GB (Open-Weight)</a>' if m2["is_open_weight"] else f'<a href="../vram/{m2["slug"]}-vram-requirements.html">API Only (~{m2["vram_int4"]} GB eq.)</a>'

    page = shared_head(title, desc, canonical, config, json_ld=json_ld)
    page += shared_nav(prefix="../", config=config)
    page += f"""
<main class="container">
  <section class="hero">
    <span class="badge">Head-to-Head Pricing Benchmark</span>
    <h1>{html.escape(m1['name'])} vs. {html.escape(m2['name'])}</h1>
    <p>Interactive cost comparison based on live API token rates and context window limits. Overall lower blended token cost: <strong>{html.escape(cheaper['name'])}</strong>.</p>
  </section>

  <div class="grid-2">
    <div class="card">
      <h2>Interactive Side-by-Side Cost Calculator</h2>
      <p style="color:var(--muted);font-size:0.9rem;margin-bottom:14px;">Slide your daily token volume to compare monthly bills between both models in real time.</p>
      <div class="slider-group">
        <label><span>Daily Input Tokens</span> <span id="compInVal">5,000,000</span></label>
        <input type="range" id="compInSlider" min="100000" max="50000000" step="100000" value="5000000" oninput="calcComp()" />
      </div>
      <div class="slider-group">
        <label><span>Daily Output Tokens</span> <span id="compOutVal">1,000,000</span></label>
        <input type="range" id="compOutSlider" min="50000" max="20000000" step="50000" value="1000000" oninput="calcComp()" />
      </div>
      <div class="stat-row">
        <span><strong>{html.escape(m1['name'])}</strong> Monthly Cost</span>
        <strong id="m1Monthly" style="font-size:1.25rem;">$0.00/mo</strong>
      </div>
      <div class="stat-row">
        <span><strong>{html.escape(m2['name'])}</strong> Monthly Cost</span>
        <strong id="m2Monthly" style="font-size:1.25rem;">$0.00/mo</strong>
      </div>
      <div id="compWinnerBox" style="margin-top:14px;padding:12px;border-radius:8px;background:rgba(16,185,129,0.12);border:1px solid var(--accent-green);font-size:0.92rem;"></div>
      <div class="share-row">
        <button type="button" class="btn-ghost" onclick="copyCompLink(this)">🔗 Copy Comparison Link</button>
        <button type="button" class="btn-ghost" onclick="copyCompMd(this)">📋 Copy Markdown Table</button>
      </div>
    </div>

    <div class="card">
      <h2>Side-by-Side Specs &amp; Token Rates</h2>
      <div class="table-wrap">
        <table style="min-width:0;table-layout:fixed;width:100%;">
          <thead>
            <tr>
              <th style="width:32%;white-space:normal;word-break:break-word;">Metric</th>
              <th style="width:34%;white-space:normal;word-break:break-word;"><a href="../models/{m1['slug']}.html">{html.escape(m1['name'])}</a></th>
              <th style="width:34%;white-space:normal;word-break:break-word;"><a href="../models/{m2['slug']}.html">{html.escape(m2['name'])}</a></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Provider</td>
              <td>{html.escape(m1['provider'])}</td>
              <td>{html.escape(m2['provider'])}</td>
            </tr>
            <tr>
              <td>Model Type</td>
              <td>{"Open-Weight" if m1["is_open_weight"] else "Proprietary API"}</td>
              <td>{"Open-Weight" if m2["is_open_weight"] else "Proprietary API"}</td>
            </tr>
            <tr>
              <td>Input Cost / 1M</td>
              <td><strong>{format_price(m1['input_1m'])}</strong></td>
              <td><strong>{format_price(m2['input_1m'])}</strong></td>
            </tr>
            <tr>
              <td>Output Cost / 1M</td>
              <td><strong>{format_price(m1['output_1m'])}</strong></td>
              <td><strong>{format_price(m2['output_1m'])}</strong></td>
            </tr>
            <tr>
              <td>Context Window</td>
              <td>{m1['context_length']:,} tokens</td>
              <td>{m2['context_length']:,} tokens</td>
            </tr>
            <tr>
              <td>4-Bit Quantized VRAM</td>
              <td>{vram_cell_1}</td>
              <td>{vram_cell_2}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="affiliate-box">
    <div>
      <span class="badge badge-green">Cloud Infrastructure Deal</span>
      <h3>Deploy Your AI App or Open-Source LLM for Less</h3>
      <p style="color:var(--muted);">Rent serverless or dedicated GPUs on RunPod and Vast.ai to cut your monthly AI infrastructure bill by up to 70%.</p>
    </div>
    <div style="display:flex;gap:12px;flex-wrap:wrap;">
      <a href="{html.escape(aff_runpod['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="compare_runpod" class="btn-cta">{html.escape(aff_runpod['cta_text'])}</a>
      <a href="{html.escape(aff_do['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="compare_vastai" class="btn-cta btn-green">{html.escape(aff_do['cta_text'])}</a>
    </div>
  </div>
</main>
<script>
  const CANONICAL_URL = {json.dumps(canonical)};
  const M1_NAME = {json.dumps(m1['name'])};
  const M2_NAME = {json.dumps(m2['name'])};
  const M1_IN = {m1['input_1m']};
  const M1_OUT = {m1['output_1m']};
  const M2_IN = {m2['input_1m']};
  const M2_OUT = {m2['output_1m']};
  function calcComp() {{
    const inTok = parseFloat(document.getElementById('compInSlider').value);
    const outTok = parseFloat(document.getElementById('compOutSlider').value);
    document.getElementById('compInVal').textContent = inTok.toLocaleString();
    document.getElementById('compOutVal').textContent = outTok.toLocaleString();
    const cost1 = (((inTok / 1e6) * M1_IN) + ((outTok / 1e6) * M1_OUT)) * 30;
    const cost2 = (((inTok / 1e6) * M2_IN) + ((outTok / 1e6) * M2_OUT)) * 30;
    document.getElementById('m1Monthly').textContent = '$' + cost1.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}}) + '/mo';
    document.getElementById('m2Monthly').textContent = '$' + cost2.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}}) + '/mo';
    const diff = Math.abs(cost1 - cost2).toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
    const winner = cost1 <= cost2 ? M1_NAME : M2_NAME;
    document.getElementById('compWinnerBox').innerHTML = '🏆 <strong>' + winner + ' is cheaper:</strong> Saves you <strong>$' + diff + '/month</strong> at this token volume.';
  }}
  function copyCompLink(btn) {{
    const inTok = document.getElementById('compInSlider').value;
    const outTok = document.getElementById('compOutSlider').value;
    navigator.clipboard.writeText(`${{CANONICAL_URL}}?in=${{inTok}}&out=${{outTok}}`);
    const orig = btn.textContent;
    btn.textContent = '✅ Link Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  }}
  function copyCompMd(btn) {{
    const m1c = document.getElementById('m1Monthly').textContent;
    const m2c = document.getElementById('m2Monthly').textContent;
    const md = `| Model | Input / 1M | Output / 1M | Est. Monthly |\n|---|---|---|---|\n| **${{M1_NAME}}** | $${{M1_IN}} | $${{M1_OUT}} | **${{m1c}}** |\n| **${{M2_NAME}}** | $${{M2_IN}} | $${{M2_OUT}} | **${{m2c}}** |\n\n*Compared via [TokenBench](${{CANONICAL_URL}})*`;
    navigator.clipboard.writeText(md);
    const orig = btn.textContent;
    btn.textContent = '✅ Markdown Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  }}
  (function() {{
    const p = new URLSearchParams(window.location.search);
    if (p.get('in')) document.getElementById('compInSlider').value = p.get('in');
    if (p.get('out')) document.getElementById('compOutSlider').value = p.get('out');
    calcComp();
  }})();
</script>
"""
    page += shared_footer(config, updated_str, prefix="../")
    return comp_slug, page

def build_gpu_page(models, config, updated_str):
    base_url = config["base_url"].rstrip("/")
    canonical = f"{base_url}/gpu-cloud-pricing.html"
    title = "Cloud GPU Pricing (2026): H100 $2.69/hr, A100 $1.39/hr, RTX 4090 $0.39/hr & Sharding Calculator"
    desc = "Live 2026 Cloud GPU hourly pricing across RunPod & Vast.ai (RTX 4090 $0.39/hr, RTX 5090 $0.69/hr, A100 $1.39/hr, H100 $2.69/hr, H200 $3.49/hr). Compare pay-per-token open-weight APIs vs dedicated pods, model sharding & buy payback."

    aff_runpod = config["affiliates"]["runpod"]
    aff_vast = config["affiliates"]["vastai"]

    json_ld = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": "How much does it cost to rent an NVIDIA H200, H100, A100, or RTX 4090 per hour?",
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": "On-demand Cloud GPU rental rates start around $0.39/hr for an NVIDIA RTX 4090 (24GB VRAM) on Vast.ai, $0.69/hr for an RTX 5090 (32GB), $1.39/hr for an NVIDIA A100 (80GB) on RunPod, $2.69/hr for an H100 SXM (80GB), and $3.49/hr for an H200 SXM (141GB)."
                }
            },
            {
                "@type": "Question",
                "name": "How much does multi-GPU model sharding (tensor parallelism) cost for 70B to 671B LLMs?",
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": "Running tensor-parallel model sharding with vLLM (--tensor-parallel-size) typically costs $1.39/hr to $2.69/hr on 1x A100/H100 (80GB) for 70B Q4 models, $5.38/hr on 2x H100 (160GB) for 109B to 235B models, and $21.52/hr on 8x H100 (640GB) for 400B to 671B MoE models like DeepSeek V3/R1."
                }
            }
        ]
    }

    gpu_catalog = [
        {"id": "rtx4090", "name": "NVIDIA RTX 4090 (24GB VRAM)", "vram_gb": 24, "hourly_usd": 0.39, "bw_gbps": 1008, "throughput_tok_sec": 85, "approx_buy_usd": 1799, "provider_key": "vastai", "best_for": "7B to 14B models & Q4 quantized 32B models"},
        {"id": "rtx5090", "name": "NVIDIA RTX 5090 (32GB GDDR7)", "vram_gb": 32, "hourly_usd": 0.69, "bw_gbps": 1792, "throughput_tok_sec": 125, "approx_buy_usd": 2299, "provider_key": "vastai", "best_for": "32B models at 32K–64K context & Q8 24B models"},
        {"id": "l40s_48gb", "name": "NVIDIA L40S (48GB VRAM)", "vram_gb": 48, "hourly_usd": 0.79, "bw_gbps": 864, "throughput_tok_sec": 75, "approx_buy_usd": 6800, "provider_key": "runpod", "best_for": "70B Q4 single-GPU hosting & long-context 32B"},
        {"id": "a100_80gb", "name": "NVIDIA A100 (80GB VRAM)", "vram_gb": 80, "hourly_usd": 1.39, "bw_gbps": 2039, "throughput_tok_sec": 95, "approx_buy_usd": 12000, "provider_key": "runpod", "best_for": "32B to 70B models (Llama 3.3 70B, Qwen 72B)"},
        {"id": "h100_80gb", "name": "NVIDIA H100 SXM (80GB VRAM)", "vram_gb": 80, "hourly_usd": 2.69, "bw_gbps": 3350, "throughput_tok_sec": 150, "approx_buy_usd": 28000, "provider_key": "runpod", "best_for": "High-concurrency production LLM inference & 70B+"},
        {"id": "h200_141gb", "name": "NVIDIA H200 SXM (141GB HBM3e)", "vram_gb": 141, "hourly_usd": 3.49, "bw_gbps": 4800, "throughput_tok_sec": 185, "approx_buy_usd": 36000, "provider_key": "runpod", "best_for": "70B FP16 or 123B–235B models on a single GPU"},
        {"id": "dual_h100", "name": "2x NVIDIA H100 (160GB VRAM)", "vram_gb": 160, "hourly_usd": 5.38, "bw_gbps": 6700, "throughput_tok_sec": 210, "approx_buy_usd": 56000, "provider_key": "runpod", "best_for": "100B+ & MoE open-weight models (Llama 4 Scout)"},
        {"id": "octo_h100", "name": "8x NVIDIA H100 Node (640GB VRAM)", "vram_gb": 640, "hourly_usd": 21.52, "bw_gbps": 26800, "throughput_tok_sec": 420, "approx_buy_usd": 240000, "provider_key": "runpod", "best_for": "Full DeepSeek V3/R1 (671B) & Llama 4 Maverick clusters"},
    ]
    gpu_catalog_json = json.dumps(gpu_catalog)
    gpu_select_opts = "".join(
        f'<option value="{i}">{html.escape(g["name"])} (${g["hourly_usd"]:.2f}/hr · {g["vram_gb"]} GB)</option>'
        for i, g in enumerate(gpu_catalog)
    )

    # Curate up to 30 diverse live open-weight models with paid API output rates for 3-way comparison
    open_api_pool = [m for m in models if m["is_open_weight"] and not m["is_secondary"] and m["output_1m"] > 0]
    size_buckets = [
        (0, 16),       # ~8B class
        (16, 45),      # ~24B-32B class (RTX 4090 / 5090)
        (45, 95),      # ~70B class (L40S / A100 / H100)
        (95, 280),     # ~109B-235B class (H200 / 2x H100)
        (280, 10000),  # ~400B-671B+ MoE class (8x H100)
    ]
    api_open_models = []
    seen_api_slugs = set()
    bucket_medians = []
    for b_idx, (lo, hi) in enumerate(size_buckets):
        in_bucket = [m for m in open_api_pool if lo <= m["params_b"] < hi]
        if in_bucket:
            in_vals = sorted(m["input_1m"] for m in in_bucket)
            out_vals = sorted(m["output_1m"] for m in in_bucket)
            bucket_medians.append((in_vals[len(in_vals) // 2], out_vals[len(out_vals) // 2]))
        else:
            bucket_medians.append((0.0, 0.0))
        seen_provs = set()
        picked = 0
        for m in in_bucket:
            if picked >= 6:
                break
            if m["raw_provider"] in seen_provs:
                continue
            api_open_models.append(m)
            seen_api_slugs.add(m["slug"])
            seen_provs.add(m["raw_provider"])
            picked += 1
        if picked < 6:
            for m in in_bucket:
                if picked >= 6:
                    break
                if m["slug"] in seen_api_slugs:
                    continue
                api_open_models.append(m)
                seen_api_slugs.add(m["slug"])
                picked += 1
    if len(api_open_models) < 12:
        for m in open_api_pool:
            if len(api_open_models) >= 30:
                break
            if m["slug"] not in seen_api_slugs:
                api_open_models.append(m)
                seen_api_slugs.add(m["slug"])
    api_open_models = api_open_models[:30]

    def get_bucket_median(params_b):
        for b_idx, (lo, hi) in enumerate(size_buckets):
            if lo <= params_b < hi:
                return bucket_medians[b_idx]
        return (0.0, 0.0)

    api_open_models_json = json.dumps([
        {
            "name": m["name"],
            "slug": m["slug"],
            "paramsB": m["params_b"],
            "in1m": m["input_1m"],
            "out1m": m["output_1m"],
            "medIn1m": round(max(get_bucket_median(m["params_b"])[0], m["input_1m"] * 1.5), 4),
            "medOut1m": round(max(get_bucket_median(m["params_b"])[1], m["output_1m"] * 1.5), 4),
        }
        for m in api_open_models
    ])
    api_model_opts = "".join(
        f'<option value="{i}">{html.escape(m["name"])} (~{m["params_b"]:g}B · {format_price(m["input_1m"])}/{format_price(m["output_1m"])} per 1M)</option>'
        for i, m in enumerate(api_open_models)
    )

    rows = ""
    for gpu in gpu_catalog:
        aff = config["affiliates"][gpu["provider_key"]]
        rows += f"""
        <tr class="gpu-row" data-vram="{gpu['vram_gb']}" data-rate="{gpu['hourly_usd']}" data-bw="{gpu['bw_gbps']}">
          <td><strong>{html.escape(gpu['name'])}</strong></td>
          <td>{gpu['vram_gb']} GB</td>
          <td><strong style="color:var(--accent-green)">${gpu['hourly_usd']:.2f}/hr</strong> (${gpu['hourly_usd']*24*30:,.0f}/mo)</td>
          <td>{gpu['bw_gbps']:,} GB/s <small style="color:var(--muted)">(~{gpu['throughput_tok_sec']} tok/s)</small></td>
          <td>{html.escape(gpu['best_for'])}</td>
          <td><a href="{html.escape(aff['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="gpu_matrix_{gpu['id']}" class="btn-cta">{html.escape(aff['cta_text'])}</a></td>
        </tr>
        """

    cards = ""
    for key, aff in config["affiliates"].items():
        desc_text = aff.get(
            "description",
            "High-performance cloud compute and GPU instances ready for AI agents, vLLM, Ollama, and production APIs."
        )
        cards += f"""
        <div class="card">
          <span class="badge badge-green">{html.escape(aff['badge'])}</span>
          <h3>{html.escape(aff['name'])}</h3>
          <p style="color:var(--muted);font-size:0.92rem;margin:10px 0 18px;">{html.escape(desc_text)}</p>
          <a href="{html.escape(aff['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="gpu_partner_{key}" class="btn-cta">{html.escape(aff['cta_text'])} →</a>
        </div>
        """

    page = shared_head(title, desc, canonical, config, json_ld=json_ld)
    page += shared_nav(prefix="", config=config)
    page += f"""
<main class="container">
  <section class="hero">
    <span class="badge">Live Cloud GPU &amp; VPS Benchmark</span>
    <h1>Cloud GPU Hourly Price Comparison (H200, H100, A100, RTX 5090 &amp; 4090)</h1>
    <p>Compare on-demand and spot GPU rental budgets, check effective $/1M token cost and buy-vs-rent payback, and claim free developer cloud credits.</p>
  </section>

  <div class="card" id="gpuRentalCalc" style="margin-bottom:24px;border-color:rgba(56,189,248,0.45);">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
      <div>
        <span class="badge badge-green" style="margin-bottom:4px;">3-Way: Pay-Per-Token API vs. Cloud GPU Pod vs. Buy</span>
        <h2 style="margin-bottom:2px;">Estimate Cluster Spend, Effective Token Cost &amp; Hosted API Crossover</h2>
      </div>
      <label style="display:inline-flex;align-items:center;gap:7px;font-size:0.86rem;font-weight:600;cursor:pointer;color:var(--text);">
        <input type="checkbox" id="gpuSpotToggle" onchange="calcGpuBudget()" style="width:auto;accent-color:var(--accent-green);cursor:pointer;" />
        Spot / Interruptible (-35% est.)
      </label>
    </div>
    <div class="grid-2" style="margin:12px 0 6px;">
      <div>
        <label style="display:block;font-size:0.85rem;font-weight:600;color:var(--muted);margin-bottom:6px;">Select Cloud GPU Tier</label>
        <select id="gpuCalcSelect" onchange="onGpuTierChange()">
          {gpu_select_opts}
        </select>
      </div>
      <div class="slider-group" style="margin-bottom:4px;">
        <label><span>GPU / Node Count</span> <span id="gpuCountVal" style="color:var(--accent)">1×</span></label>
        <input type="range" id="gpuCountSlider" min="1" max="8" step="1" value="1" oninput="calcGpuBudget()" />
      </div>
      <div class="slider-group" style="margin-bottom:4px;">
        <label><span>Active Hours per Day</span> <span id="gpuHrsVal" style="color:var(--accent)">24 hrs/day</span></label>
        <input type="range" id="gpuHrsSlider" min="1" max="24" step="1" value="24" oninput="calcGpuBudget()" />
      </div>
      <div class="slider-group" style="margin-bottom:4px;">
        <label><span>Active Days per Month</span> <span id="gpuDaysVal" style="color:var(--accent)">30 days/mo</span></label>
        <input type="range" id="gpuDaysSlider" min="1" max="30" step="1" value="30" oninput="calcGpuBudget()" />
      </div>
      <div class="slider-group" style="margin-bottom:4px;">
        <label><span>Active Duty Cycle (Non-Idle %)</span> <span id="gpuDutyVal" style="color:var(--accent-green)">25% active (75% idle)</span></label>
        <input type="range" id="gpuDutySlider" min="5" max="100" step="5" value="25" oninput="calcGpuBudget()" />
      </div>
      <div>
        <label style="display:block;font-size:0.85rem;font-weight:600;color:var(--muted);margin-bottom:6px;">vLLM Batch Concurrency</label>
        <select id="gpuBatchSelect" onchange="calcGpuBudget()">
          <option value="1" selected>1× Single-user interactive (1.0× tok/s)</option>
          <option value="4">4× Light vLLM batching (~2.8× tok/s)</option>
          <option value="8">8× Batched vLLM server (~4.8× tok/s)</option>
          <option value="16">16× High-concurrency vLLM (~7.5× tok/s)</option>
        </select>
      </div>
    </div>
    <div style="margin:6px 0 10px;">
      <label style="display:block;font-size:0.85rem;font-weight:600;color:var(--muted);margin-bottom:6px;">Compare vs. Hosted Open-Weight API (Per-Token, 3:1 Input:Output Ratio)</label>
      <select id="gpuApiModelSelect" onchange="onApiModelManualChange()">
        {api_model_opts}
      </select>
    </div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:14px;margin:14px 0 12px;">
      <div style="padding:14px;border-radius:10px;background:#0b0f19;border:1px solid var(--border);">
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Cluster Capacity</div>
        <strong id="gpuCalcCap" style="font-size:1.3rem;color:#fff;">24 GB VRAM</strong>
        <div id="gpuCalcSpeed" style="font-size:0.8rem;color:var(--muted);margin-top:4px;">—</div>
      </div>
      <div style="padding:14px;border-radius:10px;background:#0b0f19;border:1px solid var(--border);">
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Option 1: Pay-Per-Token API (Low-Med Range)</div>
        <strong id="gpuCalcApiMonthly" style="font-size:1.2rem;color:var(--accent);">$0.00 - $0.00/mo</strong>
        <div id="gpuCalcApiBreakdown" style="font-size:0.8rem;color:var(--muted);margin-top:4px;">—</div>
      </div>
      <div style="padding:14px;border-radius:10px;background:#0b0f19;border:1px solid var(--border);">
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Option 2: Cloud GPU Pod</div>
        <strong id="gpuCalcMonthly" style="font-size:1.3rem;color:var(--accent-green);">$280.80/mo</strong>
        <div id="gpuCalcBreakdown" style="font-size:0.8rem;color:var(--muted);margin-top:4px;">—</div>
      </div>
      <div style="padding:14px;border-radius:10px;background:#0b0f19;border:1px solid var(--border);">
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Pod $/1M Output &amp; Buy Payback</div>
        <strong id="gpuCalcPer1M" style="font-size:1.3rem;color:#fff;">$0.00 / 1M</strong>
        <div id="gpuCalcPayback" style="font-size:0.8rem;color:var(--muted);margin-top:4px;">—</div>
      </div>
    </div>
    <div id="gpuThreeWayVerdict" style="margin:0 0 14px;padding:14px;border-radius:10px;background:rgba(56,189,248,0.1);border:1px solid var(--accent);font-size:0.9rem;line-height:1.5;"></div>
    <div style="display:flex;gap:12px;flex-wrap:wrap;">
      <a href="{html.escape(aff_runpod['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="gpu_calc_runpod" class="btn-cta">{html.escape(aff_runpod['cta_text'])}</a>
      <a href="{html.escape(aff_vast['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="gpu_calc_vastai" class="btn-cta btn-green">{html.escape(aff_vast['cta_text'])}</a>
    </div>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
      <h2 style="margin-bottom:0;">On-Demand Cloud GPU Pricing Matrix</h2>
      <div class="filter-bar" id="gpuVramFilters" style="margin-bottom:0;">
        <button type="button" class="filter-pill active" onclick="filterGpuVram(0, this)">All ({len(gpu_catalog)})</button>
        <button type="button" class="filter-pill" onclick="filterGpuVram(24, this)">&gt;=24 GB</button>
        <button type="button" class="filter-pill" onclick="filterGpuVram(48, this)">&gt;=48 GB</button>
        <button type="button" class="filter-pill" onclick="filterGpuVram(80, this)">&gt;=80 GB</button>
        <button type="button" class="filter-pill" onclick="filterGpuVram(140, this)">&gt;=140 GB</button>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>GPU Instance</th>
            <th class="sortable" onclick="sortGpuTable('vram')">VRAM ↕</th>
            <th class="sortable" onclick="sortGpuTable('rate')">On-Demand Rate ↕</th>
            <th class="sortable" onclick="sortGpuTable('bw')">Bandwidth &amp; Speed ↕</th>
            <th>Best Workload</th>
            <th>Deploy</th>
          </tr>
        </thead>
        <tbody id="gpuTableBody">
          {rows}
        </tbody>
      </table>
    </div>
  </div>

  <h2 style="margin-top:36px;color:#fff;">Verified Cloud GPU &amp; VPS Partner Offers</h2>
  <div class="grid-3">
    {cards}
  </div>

  <div class="affiliate-box" style="margin-top:32px;border-color:var(--accent-purple);">
    <div>
      <span class="badge" style="background:rgba(129,140,248,0.18);color:var(--accent-purple);">B2B Sponsorship Slot</span>
      <h3>Run an AI Cloud, GPU Marketplace, or Inference API?</h3>
      <p style="color:var(--muted);max-width:720px;">Feature your H100 / A100 / serverless GPU pricing across 1,550+ AI cost &amp; VRAM calculator pages and our local <code>tokenbench</code> CLI.</p>
    </div>
    <a href="{html.escape(config.get('sponsor_inquiry_url', 'https://github.com/stigla610/ai-cost-engine/issues'))}" target="_blank" rel="noopener" data-track-cta="sponsor_inquiry" class="btn-cta">📣 Sponsor a Featured GPU Tier →</a>
  </div>
</main>
<script>
  const GPU_CATALOG = {gpu_catalog_json};
  const API_OPEN_MODELS = {api_open_models_json};
  const BATCH_MULTS = {{ '1': 1.0, '4': 2.8, '8': 4.8, '16': 7.5 }};
  let userPickedApiModel = false;
  let gpuSortCol = '';
  let gpuSortAsc = true;

  function escGpuHtml(s) {{
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }}

  function autoSelectApiModelForVram(totalVram) {{
    const apiSel = document.getElementById('gpuApiModelSelect');
    if (!apiSel || !API_OPEN_MODELS.length) return;
    let targetB = 30;
    if (totalVram >= 400) targetB = 500;
    else if (totalVram >= 120) targetB = 150;
    else if (totalVram >= 48) targetB = 70;
    else targetB = 30;
    let bestIdx = 0;
    let bestDist = Infinity;
    API_OPEN_MODELS.forEach((m, i) => {{
      const d = Math.abs((m.paramsB || 30) - targetB);
      if (d < bestDist) {{ bestDist = d; bestIdx = i; }}
    }});
    apiSel.value = String(bestIdx);
  }}

  function onGpuTierChange() {{
    if (!userPickedApiModel) {{
      const idx = parseInt((document.getElementById('gpuCalcSelect') || {{ value: '0' }}).value, 10) || 0;
      const g = GPU_CATALOG[idx] || GPU_CATALOG[0];
      const count = parseFloat((document.getElementById('gpuCountSlider') || {{ value: '1' }}).value) || 1;
      autoSelectApiModelForVram(g.vram_gb * count);
    }}
    calcGpuBudget();
  }}

  function onApiModelManualChange() {{
    userPickedApiModel = true;
    calcGpuBudget();
  }}

  function calcGpuBudget() {{
    const idx = parseInt((document.getElementById('gpuCalcSelect') || {{ value: '0' }}).value, 10) || 0;
    const g = GPU_CATALOG[idx] || GPU_CATALOG[0];
    const count = parseFloat(document.getElementById('gpuCountSlider').value) || 1;
    const hrs = parseFloat(document.getElementById('gpuHrsSlider').value) || 24;
    const days = parseFloat(document.getElementById('gpuDaysSlider').value) || 30;
    const dutyPct = parseFloat((document.getElementById('gpuDutySlider') || {{ value: '25' }}).value) || 25;
    const batchKey = String((document.getElementById('gpuBatchSelect') || {{ value: '1' }}).value || '1');
    const batchMult = BATCH_MULTS[batchKey] || 1.0;
    const spotOn = document.getElementById('gpuSpotToggle').checked;

    document.getElementById('gpuCountVal').textContent = count + '×';
    document.getElementById('gpuHrsVal').textContent = hrs + ' hrs/day';
    document.getElementById('gpuDaysVal').textContent = days + ' days/mo';
    const dutyEl = document.getElementById('gpuDutyVal');
    if (dutyEl) dutyEl.textContent = `${{dutyPct}}% active (${{100 - dutyPct}}% idle)`;

    const rateMultiplier = spotOn ? 0.65 : 1.0;
    const effHourly = g.hourly_usd * count * rateMultiplier;
    const dailyCost = effHourly * hrs;
    const monthlyCost = dailyCost * days;

    const totalVram = g.vram_gb * count;
    const effTokSec = Math.round(g.throughput_tok_sec * Math.pow(count, 0.72) * batchMult);
    const totalBw = g.bw_gbps * count;

    document.getElementById('gpuCalcCap').textContent = totalVram.toLocaleString() + ' GB VRAM';
    document.getElementById('gpuCalcSpeed').textContent = `${{totalBw.toLocaleString()}} GB/s · ~${{effTokSec.toLocaleString()}} tok/s (${{batchKey}}× batch)`;

    document.getElementById('gpuCalcMonthly').textContent = '$' + monthlyCost.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}}) + '/mo';
    document.getElementById('gpuCalcBreakdown').textContent = `$${{effHourly.toFixed(2)}}/hr (${{spotOn ? 'Spot -35%' : 'On-demand'}}) · $${{dailyCost.toFixed(2)}}/day`;

    const activeSecs = hrs * days * 3600 * (dutyPct / 100);
    const outM = (effTokSec * activeSecs) / 1e6;
    const inM = outM * 3.0;
    const per1m = outM > 0 ? (monthlyCost / outM) : 0;
    const capex = (g.approx_buy_usd || 2000) * count;
    const paybackMonths = monthlyCost > 0 ? (capex / monthlyCost) : 0;
    document.getElementById('gpuCalcPer1M').textContent = outM > 0 ? ('$' + per1m.toFixed(2) + ' / 1M') : 'N/A';
    document.getElementById('gpuCalcPayback').textContent = `Buy CapEx ~$${{capex.toLocaleString()}} ≈ ${{paybackMonths.toFixed(1)}} mo rent`;

    const apiSel = document.getElementById('gpuApiModelSelect');
    const apiIdx = apiSel ? (parseInt(apiSel.value, 10) || 0) : 0;
    const apiModel = API_OPEN_MODELS[apiIdx] || API_OPEN_MODELS[0];
    const apiMoEl = document.getElementById('gpuCalcApiMonthly');
    const apiBrEl = document.getElementById('gpuCalcApiBreakdown');
    const verdictEl = document.getElementById('gpuThreeWayVerdict');

    if (apiModel && apiMoEl && apiBrEl && verdictEl) {{
      const fmtUsd = (v) => '$' + v.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
      const medIn = (apiModel.medIn1m && apiModel.medIn1m > apiModel.in1m) ? apiModel.medIn1m : apiModel.in1m * 1.5;
      const medOut = (apiModel.medOut1m && apiModel.medOut1m > apiModel.out1m) ? apiModel.medOut1m : apiModel.out1m * 1.5;
      const apiLowUsd = (inM * apiModel.in1m) + (outM * apiModel.out1m);
      const apiMedUsd = (inM * medIn) + (outM * medOut);
      const apiLowFmt = fmtUsd(apiLowUsd);
      const apiMedFmt = fmtUsd(apiMedUsd);
      const podFmt = fmtUsd(monthlyCost) + '/mo';

      apiMoEl.textContent = `${{apiLowFmt}} - ${{apiMedFmt}}/mo`;
      apiBrEl.textContent = `${{outM.toFixed(1)}}M out + ${{inM.toFixed(1)}}M in · budget to regional/SLA ($0 idle)`;

      const modelLink = `<a href="models/${{escGpuHtml(apiModel.slug)}}.html"><strong>${{escGpuHtml(apiModel.name)}}</strong></a>`;
      const summaryLine = `<div style="margin-top:6px;font-size:0.83rem;color:var(--muted);">3-Way Summary: <strong>API</strong> ${{apiLowFmt}} - ${{apiMedFmt}}/mo (${{outM.toFixed(1)}}M out + ${{inM.toFixed(1)}}M in on ${{modelLink}}) · <strong>Cloud Pod</strong> ${{podFmt}} ($${{per1m.toFixed(2)}}/1M out) · <strong>Buy</strong> ~$${{capex.toLocaleString()}} upfront (~${{paybackMonths.toFixed(1)}} mo payback).</div>`;

      if (apiMedUsd < monthlyCost) {{
        verdictEl.style.background = 'rgba(56,189,248,0.12)';
        verdictEl.style.borderColor = 'var(--accent)';
        verdictEl.innerHTML = `💡 <strong>Pay-Per-Token API Wins (saves ${{fmtUsd(monthlyCost - apiMedUsd)}} - ${{fmtUsd(monthlyCost - apiLowUsd)}}/mo):</strong> At <strong>${{dutyPct}}% duty cycle</strong> and <strong>${{batchKey}}× batch concurrency</strong>, even median regional/SLA endpoints for ${{modelLink}} beat renting a dedicated pod because idle minutes cost $0.${{summaryLine}}`;
      }} else if (apiLowUsd < monthlyCost && monthlyCost <= apiMedUsd) {{
        verdictEl.style.background = 'rgba(245,158,11,0.12)';
        verdictEl.style.borderColor = 'var(--warn)';
        verdictEl.innerHTML = `⚖️ <strong>Crossover Zone (Depends on Provider / Region):</strong> Budget endpoints (${{apiLowFmt}}/mo) beat renting this pod (${{podFmt}}), while typical regional/SLA providers (~${{apiMedFmt}}/mo) cost more than the pod at <strong>${{dutyPct}}% duty cycle</strong> and <strong>${{batchKey}}× batch</strong>.${{summaryLine}}`;
      }} else {{
        verdictEl.style.background = 'rgba(16,185,129,0.12)';
        verdictEl.style.borderColor = 'var(--accent-green)';
        verdictEl.innerHTML = `🚀 <strong>Batched Cloud GPU Pod Wins (saves ${{fmtUsd(apiLowUsd - monthlyCost)}} - ${{fmtUsd(apiMedUsd - monthlyCost)}}/mo):</strong> At <strong>${{dutyPct}}% duty cycle</strong> and <strong>${{batchKey}}× vLLM concurrency</strong> (~${{effTokSec.toLocaleString()}} tok/s), renting this pod beats even the lowest live pay-per-token endpoint for ${{modelLink}}.${{summaryLine}}`;
      }}
    }}
  }}

  function filterGpuVram(minGb, btn) {{
    document.querySelectorAll('#gpuVramFilters .filter-pill').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    document.querySelectorAll('#gpuTableBody .gpu-row').forEach(r => {{
      const v = parseFloat(r.getAttribute('data-vram') || '0');
      r.style.display = (v >= minGb) ? '' : 'none';
    }});
  }}

  function sortGpuTable(col) {{
    if (gpuSortCol === col) gpuSortAsc = !gpuSortAsc;
    else {{ gpuSortCol = col; gpuSortAsc = true; }}
    const tbody = document.getElementById('gpuTableBody');
    const rows = Array.from(tbody.querySelectorAll('.gpu-row'));
    rows.sort((a, b) => {{
      const va = parseFloat(a.getAttribute('data-' + col) || '0');
      const vb = parseFloat(b.getAttribute('data-' + col) || '0');
      return gpuSortAsc ? (va - vb) : (vb - va);
    }});
    rows.forEach(r => tbody.appendChild(r));
  }}

  autoSelectApiModelForVram(GPU_CATALOG[0].vram_gb);
  calcGpuBudget();
</script>
"""
    page += shared_footer(config, updated_str, prefix="")
    return page

def build_benchmarks_page(models, config, updated_str):
    base_url = config["base_url"].rstrip("/")
    canonical = f"{base_url}/benchmarks.html"
    title = "2026 LLM Serving & API Cost Benchmarks: vLLM, ExLlamaV2, Ollama & Cloud GPU Break-Even"
    desc = "Live 2026 LLM serving benchmarks across 440+ models: API vs dedicated Cloud GPU break-even, vLLM / ExLlamaV2 / Ollama KV-cache VRAM scaling (8K-128K), and cheapest APIs ranked."

    primary = [m for m in models if not m["is_secondary"]]
    a100_mo = round(config["gpu_tiers"][1]["hourly_usd"] * 24 * 30, 2)
    h100_mo = round(config["gpu_tiers"][2]["hourly_usd"] * 24 * 30, 2)

    # Guide 1: Break-even rows across top flagship & open-weight models
    breakeven_rows = ""
    for m in primary[:18]:
        mo_2_5m = ((2.0 * m["input_1m"]) + (0.5 * m["output_1m"])) * 30.0
        mo_12_5m = ((10.0 * m["input_1m"]) + (2.5 * m["output_1m"])) * 30.0
        mo_60m = ((50.0 * m["input_1m"]) + (10.0 * m["output_1m"])) * 30.0
        gpu = config["gpu_tiers"][m["gpu_tier_idx"]]
        daily_gpu = gpu["hourly_usd"] * 24.0
        be_tokens = round(daily_gpu / max(m["blended_1m"], 0.05), 1)
        breakeven_rows += f"""
        <tr>
          <td><a href="models/{m['slug']}.html"><strong>{html.escape(m['name'])}</strong></a></td>
          <td>{"Open-Weight" if m["is_open_weight"] else "Proprietary API"}</td>
          <td>{format_price(m['input_1m'])} / {format_price(m['output_1m'])}</td>
          <td>${mo_2_5m:,.2f}/mo</td>
          <td>${mo_12_5m:,.2f}/mo</td>
          <td>${mo_60m:,.2f}/mo</td>
          <td><strong>~{be_tokens}M/day</strong> ({html.escape(gpu['name'].split('(')[0].strip())})</td>
        </tr>"""

    # Sensitivity breakdown using #1 flagship frontier model vs A100 80GB
    sens_model = next((m for m in primary if m["input_1m"] >= 1.0), primary[0])
    sens_scenarios = [
        ("100% Util · $0 Ops · 80/20 In/Out", "Steady 24/7 batch, input-heavy", 1.0, 0.0, 0.80),
        ("100% Util · $0 Ops · 50/50 In/Out", "Steady 24/7, output-heavy", 1.0, 0.0, 0.50),
        ("50% Util · $300 Ops · 80/20 In/Out", "Daytime traffic / idle overnight + ops", 0.50, 300.0, 0.80),
        ("30% Util · $500 Ops · 80/20 In/Out", "Bursty SaaS + scaling/ops overhead", 0.30, 500.0, 0.80),
    ]
    sens_rows = ""
    for sc_label, sc_note, util_frac, ops_mo, in_frac in sens_scenarios:
        out_frac = 1.0 - in_frac
        blended = (in_frac * sens_model["input_1m"]) + (out_frac * sens_model["output_1m"])
        eff_mo = (a100_mo / util_frac) + ops_mo
        be_m_day = (eff_mo / 30.0) / max(blended, 0.01)
        sens_rows += f"""
        <tr>
          <td><strong>{html.escape(sc_label)}</strong><br/><small style="color:var(--muted)">{html.escape(sc_note)}</small></td>
          <td>${blended:.2f} / 1M</td>
          <td>${eff_mo:,.0f}/mo</td>
          <td><strong style="color:var(--accent-green)">~{be_m_day:.1f}M tokens/day</strong></td>
        </tr>"""

    # Guide 2: KV Cache VRAM scaling for common open-weight sizes
    kv_sizes = [
        ("8B (Llama 3.1 8B / Qwen3 8B)", 8.0),
        ("14B (Phi-4 / Qwen3 14B)", 14.0),
        ("32B (Qwen3 32B / Qwen2.5 Coder)", 32.0),
        ("70B (Llama 3.3 70B / Qwen 72B)", 70.0),
        ("123B (Mistral Large)", 123.0),
        ("235B MoE (Qwen3 235B-A22B)", 235.0),
    ]
    kv_rows = ""
    for label, p in kv_sizes:
        def q4_at(ctx):
            return round((p * 0.65) + max(0.0, (ctx - 8192) / 8192.0) * (p * 0.025), 1)
        def q8_at(ctx):
            return round((p * 1.15) + (max(0.0, (ctx - 8192) / 8192.0) * (p * 0.025) * 1.2), 1)
        kv_rows += f"""
        <tr>
          <td><strong>{html.escape(label)}</strong></td>
          <td>{q4_at(8192)} GB</td>
          <td>{q4_at(32768)} GB</td>
          <td><strong style="color:var(--accent-green)">{q4_at(131072)} GB</strong></td>
          <td>{q8_at(8192)} GB</td>
          <td>{q8_at(32768)} GB</td>
        </tr>"""

    # Guide 3: Cheapest primary models sorted by 10M/day (8M in + 2M out) monthly bill
    cheapest_sorted = sorted(primary, key=lambda x: (8.0 * x["input_1m"]) + (2.0 * x["output_1m"]))[:18]
    cheapest_rows = ""
    for rank, m in enumerate(cheapest_sorted, 1):
        mo_10m = ((8.0 * m["input_1m"]) + (2.0 * m["output_1m"])) * 30.0
        cheapest_rows += f"""
        <tr>
          <td>#{rank}</td>
          <td><a href="models/{m['slug']}.html"><strong>{html.escape(m['name'])}</strong></a></td>
          <td>{html.escape(m['provider'])}</td>
          <td>{"Open-Weight" if m["is_open_weight"] else "Proprietary API"}</td>
          <td>{format_price(m['input_1m'])}</td>
          <td>{format_price(m['output_1m'])}</td>
          <td><strong style="color:var(--accent-green)">${mo_10m:,.2f}/mo</strong></td>
        </tr>"""

    json_ld = {
        "@context": "https://schema.org",
        "@type": "Article",
        "headline": title,
        "description": desc,
        "url": canonical,
        "dateModified": updated_str,
        "author": {"@type": "Organization", "name": config["site_name"]},
    }

    page = shared_head(title, desc, canonical, config, json_ld=json_ld)
    page += shared_nav(prefix="", config=config)
    page += f"""
<main class="container">
  <section class="hero">
    <span class="badge">Live Data Benchmarks · Updated {updated_str}</span>
    <h1>2026 LLM API Cost, Cloud GPU Break-Even &amp; VRAM Benchmarks</h1>
    <p>Data-backed engineering guides generated directly from live API pricing across {len(models):,} models—showing exact GPU break-even thresholds, long-context KV-cache VRAM scaling, and lowest-cost inference tiers.</p>
  </section>

  <div class="card" id="breakeven" style="margin-bottom:24px;">
    <span class="badge badge-green">Report 1</span>
    <h2>LLM API vs. Dedicated Cloud GPU Break-Even (2026)</h2>
    <p style="color:var(--muted);font-size:0.92rem;margin-bottom:12px;">
      An on-demand <strong>NVIDIA A100 80GB</strong> runs roughly <strong>${a100_mo:,.0f}/mo</strong> (24/7 @ $1.39/hr) and an <strong>H100 SXM</strong> runs <strong>${h100_mo:,.0f}/mo</strong> (@ $2.69/hr). Here is how live API bills compare at Startup (2.5M tokens/day), Scale-Up (12.5M/day), and Agent Fleet (60M/day) workloads:
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Type</th>
            <th>In / Out per 1M</th>
            <th>2.5M/day</th>
            <th>12.5M/day</th>
            <th>60M/day</th>
            <th>GPU Break-Even</th>
          </tr>
        </thead>
        <tbody>{breakeven_rows}</tbody>
      </table>
    </div>

    <h3 style="margin-top:24px;margin-bottom:8px;">Utilization, Ops Overhead &amp; Output-Mix Sensitivity</h3>
    <p style="color:var(--muted);font-size:0.9rem;margin-bottom:10px;">
      Comparing <strong><a href="models/{sens_model['slug']}.html">{html.escape(sens_model['name'])}</a></strong> ({format_price(sens_model['input_1m'])} in / {format_price(sens_model['output_1m'])} out per 1M) against an <strong>NVIDIA A100 80GB</strong> (${a100_mo:,.0f}/mo base). Lower utilization, driver/scaling ops, or output-heavy mixes shift the break-even significantly:
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Operating Scenario</th>
            <th>Blended API Rate</th>
            <th>Effective GPU + Ops Cost</th>
            <th>Break-Even Volume</th>
          </tr>
        </thead>
        <tbody>{sens_rows}</tbody>
      </table>
    </div>
    <p style="color:var(--muted);font-size:0.86rem;margin-top:10px;">
      🎛️ <a href="models/{sens_model['slug']}.html">Click any model above to slide Utilization (20%–100%), Ops Overhead, and Input/Output Mix live →</a>
    </p>
  </div>

  <div class="card" id="vram-scaling" style="margin-bottom:24px;">
    <span class="badge">Report 2</span>
    <h2>Local LLM VRAM &amp; KV-Cache Scaling (8K vs. 32K vs. 128K Context)</h2>
    <p style="color:var(--muted);font-size:0.92rem;margin-bottom:12px;">
      Many local LLM guides only measure model weights at 2K–4K context. Once you push context to 32K or 128K tokens, KV-cache memory grows significantly—for example, a 70B Q4 model jumps from <strong>45.5 GB</strong> (8K) to <strong>71.8 GB</strong> (128K). Check your own hardware using <a href="vram-electricity-calculator.html">the interactive VRAM &amp; Electricity Calculator</a>.
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model Parameter Tier</th>
            <th>Q4 @ 8K Context</th>
            <th>Q4 @ 32K Context</th>
            <th>Q4 @ 128K Context</th>
            <th>Q8 @ 8K Context</th>
            <th>Q8 @ 32K Context</th>
          </tr>
        </thead>
        <tbody>{kv_rows}</tbody>
      </table>
    </div>
  </div>

  <div class="card" id="cheapest">
    <span class="badge badge-green">Report 3</span>
    <h2>Cheapest Production LLMs Ranked (10M Tokens/Day Workload)</h2>
    <p style="color:var(--muted);font-size:0.92rem;margin-bottom:12px;">
      Lowest blended-cost primary models (8M input + 2M output tokens/day = 300M tokens/month), ranked live:
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Rank</th>
            <th>Model</th>
            <th>Provider</th>
            <th>Type</th>
            <th>Input / 1M</th>
            <th>Output / 1M</th>
            <th>10M/day Monthly Bill</th>
          </tr>
        </thead>
        <tbody>{cheapest_rows}</tbody>
      </table>
    </div>
  </div>

  {render_cli_card(config)}
</main>
"""
    page += shared_footer(config, updated_str, prefix="")
    return page

def build_external_articles(models, config, updated_str):
    """Generate ready-to-publish Markdown articles for Dev.to / Hashnode / Medium in ./articles/."""
    articles_dir = os.path.join(BASE_DIR, "articles")
    os.makedirs(articles_dir, exist_ok=True)
    base_url = config["base_url"].rstrip("/")
    primary = [m for m in models if not m["is_secondary"]]

    # Article 1: API vs Cloud GPU Break-Even
    a1_rows = []
    for m in primary[:15]:
        mo_25 = ((20.0 * m["input_1m"]) + (5.0 * m["output_1m"])) * 30.0
        mo_60 = ((50.0 * m["input_1m"]) + (10.0 * m["output_1m"])) * 30.0
        gpu = config["gpu_tiers"][m["gpu_tier_idx"]]
        be = round((gpu["hourly_usd"] * 24.0) / max(m["blended_1m"], 0.05), 1)
        a1_rows.append(
            f"| [{m['name']}]({base_url}/models/{m['slug']}.html) | {format_price(m['input_1m'])} / {format_price(m['output_1m'])} | ${mo_25:,.2f}/mo | ${mo_60:,.2f}/mo | ~{be}M/day |"
        )
    art1 = f"""---
title: "LLM API vs. Dedicated Cloud GPU Break-Even Math in 2026 (Live Data)"
published: true
tags: ai, llm, gpu, cloud
canonical_url: {base_url}/benchmarks.html#breakeven
---

At what point does paying per-million API tokens become more expensive than renting a dedicated NVIDIA A100 (`$1.39/hr`, `~$1,001/mo`) or H100 (`$2.69/hr`, `~$1,937/mo`)?

Using live pricing pulled across {len(models)} models on [TokenBench]({base_url}/), here are the exact monthly bills and daily token break-even points:

| Model | Input / Output (1M) | 25M Tokens/Day | 60M Tokens/Day | Dedicated GPU Break-Even |
| :--- | :--- | :--- | :--- | :--- |
{chr(10).join(a1_rows)}

### Try It With Your Own Token Volume
* **Simulate all 260+ models simultaneously:** [{base_url}/]({base_url}/)
* **Compare home GPU electricity (`$/kWh`) vs. cloud rentals:** [{base_url}/vram-electricity-calculator.html]({base_url}/vram-electricity-calculator.html)
* **Check what fits on your local GPU in terminal:**
```bash
curl -sL {base_url}/tokenbench.py | python3 -
```
"""
    with open(os.path.join(articles_dir, "01-llm-api-vs-cloud-gpu-breakeven-2026.md"), "w", encoding="utf-8") as f:
        f.write(art1)

    # Article 2: Local LLM VRAM & KV-Cache Guide
    open_models = [m for m in primary if m["is_open_weight"]][:16]
    a2_rows = []
    for m in open_models:
        p = m["params_b"]
        q4_32k = round((p * 0.65) + max(0.0, (32768 - 8192) / 8192.0) * (p * 0.025), 1)
        a2_rows.append(
            f"| [{m['name']}]({base_url}/vram/{m['slug']}-vram-requirements.html) | ~{p:g}B | **{m['vram_int4']} GB** | {q4_32k} GB | {m['vram_int8']} GB | {m['vram_fp16']} GB |"
        )
    art2 = f"""---
title: "How Much VRAM Do Open-Weight LLMs Actually Need at 8K vs. 32K Context?"
published: true
tags: localllama, ollama, vllm, machinelearning
canonical_url: {base_url}/vram-electricity-calculator.html
---

Most VRAM cheat sheets only count model weights at tiny context lengths. Once you crank your context window up to 32K–128K tokens for coding or RAG, the KV cache adds gigabytes of extra VRAM.

Here are the exact requirements (weights + KV-cache headroom) across top open-weight models from [TokenBench]({base_url}/vram-electricity-calculator.html):

| Open-Weight Model | Params | Q4 @ 8K Context | Q4 @ 32K Context | Q8 @ 8K Context | FP16 @ 8K |
| :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(a2_rows)}

### Auto-Check Your GPU in 1 Second
Run the zero-dependency Python CLI (`nvidia-smi` + Apple Silicon Unified Memory detection) to see which models fit on your hardware right now with copy-paste `ollama run` and `vllm serve` commands:

```bash
curl -sL {base_url}/tokenbench.py | python3 -
```

Interactive calculator + electricity (`$/kWh`) estimator: [{base_url}/vram-electricity-calculator.html]({base_url}/vram-electricity-calculator.html)
"""
    with open(os.path.join(articles_dir, "02-local-llm-vram-kv-cache-guide-2026.md"), "w", encoding="utf-8") as f:
        f.write(art2)

    # Article 3: Cheapest LLM APIs Ranked
    cheapest = sorted(primary, key=lambda x: (8.0 * x["input_1m"]) + (2.0 * x["output_1m"]))[:18]
    a3_rows = []
    for i, m in enumerate(cheapest, 1):
        mo_10 = ((8.0 * m["input_1m"]) + (2.0 * m["output_1m"])) * 30.0
        a3_rows.append(
            f"| #{i} | [{m['name']}]({base_url}/models/{m['slug']}.html) | {m['provider']} | {format_price(m['input_1m'])} | {format_price(m['output_1m'])} | **${mo_10:,.2f}/mo** |"
        )
    art3 = f"""---
title: "Cheapest Production LLM APIs in 2026 (Ranked for 10M Tokens/Day)"
published: true
tags: ai, llm, openai, deepseek
canonical_url: {base_url}/benchmarks.html#cheapest
---

If you are running agents, batch classification, or summarization pipelines at 10M tokens/day (8M input + 2M output), token rates vary by over **100x** between providers.

Below is the live ranking updated {updated_str} via [TokenBench]({base_url}/):

| Rank | Model | Provider | Input / 1M | Output / 1M | 10M/Day Monthly Bill |
| :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(a3_rows)}

Compare side-by-side costs or simulate custom token ratios on the live dashboard: [{base_url}/]({base_url}/)
"""
    with open(os.path.join(articles_dir, "03-cheapest-llm-apis-ranked-by-workload-2026.md"), "w", encoding="utf-8") as f:
        f.write(art3)

def build_index_page(models, comparisons, config, updated_str, total_pages):
    base_url = config["base_url"].rstrip("/")
    canonical = f"{base_url}/"
    title = f"{config['site_name']} — {config['site_tagline']}"
    desc = "Compare live API token pricing across 300+ AI models (OpenAI, Anthropic, DeepSeek, Meta Llama, Qwen, Mistral, Google Gemini), simulate monthly workload bills, calculate LLM VRAM requirements, and compare Cloud GPU rental rates."

    json_ld = {
        "@context": "https://schema.org",
        "@type": "WebApplication",
        "name": config["site_name"],
        "url": canonical,
        "applicationCategory": "DeveloperApplication",
        "operatingSystem": "All",
        "description": desc,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}
    }

    display_models = [m for m in models if not m["is_secondary"]][:260]
    gpu_budget_monthly = round(config["gpu_tiers"][0]["hourly_usd"] * 24 * 30, 2)

    router_models_json = json.dumps([
        {
            "name": m["name"],
            "in1m": m["input_1m"],
            "cache1m": m["cache_read_1m"],
            "out1m": m["output_1m"],
            "batch": bool(m.get("supports_batch")),
        }
        for m in display_models
    ])

    default_budget_idx = next(
        (
            i for i, m in enumerate(display_models)
            if 0 < m["input_1m"] <= 0.35 and any(k in m["id"].lower() for k in ("flash", "mini", "deepseek-chat", "llama-3.1-8b", "qwen"))
        ),
        next((i for i, m in enumerate(display_models) if m["input_1m"] > 0), 0),
    )
    default_frontier_idx = next(
        (
            i for i, m in enumerate(display_models)
            if m["input_1m"] >= 1.0 and any(k in m["id"].lower() for k in ("claude-sonnet", "gpt-5", "gemini-2.5-pro", "claude-opus", "gpt-4o"))
        ),
        0,
    )

    router_budget_opts = f'<option value="__GPU_4090__">🖥️ Self-Hosted {html.escape(config["gpu_tiers"][0]["name"])} (${config["gpu_tiers"][0]["hourly_usd"]}/hr · ${gpu_budget_monthly:,.2f}/mo)</option>\n'
    router_frontier_opts = ""
    for idx, m in enumerate(display_models):
        label = f"{html.escape(m['name'])} ({format_price(m['input_1m'])} / {format_price(m['output_1m'])})"
        b_sel = " selected" if idx == default_budget_idx else ""
        f_sel = " selected" if idx == default_frontier_idx else ""
        router_budget_opts += f'            <option value="{idx}"{b_sel}>{label}</option>\n'
        router_frontier_opts += f'            <option value="{idx}"{f_sel}>{label}</option>\n'

    table_rows = ""
    for m in display_models:
        search_terms = f"{m['name'].lower()} {m['provider'].lower()} {m['id'].lower()} {'open-weight' if m['is_open_weight'] else 'proprietary api'}"
        gpu_monthly = round(config["gpu_tiers"][m["gpu_tier_idx"]]["hourly_usd"] * 24 * 30, 2)
        default_monthly = ((2.0 * m["input_1m"]) + (0.5 * m["output_1m"])) * 30.0
        cache_val = m.get("cache_read_1m")
        cache_attr = f"{cache_val}" if cache_val is not None else ""
        cache_sub = f'<br/><small class="cache-rate" style="color:var(--accent-green)">Cache: {format_price(cache_val)}</small>' if cache_val is not None else ""
        if m["is_open_weight"]:
            vram_col = f'<a href="vram/{m["slug"]}-vram-requirements.html"><strong>{m["vram_int4"]} GB</strong></a> <small style="color:var(--accent-green)">(Open)</small>'
        else:
            vram_col = f'<a href="vram/{m["slug"]}-vram-requirements.html" style="color:var(--muted)" title="Proprietary API — click for open-weight equivalent VRAM">API (~{m["vram_int4"]} GB eq.)</a>'

        table_rows += f"""
        <tr class="model-row" data-name="{html.escape(search_terms)}" data-model-name="{html.escape(m['name'])}" data-provider="{html.escape(m['provider'])}" data-open="{'1' if m['is_open_weight'] else '0'}" data-in="{m['input_1m']}" data-cache="{cache_attr}" data-out="{m['output_1m']}" data-batch="{'1' if m.get('supports_batch') else '0'}" data-ctx="{m['context_length']}" data-vram="{m['vram_int4']}" data-gpu="{gpu_monthly}" data-monthly="{default_monthly:.2f}">
          <td><a href="models/{m['slug']}.html"><strong>{html.escape(m['name'])}</strong></a><br/><small style="color:var(--muted)">{html.escape(m['id'])}</small></td>
          <td>{html.escape(m['provider'])}</td>
          <td class="in-cell">{format_price(m['input_1m'])}{cache_sub}</td>
          <td class="out-cell">{format_price(m['output_1m'])}</td>
          <td class="sim-cell"><strong>${default_monthly:,.2f}/mo</strong></td>
          <td>{m['context_length']:,}</td>
          <td>{vram_col}</td>
          <td><a href="models/{m['slug']}.html">Calculator →</a></td>
        </tr>
        """

    comp_links = ""
    for c_slug, m1, m2 in comparisons[:90]:
        comp_links += f"""
        <a href="compare/{c_slug}.html" class="card" style="display:block;padding:14px 18px;text-decoration:none;">
          <strong style="color:#fff;">{html.escape(m1['name'])} vs {html.escape(m2['name'])}</strong>
          <div style="color:var(--muted);font-size:0.85rem;margin-top:4px;">{format_price(m1['input_1m'])}/1M vs {format_price(m2['input_1m'])}/1M input tokens →</div>
        </a>
        """

    aff_main = config["affiliates"]["runpod"]
    aff_sec = config["affiliates"]["vastai"]

    page = shared_head(title, desc, canonical, config, json_ld=json_ld)
    page += shared_nav(prefix="", config=config)
    page += f"""
<main class="container">
  <section class="hero">
    <span class="badge">Auto-Updated Daily · {total_pages:,}+ Live AI Pricing &amp; VRAM Calculators</span>
    <h1>AI API Token Cost, VRAM &amp; Cloud GPU Break-Even Engine</h1>
    <p>Instantly compare per-million token costs across OpenAI, Anthropic, Google, DeepSeek, Qwen, Mistral, and Meta Llama models—and simulate real-world caching, multi-step agent loops, hybrid routing, and GPU break-even across all {len(display_models)} live models.</p>
  </section>

  <div class="card" style="margin-bottom:24px;border-color:rgba(56,189,248,0.4);">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
      <div>
        <span class="badge badge-green" style="margin-bottom:4px;">Live Batch &amp; Agent Workload Simulator</span>
        <h2 style="margin-bottom:2px;">Simulate Your Monthly Bill Across All {len(display_models)} Models</h2>
      </div>
      <div class="filter-bar" style="margin-bottom:0;" id="workloadPresets">
        <button type="button" class="filter-pill" onclick="setWorkloadPreset(200000, 50000, 0, 1, false, this)">Indie App (250K/day)</button>
        <button type="button" class="filter-pill active" onclick="setWorkloadPreset(2000000, 500000, 0, 1, false, this)">Startup (2.5M/day)</button>
        <button type="button" class="filter-pill" onclick="setWorkloadPreset(9000000, 1000000, 70, 1, false, this)">RAG Q&amp;A (10M · 70% Cache)</button>
        <button type="button" class="filter-pill" onclick="setWorkloadPreset(3000000, 1000000, 60, 4, false, this)">Coding Agent (4× · 60% Cache)</button>
        <button type="button" class="filter-pill" onclick="setWorkloadPreset(20000000, 5000000, 40, 1, true, this)">Batch Pipeline (-50% Async)</button>
      </div>
    </div>
    <div class="grid-2" style="margin:12px 0 4px;">
      <div class="slider-group" style="margin-bottom:4px;">
        <label><span>Daily Input Tokens (Base)</span> <span id="simInLabel" style="color:var(--accent)">2,000,000 / day</span></label>
        <input type="range" id="simInSlider" min="100000" max="100000000" step="100000" value="2000000" oninput="updateWorkloadSim()" />
      </div>
      <div class="slider-group" style="margin-bottom:4px;">
        <label><span>Daily Output Tokens (Base)</span> <span id="simOutLabel" style="color:var(--accent)">500,000 / day</span></label>
        <input type="range" id="simOutSlider" min="50000" max="40000000" step="50000" value="500000" oninput="updateWorkloadSim()" />
      </div>
      <div class="slider-group" style="margin-bottom:4px;">
        <label><span>Prompt Cache Hit Rate <small style="color:var(--muted);font-weight:400;">(live cache rates)</small></span> <span id="simCacheLabel" style="color:var(--accent-green)">0% (no caching)</span></label>
        <input type="range" id="simCacheSlider" min="0" max="90" step="5" value="0" oninput="updateWorkloadSim()" />
      </div>
      <div class="slider-group" style="margin-bottom:4px;">
        <label><span>Agent Loop / Retry Multiplier</span> <span id="simMultLabel" style="color:var(--accent)">1× (single-turn)</span></label>
        <input type="range" id="simMultSlider" min="1" max="10" step="1" value="1" oninput="updateWorkloadSim()" />
      </div>
    </div>
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-top:10px;padding-top:10px;border-top:1px dashed var(--border);">
      <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
        <label style="display:inline-flex;align-items:center;gap:7px;font-size:0.86rem;font-weight:600;cursor:pointer;color:var(--text);">
          <input type="checkbox" id="simBatchToggle" onchange="updateWorkloadSim()" style="width:auto;accent-color:var(--accent-green);cursor:pointer;" />
          Async Batch API (-50% on supported APIs)
        </label>
        <div class="filter-bar" style="margin-bottom:0;" id="currencyToggle">
          <button type="button" class="filter-pill active" data-cur="USD" onclick="setCurrency('USD', this)">USD ($)</button>
          <button type="button" class="filter-pill" data-cur="EUR" onclick="setCurrency('EUR', this)">EUR (€)</button>
          <button type="button" class="filter-pill" data-cur="INR" onclick="setCurrency('INR', this)">INR (₹)</button>
        </div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button type="button" class="btn-ghost" onclick="exportTableCsv(this)">⬇️ Export CSV</button>
        <button type="button" class="btn-ghost" onclick="copyIndexLink(this)">🔗 Copy Shareable Link</button>
      </div>
    </div>
    <div style="margin-top:8px;">
      <small style="color:var(--muted);">💡 <span id="simMixLabel" style="color:var(--text);font-weight:600;">Effective Volume: 2,000,000 in / 500,000 out per day (80% / 20%)</span> · Click any column header below (e.g. <strong>Est. Monthly</strong> or <strong>Input / 1M</strong>) to sort all models from cheapest to most expensive.</small>
    </div>
  </div>

  <div class="card" id="hybridRouter" style="margin-bottom:24px;border-color:rgba(16,185,129,0.4);">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px;">
      <div>
        <span class="badge badge-green" style="margin-bottom:4px;">Hybrid Model Router Simulator</span>
        <h2 style="margin-bottom:2px;">Route Traffic Between Any 2 Models (or Self-Hosted GPU)</h2>
      </div>
      <span id="routerSplitBadge" class="badge" style="margin-bottom:0;">80% Budget / 20% Frontier</span>
    </div>
    <p style="color:var(--muted);font-size:0.9rem;margin-bottom:14px;">Using your simulator workload above, estimate savings from routing routine prompts to a fast model or dedicated RTX 4090 GPU while keeping complex reasoning on a frontier model.</p>
    <div class="grid-2" style="margin:0 0 12px;">
      <div>
        <label style="display:block;font-size:0.85rem;font-weight:600;color:var(--muted);margin-bottom:6px;">Budget / Fast Tier (or Self-Hosted GPU)</label>
        <select id="routerBudget" onchange="updateHybridRouter()">
          {router_budget_opts}
        </select>
      </div>
      <div>
        <label style="display:block;font-size:0.85rem;font-weight:600;color:var(--muted);margin-bottom:6px;">Frontier / Complex Tier</label>
        <select id="routerFrontier" onchange="updateHybridRouter()">
          {router_frontier_opts}
        </select>
      </div>
    </div>
    <div class="slider-group" style="margin-bottom:14px;">
      <label><span>Traffic Handled by Budget Tier</span> <span id="routerShareLabel" style="color:var(--accent-green)">80% Budget / 20% Frontier</span></label>
      <input type="range" id="routerShareSlider" min="0" max="100" step="5" value="80" oninput="updateHybridRouter()" />
    </div>
    <div class="grid-3" style="margin:0 0 12px;">
      <div style="padding:14px;border-radius:10px;background:#0b0f19;border:1px solid var(--border);">
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">100% Frontier Monthly Bill</div>
        <strong id="routerFrontierCost" style="font-size:1.35rem;color:#fff;">$0.00/mo</strong>
        <div id="routerFrontierNote" style="font-size:0.78rem;color:var(--muted);margin-top:3px;">—</div>
      </div>
      <div style="padding:14px;border-radius:10px;background:#0b0f19;border:1px solid var(--border);">
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Hybrid Routed Monthly Bill</div>
        <strong id="routerHybridCost" style="font-size:1.35rem;color:var(--accent);">$0.00/mo</strong>
        <div id="routerHybridNote" style="font-size:0.78rem;color:var(--muted);margin-top:3px;">—</div>
      </div>
      <div style="padding:14px;border-radius:10px;background:rgba(16,185,129,0.1);border:1px solid var(--accent-green);">
        <div style="font-size:0.8rem;color:var(--accent-green);margin-bottom:4px;">Estimated Hybrid Savings</div>
        <strong id="routerSavings" style="font-size:1.35rem;color:var(--accent-green);">$0.00/mo</strong>
        <div id="routerAnnualNote" style="font-size:0.78rem;color:var(--text);margin-top:3px;">—</div>
      </div>
    </div>
    <div id="routerVerdict" style="font-size:0.88rem;color:var(--muted);"></div>
  </div>

  <div class="affiliate-box">
    <div>
      <span class="badge badge-green">Featured Infrastructure Deals</span>
      <h3>Building an AI Product or Running Open-Weight LLMs?</h3>
      <p style="color:var(--muted);">Deploy dedicated RTX 4090, A100, and H100 GPUs from $0.20/hr with instant PyTorch, vLLM, and Ollama templates.</p>
    </div>
    <div style="display:flex;gap:12px;flex-wrap:wrap;">
      <a href="{html.escape(aff_main['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="index_banner_runpod" class="btn-cta">{html.escape(aff_main['cta_text'])}</a>
      <a href="{html.escape(aff_sec['url'])}" target="_blank" rel="nofollow sponsored" data-track-cta="index_banner_vastai" class="btn-cta btn-green">{html.escape(aff_sec['cta_text'])}</a>
    </div>
  </div>
  {render_cli_card(config)}
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
      <h2>Live AI Model Pricing &amp; VRAM Directory (Per 1M Tokens)</h2>
      <input type="text" id="searchInput" placeholder="Filter models (e.g. gpt-5, claude, deepseek, llama, qwen, mistral)..." style="max-width:380px;" oninput="filterTable()" />
    </div>
    <div class="filter-bar" id="providerFilters">
      <button type="button" class="filter-pill active" onclick="setQuickFilter('', this)">All ({len(display_models)})</button>
      <button type="button" class="filter-pill" onclick="setQuickFilter('OPEN_ONLY', this)">🟢 Open-Weight Only</button>
      <button type="button" class="filter-pill" onclick="setQuickFilter('openai', this)">OpenAI</button>
      <button type="button" class="filter-pill" onclick="setQuickFilter('anthropic', this)">Anthropic</button>
      <button type="button" class="filter-pill" onclick="setQuickFilter('google', this)">Google</button>
      <button type="button" class="filter-pill" onclick="setQuickFilter('deepseek', this)">DeepSeek</button>
      <button type="button" class="filter-pill" onclick="setQuickFilter('llama', this)">Meta Llama</button>
      <button type="button" class="filter-pill" onclick="setQuickFilter('qwen', this)">Qwen</button>
      <button type="button" class="filter-pill" onclick="setQuickFilter('mistral', this)">Mistral</button>
      <button type="button" class="filter-pill" onclick="setQuickFilter('grok', this)">xAI Grok</button>
    </div>
    <div class="table-wrap">
      <table id="pricingTable">
        <thead>
          <tr>
            <th class="sortable" onclick="sortTable('name')">Model Name ↕</th>
            <th class="sortable" onclick="sortTable('provider')">Provider ↕</th>
            <th class="sortable" onclick="sortTable('in')">Input / 1M ↕</th>
            <th class="sortable" onclick="sortTable('out')">Output / 1M ↕</th>
            <th class="sortable" onclick="sortTable('monthly')" style="color:var(--accent)">Est. Monthly ↕</th>
            <th class="sortable" onclick="sortTable('ctx')">Context ↕</th>
            <th class="sortable" onclick="sortTable('vram')">Q4 VRAM / Type ↕</th>
            <th>Calculator</th>
          </tr>
        </thead>
        <tbody id="modelTableBody">
          {table_rows}
        </tbody>
      </table>
    </div>
  </div>

  <section id="comparisons" style="margin-top:42px;">
    <h2 style="color:#fff;margin-bottom:10px;">Popular Head-to-Head Model Cost Comparisons</h2>
    <p style="color:var(--muted);margin-bottom:18px;">Click any pair below to view interactive side-by-side token calculators and monthly cost breakdowns.</p>
    <div class="grid-3">
      {comp_links}
    </div>
  </section>
</main>
<script>
  const CANONICAL_URL = {json.dumps(canonical)};
  const MODELS_DATA = {router_models_json};
  const GPU_4090_MONTHLY = {gpu_budget_monthly};
  const RUNPOD_URL = {json.dumps(aff_main['url'])};
  const CURRENCIES = {{
    USD: {{ sym: '$', rate: 1.0 }},
    EUR: {{ sym: '€', rate: 0.92 }},
    INR: {{ sym: '₹', rate: 90.0 }}
  }};
  let currentCur = 'USD';
  let currentMode = '';
  let sortCol = '';
  let sortAsc = true;

  function fmtRate(usdRate) {{
    const cfg = CURRENCIES[currentCur] || CURRENCIES.USD;
    const val = usdRate * cfg.rate;
    if (val === 0) return cfg.sym + '0.00';
    if (val < 1) return cfg.sym + val.toFixed(4).replace(/\\.?0+$/, '');
    return cfg.sym + val.toFixed(2);
  }}

  function fmtMoney(usdVal) {{
    const cfg = CURRENCIES[currentCur] || CURRENCIES.USD;
    const val = usdVal * cfg.rate;
    return cfg.sym + val.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
  }}

  function setCurrency(cur, btn) {{
    if (!CURRENCIES[cur]) return;
    currentCur = cur;
    document.querySelectorAll('#currencyToggle .filter-pill').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    updateWorkloadSim();
  }}

  function setWorkloadPreset(inVal, outVal, cachePct, mult, batchOn, btn) {{
    document.getElementById('simInSlider').value = inVal;
    document.getElementById('simOutSlider').value = outVal;
    document.getElementById('simCacheSlider').value = cachePct;
    document.getElementById('simMultSlider').value = mult;
    document.getElementById('simBatchToggle').checked = !!batchOn;
    if (btn) {{
      document.querySelectorAll('#workloadPresets .filter-pill').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
    }}
    updateWorkloadSim();
  }}

  function calcModelMonthlyUsd(inRate, cacheRateStr, outRate, hasBatch, effIn, effOut, cachePct, batchOn) {{
    let eIn = inRate;
    if (cacheRateStr !== '' && cacheRateStr !== null && cacheRateStr !== undefined && cachePct > 0) {{
      const cRate = parseFloat(cacheRateStr);
      if (!isNaN(cRate)) {{
        eIn = ((1 - cachePct / 100) * inRate) + ((cachePct / 100) * cRate);
      }}
    }}
    let monthly = (((effIn / 1e6) * eIn) + ((effOut / 1e6) * outRate)) * 30;
    if (batchOn && hasBatch) monthly *= 0.5;
    return monthly;
  }}

  function updateWorkloadSim() {{
    const baseIn = parseFloat(document.getElementById('simInSlider').value);
    const baseOut = parseFloat(document.getElementById('simOutSlider').value);
    const cachePct = parseFloat(document.getElementById('simCacheSlider').value);
    const mult = parseFloat(document.getElementById('simMultSlider').value);
    const batchOn = document.getElementById('simBatchToggle').checked;

    const effIn = baseIn * mult;
    const effOut = baseOut * mult;

    document.getElementById('simInLabel').textContent = baseIn.toLocaleString() + ' / day';
    document.getElementById('simOutLabel').textContent = baseOut.toLocaleString() + ' / day';
    document.getElementById('simCacheLabel').textContent = cachePct > 0 ? cachePct + '% hit (where supported)' : '0% (no caching)';
    document.getElementById('simMultLabel').textContent = mult === 1 ? '1× (single-turn)' : mult + '× agent loop (' + (effIn + effOut).toLocaleString() + ' tok/day)';

    const totalTok = Math.max(1, effIn + effOut);
    const inPct = Math.round((effIn / totalTok) * 100);
    const outPct = 100 - inPct;
    const mixEl = document.getElementById('simMixLabel');
    if (mixEl) {{
      mixEl.textContent = `Effective Volume: ${{effIn.toLocaleString()}} in / ${{effOut.toLocaleString()}} out per day (${{inPct}}% / ${{outPct}}%)${{cachePct > 0 ? ' · ' + cachePct + '% cached' : ''}}${{batchOn ? ' · -50% Batch' : ''}}`;
    }}

    const rows = document.querySelectorAll('.model-row');
    rows.forEach(r => {{
      const inRate = parseFloat(r.getAttribute('data-in') || '0');
      const cacheStr = r.getAttribute('data-cache');
      const outRate = parseFloat(r.getAttribute('data-out') || '0');
      const hasBatch = r.getAttribute('data-batch') === '1';
      const gpuRate = parseFloat(r.getAttribute('data-gpu') || '999999');

      const inCell = r.querySelector('.in-cell');
      if (inCell) {{
        const cHtml = (cacheStr !== null && cacheStr !== '')
          ? '<br/><small class="cache-rate" style="color:var(--accent-green)">Cache: ' + fmtRate(parseFloat(cacheStr)) + '</small>'
          : '';
        inCell.innerHTML = fmtRate(inRate) + cHtml;
      }}
      const outCell = r.querySelector('.out-cell');
      if (outCell) outCell.textContent = fmtRate(outRate);

      const monthly = calcModelMonthlyUsd(inRate, cacheStr, outRate, hasBatch, effIn, effOut, cachePct, batchOn);
      r.setAttribute('data-monthly', monthly.toFixed(4));
      const cell = r.querySelector('.sim-cell');
      if (cell) {{
        const fmt = fmtMoney(monthly) + '/mo';
        const batchBadge = (batchOn && hasBatch) ? '<br/><small style="color:var(--accent)">Batch -50%</small>' : '';
        if (monthly > gpuRate) {{
          cell.innerHTML = '<strong>' + fmt + '</strong>' + batchBadge + '<br/><small style="color:var(--accent-green)">💡 GPU Cheaper</small>';
        }} else {{
          cell.innerHTML = '<strong>' + fmt + '</strong>' + batchBadge;
        }}
      }}
    }});
    if (sortCol === 'monthly') sortTable('monthly', true);
    updateHybridRouter();
  }}

  function updateHybridRouter() {{
    const budgetSel = document.getElementById('routerBudget');
    const frontierSel = document.getElementById('routerFrontier');
    const shareEl = document.getElementById('routerShareSlider');
    if (!budgetSel || !frontierSel || !shareEl || !MODELS_DATA.length) return;

    const baseIn = parseFloat(document.getElementById('simInSlider').value);
    const baseOut = parseFloat(document.getElementById('simOutSlider').value);
    const cachePct = parseFloat(document.getElementById('simCacheSlider').value);
    const mult = parseFloat(document.getElementById('simMultSlider').value);
    const batchOn = document.getElementById('simBatchToggle').checked;
    const effIn = baseIn * mult;
    const effOut = baseOut * mult;

    const sharePct = parseFloat(shareEl.value);
    const budgetFrac = sharePct / 100;
    const frontierFrac = 1 - budgetFrac;
    document.getElementById('routerShareLabel').textContent = `${{sharePct}}% Budget / ${{100 - sharePct}}% Frontier`;
    document.getElementById('routerSplitBadge').textContent = `${{sharePct}}% Budget / ${{100 - sharePct}}% Frontier`;

    const fModel = MODELS_DATA[parseInt(frontierSel.value, 10)] || MODELS_DATA[0];
    const frontierFullUsd = calcModelMonthlyUsd(fModel.in1m, fModel.cache1m, fModel.out1m, fModel.batch, effIn, effOut, cachePct, batchOn);
    const frontierPartUsd = frontierFullUsd * frontierFrac;

    let budgetPartUsd = 0;
    let budgetName = '';
    const isGpuBudget = budgetSel.value === '__GPU_4090__';
    if (isGpuBudget) {{
      budgetName = 'Self-Hosted RTX 4090 GPU';
      budgetPartUsd = sharePct > 0 ? GPU_4090_MONTHLY : 0;
    }} else {{
      const bModel = MODELS_DATA[parseInt(budgetSel.value, 10)] || MODELS_DATA[0];
      budgetName = bModel.name;
      budgetPartUsd = calcModelMonthlyUsd(bModel.in1m, bModel.cache1m, bModel.out1m, bModel.batch, effIn, effOut, cachePct, batchOn) * budgetFrac;
    }}

    const hybridTotalUsd = budgetPartUsd + frontierPartUsd;
    const savingsUsd = frontierFullUsd - hybridTotalUsd;
    const savingsPct = frontierFullUsd > 0 ? Math.round((savingsUsd / frontierFullUsd) * 100) : 0;

    document.getElementById('routerFrontierCost').textContent = fmtMoney(frontierFullUsd) + '/mo';
    document.getElementById('routerFrontierNote').textContent = fModel.name;
    document.getElementById('routerHybridCost').textContent = fmtMoney(hybridTotalUsd) + '/mo';
    document.getElementById('routerHybridNote').textContent = isGpuBudget && sharePct > 0
      ? `${{fmtMoney(budgetPartUsd)}} GPU + ${{fmtMoney(frontierPartUsd)}} API`
      : `${{sharePct}}% ${{budgetName}} + ${{100 - sharePct}}% ${{fModel.name}}`;

    const savEl = document.getElementById('routerSavings');
    const annEl = document.getElementById('routerAnnualNote');
    const verdictEl = document.getElementById('routerVerdict');
    if (savingsUsd >= 0) {{
      savEl.style.color = 'var(--accent-green)';
      savEl.textContent = fmtMoney(savingsUsd) + '/mo';
      annEl.textContent = `${{savingsPct}}% saved · ${{fmtMoney(savingsUsd * 12)}}/yr`;
      if (isGpuBudget && sharePct > 0) {{
        verdictEl.innerHTML = `💡 Routing ${{sharePct}}% of traffic to a dedicated RTX 4090 saves <strong>${{fmtMoney(savingsUsd)}}/mo</strong> vs. 100% ${{fModel.name}}. <a href="${{RUNPOD_URL}}" target="_blank" rel="nofollow sponsored" data-track-cta="router_runpod">Deploy GPU pod on RunPod →</a>`;
      }} else {{
        verdictEl.innerHTML = `💡 Smart routing cuts your ${{fModel.name}} bill by <strong>${{savingsPct}}%</strong> (${{fmtMoney(savingsUsd * 12)}}/yr saved).`;
      }}
    }} else {{
      savEl.style.color = 'var(--warn)';
      savEl.textContent = '+' + fmtMoney(Math.abs(savingsUsd)) + '/mo';
      annEl.textContent = 'More expensive than 100% Frontier';
      verdictEl.innerHTML = isGpuBudget
        ? `ℹ️ At this token volume, 100% ${{fModel.name}} API is cheaper than a dedicated 24/7 GPU (${{fmtMoney(GPU_4090_MONTHLY)}}/mo). Increase traffic or choose a pay-per-token budget model.`
        : `ℹ️ Select a lower-cost model in the Budget dropdown to unlock routing savings.`;
    }}
  }}

  function exportTableCsv(btn) {{
    const cfg = CURRENCIES[currentCur] || CURRENCIES.USD;
    const headers = ['Model', 'Provider', `Input/1M (${{currentCur}})`, `Cache/1M (${{currentCur}})`, `Output/1M (${{currentCur}})`, `Est Monthly (${{currentCur}})`, 'Context', 'Q4 VRAM (GB)'];
    const lines = [headers.join(',')];
    document.querySelectorAll('.model-row').forEach(r => {{
      if (r.style.display === 'none') return;
      const mName = '"' + (r.getAttribute('data-model-name') || '').replace(/"/g, '""') + '"';
      const prov = '"' + (r.getAttribute('data-provider') || '').replace(/"/g, '""') + '"';
      const inV = (parseFloat(r.getAttribute('data-in') || '0') * cfg.rate).toFixed(4);
      const cStr = r.getAttribute('data-cache');
      const cacheV = (cStr !== null && cStr !== '') ? (parseFloat(cStr) * cfg.rate).toFixed(4) : '';
      const outV = (parseFloat(r.getAttribute('data-out') || '0') * cfg.rate).toFixed(4);
      const moV = (parseFloat(r.getAttribute('data-monthly') || '0') * cfg.rate).toFixed(2);
      const ctxV = r.getAttribute('data-ctx') || '';
      const vramV = r.getAttribute('data-vram') || '';
      lines.push([mName, prov, inV, cacheV, outV, moV, ctxV, vramV].join(','));
    }});
    const blob = new Blob([lines.join('\\n')], {{ type: 'text/csv;charset=utf-8;' }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'tokenbench-estimates.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    if (btn) {{
      const orig = btn.textContent;
      btn.textContent = '✅ CSV Exported!';
      setTimeout(() => btn.textContent = orig, 2000);
    }}
  }}

  function sortTable(col, keepDir) {{
    if (!keepDir) {{
      if (sortCol === col) sortAsc = !sortAsc;
      else {{ sortCol = col; sortAsc = true; }}
    }}
    const tbody = document.getElementById('modelTableBody');
    const rows = Array.from(tbody.querySelectorAll('.model-row'));
    rows.sort((a, b) => {{
      let va, vb;
      if (col === 'name' || col === 'provider') {{
        va = (a.children[col === 'name' ? 0 : 1].textContent || '').toLowerCase();
        vb = (b.children[col === 'name' ? 0 : 1].textContent || '').toLowerCase();
        return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }} else {{
        va = parseFloat(a.getAttribute('data-' + col) || '0');
        vb = parseFloat(b.getAttribute('data-' + col) || '0');
        return sortAsc ? (va - vb) : (vb - va);
      }}
    }});
    rows.forEach(r => tbody.appendChild(r));
  }}

  function setQuickFilter(q, btn) {{
    document.querySelectorAll('#providerFilters .filter-pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const input = document.getElementById('searchInput');
    if (q === 'OPEN_ONLY') {{
      currentMode = 'OPEN_ONLY';
      input.value = '';
    }} else {{
      currentMode = '';
      input.value = q;
    }}
    filterTable();
  }}

  function filterTable() {{
    const q = document.getElementById('searchInput').value.toLowerCase().trim();
    const rows = document.querySelectorAll('.model-row');
    rows.forEach(r => {{
      const name = r.getAttribute('data-name') || '';
      const isOpen = r.getAttribute('data-open') === '1';
      const matchesOpen = (currentMode !== 'OPEN_ONLY') || isOpen;
      const matchesText = !q || name.includes(q);
      r.style.display = (matchesOpen && matchesText) ? '' : 'none';
    }});
  }}

  function copyIndexLink(btn) {{
    const inTok = document.getElementById('simInSlider').value;
    const outTok = document.getElementById('simOutSlider').value;
    const cache = document.getElementById('simCacheSlider').value;
    const mult = document.getElementById('simMultSlider').value;
    const batch = document.getElementById('simBatchToggle').checked ? '1' : '0';
    const q = encodeURIComponent(document.getElementById('searchInput').value.trim());
    let url = `${{CANONICAL_URL}}?in=${{inTok}}&out=${{outTok}}`;
    if (cache !== '0') url += `&cache=${{cache}}`;
    if (mult !== '1') url += `&mult=${{mult}}`;
    if (batch === '1') url += `&batch=1`;
    if (currentCur !== 'USD') url += `&cur=${{currentCur}}`;
    if (q) url += `&q=${{q}}`;
    navigator.clipboard.writeText(url);
    const orig = btn.textContent;
    btn.textContent = '✅ Link Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  }}

  (function() {{
    const p = new URLSearchParams(window.location.search);
    if (p.get('in')) document.getElementById('simInSlider').value = p.get('in');
    if (p.get('out')) document.getElementById('simOutSlider').value = p.get('out');
    if (p.get('cache')) document.getElementById('simCacheSlider').value = p.get('cache');
    if (p.get('mult')) document.getElementById('simMultSlider').value = p.get('mult');
    if (p.get('batch') === '1') document.getElementById('simBatchToggle').checked = true;
    const curParam = (p.get('cur') || '').toUpperCase();
    if (CURRENCIES[curParam]) {{
      currentCur = curParam;
      document.querySelectorAll('#currencyToggle .filter-pill').forEach(b => {{
        b.classList.toggle('active', b.getAttribute('data-cur') === curParam);
      }});
    }}
    if (p.get('q')) document.getElementById('searchInput').value = p.get('q');
    updateWorkloadSim();
    filterTable();
  }})();
</script>
"""
    page += shared_footer(config, updated_str, prefix="")
    return page

def build_directory_page(models, comparisons, config, updated_str):
    base_url = config["base_url"].rstrip("/")
    canonical = f"{base_url}/directory.html"
    title = "Complete AI Model Cost, VRAM & Comparison Directory (2026)"
    desc = f"Browse all {len(models)} live LLM API cost calculators, {len(models)} VRAM hardware guides, and {len(comparisons)} head-to-head model pricing comparisons."

    vram_items = "\n".join(
        f'<li data-q="{html.escape((m["name"] + " " + m["provider"] + " " + m["id"]).lower())}"><a href="vram/{m["slug"]}-vram-requirements.html">{html.escape(m["name"])}</a> <small style="color:var(--muted)">(~{m["params_b"]:g}B · {m["vram_int4"]} GB Q4{" · Open" if m["is_open_weight"] else ""})</small></li>'
        for m in models
    )
    model_items = "\n".join(
        f'<li data-q="{html.escape((m["name"] + " " + m["provider"] + " " + m["id"]).lower())}"><a href="models/{m["slug"]}.html">{html.escape(m["name"])}</a> <small style="color:var(--muted)">({format_price(m["input_1m"])}/{format_price(m["output_1m"])} per 1M)</small></li>'
        for m in models
    )
    comp_items = "\n".join(
        f'<li data-q="{html.escape((m1["name"] + " " + m2["name"]).lower())}"><a href="compare/{c_slug}.html">{html.escape(m1["name"])} vs {html.escape(m2["name"])}</a></li>'
        for c_slug, m1, m2 in comparisons
    )

    page = shared_head(title, desc, canonical, config)
    page += shared_nav(prefix="", config=config)
    page += f"""
<main class="container">
  <section class="hero">
    <span class="badge">Complete HTML Site Directory · {len(models)*2 + len(comparisons) + 5:,} Pages</span>
    <h1>Complete AI Model Cost, VRAM &amp; Comparison Directory</h1>
    <p>Direct links to every TokenBench calculator, VRAM guide, and head-to-head pricing comparison so you (and search engines) can reach any page in two clicks.</p>
    <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:14px;">
      <a href="#vram-guides" class="filter-pill active">VRAM Guides ({len(models)})</a>
      <a href="#model-calculators" class="filter-pill">API Cost Calculators ({len(models)})</a>
      <a href="#comparisons" class="filter-pill">Model Comparisons ({len(comparisons)})</a>
    </div>
  </section>

  <div class="card" style="margin-bottom:24px;">
    <input type="text" id="dirSearch" placeholder="Filter directory (e.g. gpt-6, llama, qwen, deepseek, claude, mistral)..." oninput="filterDir()" />
  </div>

  <div class="card" id="vram-guides" style="margin-bottom:24px;">
    <h2>All LLM VRAM &amp; Self-Hosting Guides ({len(models)})</h2>
    <ul class="dir-list" style="list-style:none;display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:8px 18px;font-size:0.88rem;margin-top:12px;">
      {vram_items}
    </ul>
  </div>

  <div class="card" id="model-calculators" style="margin-bottom:24px;">
    <h2>All LLM API Cost Calculators ({len(models)})</h2>
    <ul class="dir-list" style="list-style:none;display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:8px 18px;font-size:0.88rem;margin-top:12px;">
      {model_items}
    </ul>
  </div>

  <div class="card" id="comparisons">
    <h2>All Head-to-Head Model Comparisons ({len(comparisons)})</h2>
    <ul class="dir-list" style="list-style:none;display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:8px 18px;font-size:0.86rem;margin-top:12px;">
      {comp_items}
    </ul>
  </div>
</main>
<script>
  function filterDir() {{
    const q = (document.getElementById('dirSearch').value || '').toLowerCase().trim();
    document.querySelectorAll('.dir-list li').forEach(li => {{
      const txt = li.getAttribute('data-q') || '';
      li.style.display = (!q || txt.includes(q)) ? '' : 'none';
    }});
  }}
</script>
"""
    page += shared_footer(config, updated_str, prefix="")
    return page

def build_brand_assets(dist_dir):
    favicon_svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="#0b0f19"/>
  <path d="M36 6L14 36h16l-4 22 24-30H34z" fill="#38bdf8"/>
</svg>"""
    with open(os.path.join(dist_dir, "favicon.svg"), "w", encoding="utf-8") as f:
        f.write(favicon_svg)

    og_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b0f19"/>
      <stop offset="100%" stop-color="#1e1b4b"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="630" fill="url(#bg)"/>
  <rect x="60" y="60" width="1080" height="510" rx="24" fill="#131b2e" stroke="#38bdf8" stroke-width="2"/>
  <text x="110" y="165" font-family="Inter,Segoe UI,sans-serif" font-size="32" font-weight="700" fill="#38bdf8">⚡ TOKENBENCH &amp; GPU COST ENGINE</text>
  <text x="110" y="255" font-family="Inter,Segoe UI,sans-serif" font-size="56" font-weight="800" fill="#ffffff">AI API Token Pricing, VRAM</text>
  <text x="110" y="325" font-family="Inter,Segoe UI,sans-serif" font-size="56" font-weight="800" fill="#ffffff">&amp; Cloud GPU Break-Even Calculator</text>
  <text x="110" y="405" font-family="Inter,Segoe UI,sans-serif" font-size="28" fill="#94a3b8">Compare 440+ LLMs (GPT-5, Claude, Gemini, DeepSeek, Llama, Qwen, Mistral)</text>
  <rect x="110" y="455" width="360" height="64" rx="12" fill="#10b981"/>
  <text x="145" y="497" font-family="Inter,Segoe UI,sans-serif" font-size="26" font-weight="700" fill="#ffffff">1,500+ Live Calculators →</text>
</svg>"""
    with open(os.path.join(dist_dir, "og-card.svg"), "w", encoding="utf-8") as f:
        f.write(og_svg)

def submit_indexnow(config, urls):
    key = config.get("indexnow_key", "").strip()
    if not key:
        return
    base_url = config["base_url"].rstrip("/")
    host = base_url.split("://")[-1].split("/")[0]
    for i in range(0, len(urls), 1000):
        batch = urls[i:i+1000]
        payload = {
            "host": host,
            "key": key,
            "keyLocation": f"{base_url}/{key}.txt",
            "urlList": batch
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            "https://api.indexnow.org/indexnow",
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                print(f"IndexNow ping batch {i//1000 + 1} succeeded with HTTP {resp.status} for {len(batch)} URLs!")
        except Exception as e:
            print(f"IndexNow ping note: {e}")

def main():
    config = load_config()
    updated_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print("Fetching live AI model pricing data...")
    all_models = fetch_models()
    max_models = int(config.get("max_individual_model_pages", 450))
    models = all_models[:max_models]
    print(f"Selected {len(models)} models ({sum(1 for m in models if m['is_open_weight'])} open-weight) for programmatic calculator pages.")

    # Clean old comparison files so only balanced cross-provider comparisons exist
    comp_dir = os.path.join(DIST_DIR, "compare")
    if os.path.exists(comp_dir):
        shutil.rmtree(comp_dir)

    os.makedirs(os.path.join(DIST_DIR, "models"), exist_ok=True)
    os.makedirs(comp_dir, exist_ok=True)
    os.makedirs(os.path.join(DIST_DIR, "vram"), exist_ok=True)
    build_brand_assets(DIST_DIR)
    cli_src = os.path.join(BASE_DIR, "tokenbench.py")
    if os.path.exists(cli_src):
        shutil.copyfile(cli_src, os.path.join(DIST_DIR, "tokenbench.py"))

    model_urls = []
    vram_urls = []
    compare_urls = []
    base_url = config["base_url"].rstrip("/")

    # 1. Build individual model calculator pages
    for m in models:
        html_out = build_model_page(m, models, config, updated_str)
        out_path = os.path.join(DIST_DIR, "models", f"{m['slug']}.html")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html_out)
        model_urls.append(f"{base_url}/models/{m['slug']}.html")

    # 2. Build VRAM calculator pages for all models so every model's VRAM link works
    max_vram = max(len(models), int(config.get("max_vram_pages", 450)))
    for m in models[:max_vram]:
        v_slug, v_html = build_vram_page(m, models, config, updated_str)
        v_path = os.path.join(DIST_DIR, "vram", f"{v_slug}.html")
        with open(v_path, "w", encoding="utf-8") as f:
            f.write(v_html)
        vram_urls.append(f"{base_url}/vram/{v_slug}.html")

    # 3. Build comparison pages for top primary models (diverse across OpenAI, Anthropic, Google, DeepSeek, Llama, Qwen, Mistral, xAI)
    max_comp = int(config.get("max_comparison_pages", 650))
    primary_for_comp = [m for m in models if not m["is_secondary"]][:38]
    comparisons = []
    for i in range(len(primary_for_comp)):
        for j in range(i + 1, len(primary_for_comp)):
            if len(comparisons) >= max_comp:
                break
            m1, m2 = primary_for_comp[i], primary_for_comp[j]
            c_slug, c_html = build_comparison_page(m1, m2, config, updated_str)
            c_path = os.path.join(comp_dir, f"{c_slug}.html")
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(c_html)
            comparisons.append((c_slug, m1, m2))
            compare_urls.append(f"{base_url}/compare/{c_slug}.html")
        if len(comparisons) >= max_comp:
            break

    # 4. Build VRAM & Electricity Hub Page
    vram_hub_html = build_vram_hub_page(models, config, updated_str)
    with open(os.path.join(DIST_DIR, "vram-electricity-calculator.html"), "w", encoding="utf-8") as f:
        f.write(vram_hub_html)

    # 5. Build Cloud GPU comparison page
    gpu_html = build_gpu_page(models, config, updated_str)
    with open(os.path.join(DIST_DIR, "gpu-cloud-pricing.html"), "w", encoding="utf-8") as f:
        f.write(gpu_html)

    # 5.5. Build Benchmarks & Editorial Guides Page + External Markdown Articles
    benchmarks_html = build_benchmarks_page(models, config, updated_str)
    with open(os.path.join(DIST_DIR, "benchmarks.html"), "w", encoding="utf-8") as f:
        f.write(benchmarks_html)
    build_external_articles(models, config, updated_str)

    # 5.6. Build Complete HTML Directory Page (eliminates orphan pages)
    directory_html = build_directory_page(models, comparisons, config, updated_str)
    with open(os.path.join(DIST_DIR, "directory.html"), "w", encoding="utf-8") as f:
        f.write(directory_html)

    core_urls = [
        f"{base_url}/",
        f"{base_url}/vram-electricity-calculator.html",
        f"{base_url}/gpu-cloud-pricing.html",
        f"{base_url}/benchmarks.html",
        f"{base_url}/directory.html",
    ]
    urls = core_urls + model_urls + vram_urls + compare_urls

    # 6. Build Main Index Hub
    index_html = build_index_page(models, comparisons, config, updated_str, len(urls))
    with open(os.path.join(DIST_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(index_html)

    # 7. Build sitemap.xml + split child sitemaps + sitemap-index.xml + robots.txt + .nojekyll + IndexNow key file
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def write_urlset(filename, url_list):
        entries = "\n".join(
            f"  <url><loc>{html.escape(u)}</loc><lastmod>{today}</lastmod><changefreq>daily</changefreq></url>"
            for u in url_list
        )
        xml_doc = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
{entries}
</urlset>
"""
        with open(os.path.join(DIST_DIR, filename), "w", encoding="utf-8") as f:
            f.write(xml_doc)

    write_urlset("sitemap.xml", urls)
    write_urlset("sitemap-core.xml", core_urls)
    write_urlset("sitemap-vram.xml", vram_urls)
    write_urlset("sitemap-models.xml", model_urls)
    write_urlset("sitemap-compare.xml", compare_urls)

    child_maps = ["sitemap-core.xml", "sitemap-vram.xml", "sitemap-models.xml", "sitemap-compare.xml"]
    index_entries = "\n".join(
        f"  <sitemap><loc>{html.escape(base_url + '/' + sm)}</loc><lastmod>{today}</lastmod></sitemap>"
        for sm in child_maps
    )
    sitemap_index_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
{index_entries}
</sitemapindex>
"""
    with open(os.path.join(DIST_DIR, "sitemap-index.xml"), "w", encoding="utf-8") as f:
        f.write(sitemap_index_xml)

    robots_txt = (
        f"User-agent: *\nAllow: /\n"
        f"Sitemap: {base_url}/sitemap-index.xml\n"
        f"Sitemap: {base_url}/sitemap.xml\n"
    )
    with open(os.path.join(DIST_DIR, "robots.txt"), "w", encoding="utf-8") as f:
        f.write(robots_txt)

    with open(os.path.join(DIST_DIR, ".nojekyll"), "w", encoding="utf-8") as f:
        f.write("")

    indexnow_key = config.get("indexnow_key", "").strip()
    if indexnow_key:
        with open(os.path.join(DIST_DIR, f"{indexnow_key}.txt"), "w", encoding="utf-8") as f:
            f.write(indexnow_key)

    print(f"Successfully generated {len(urls)} total SEO pages in {DIST_DIR}")
    if "--ping-indexnow" in sys.argv:
        submit_indexnow(config, urls)

if __name__ == "__main__":
    main()
