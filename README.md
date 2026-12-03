# freeassist

CLI copilot for Free technical support advisors. Work in progress; the full documentation comes with the last milestone.

## Quick start (so far)

```bash
uv sync                      # install dependencies
uv run freeassist index      # build the local search index (CPU, about 1 minute)
uv run pytest                # run the tests
uv run freeassist search "box bloquée étape 2" --boost "Freebox Pop"   # debug search
uv run freeassist eval retrieval   # retrieval ablation -> eval/reports/retrieval.md
```

## Chat (needs an LLM)

The copilot talks to any **OpenAI-compatible** endpoint. Set three variables:

```bash
# Hosted API (example: OpenAI)
export LLM_BASE_URL=https://api.openai.com/v1  LLM_API_KEY=sk-...  LLM_MODEL=<model-name>

# Self-hosted on one GPU with vLLM
#   vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 16384
export LLM_BASE_URL=http://<gpu-host>:8000/v1  LLM_API_KEY=none  LLM_MODEL=Qwen/Qwen2.5-7B-Instruct

uv run freeassist chat --subscriber FBX-0001
```

On Windows PowerShell, use `$env:LLM_MODEL="..."` instead of `export`.

Demo subscribers: `FBX-0001` (unstable VDSL line), `FBX-0002` (fibre OK, slow Wi-Fi), `MOB-0003` (VoLTE issue), `MOB-0004` (congested cell), `FBX-0005` (rejected direct debit).
In the chat: type what the subscriber says in plain French, answer `o`/`n` to diagnostic questions, and use `/sub <id>`, `/reset`, `/summary` or `quit`.
Each turn is logged as one JSON line in `logs/`.
