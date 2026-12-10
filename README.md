# freeassist: a copilot for Free support advisors

Home assessment for the ML / LLM Engineer internship at Iliad.

I built a command-line copilot for Free support advisors. During a live call, the advisor types what the subscriber says, in plain French, and the copilot answers with a call card. Depending on the message, it:
- walks the matching **diagnostic tree**, running the system checks for each question;
- answers from the **support knowledge base**, citing its sources and showing the standard responses to copy;
- runs **simulated internal tools**: line checks, roaming prices, tickets, technician visits.

Anything that changes the subscriber's account asks the advisor `y/N` first. I explain my choices and my results in [ABSTRACT.md](ABSTRACT.md).

```
conseiller> il a des coupures le soir et internet rame
── Ligne fixe / Freebox: baisse de débit + micro-coupures intermittentes · question 1 ──
│ À DEMANDER  « Les indicateurs de synchro (DSL/FTTH) montrent-ils une instabilité … ? »
│ SYSTÈME     Ligne instable sur 120 min : 14 désynchros, CRC 38/min, variation SNR 5.0 dB
│ SUGGESTION  OUI — Ligne instable sur 120 min : 14 désynchros, CRC 38/min, …
conseiller> oui
conseiller> il a tout débranché, ça coupe toujours
│ COMPRIS     NON — « ça coupe toujours »
│ CONCLUSION  Probable problème boucle locale / équipement réseau. Ouverture ticket nécessaire.
│ ACTION      open_ticket(category=access_line_instability, priority=normal) — confirmation requise
Exécuter open_ticket(…) ? [y/n] (n): y
✓ Ticket TCK-1001 ouvert
```

## Installation

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/). The copilot itself does not need a GPU: the search runs on CPU.

```bash
git clone https://github.com/khalilzzz/FreeChatbot.git
cd FreeChatbot
uv sync                      # install the dependencies
uv run freeassist index      # build the search index (about 1 minute on CPU; downloads a ~490 MB embedding model once)
uv run pytest                # 79 tests, no LLM and no GPU needed
```

## The model I chose

The copilot talks to any **OpenAI-compatible** endpoint, configured with three variables: `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`. It can be a model you host yourself or a hosted API.

I chose **Mistral-Small-3.2-24B, quantized to 4 bits (AWQ), served by vLLM on one 24 GB GPU** (I used an RTX 3090). I compared it with Qwen3-8B on the same scenarios. Mistral was more accurate on the held-out set (32/35 against 27/35), and above all it made fewer silent mistakes, such as following the wrong branch of a tree. All the scores I report were measured with this setup:

```bash
pip install vllm
vllm serve jeffcookio/Mistral-Small-3.2-24B-Instruct-2506-awq-sym \
  --served-model-name mistral-small --max-model-len 16384 --gpu-memory-utilization 0.92 --port 8000 \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'
```

The code runs with other models, but the quality changes with the model. Before trusting another one, run `uv run freeassist eval scenarios` against it: it prints the same comparison table.

`disable_any_whitespace` matters. Without it, a model forced to follow a JSON schema can pad the JSON with endless newlines until the request times out. I tested with vLLM 0.34.

## Running a call

```bash
export LLM_BASE_URL=http://localhost:8000/v1   # any OpenAI-compatible endpoint
export LLM_API_KEY=none                        # "none" for a local vLLM server
export LLM_MODEL=mistral-small                 # the served model name
uv run freeassist chat --subscriber FBX-0001
```

On Windows PowerShell, use `$env:LLM_MODEL="mistral-small"` instead of `export`.

In the chat:
- Type what the subscriber says, in French, for example `il a perdu son code PUK`.
- Answer the diagnostic questions with `o` / `n`, or describe the subscriber's answer in your own words. The `COMPRIS` line then shows how the copilot read it.
- `/back` undoes the last answer, `/reset` stops the diagnosis, `/summary` gives a call note to paste in the CRM, `/sub <id>` loads another subscriber, and `quit` leaves.

The back-office is simulated, so I created five fictional subscribers:

| Subscriber | Situation |
|---|---|
| `FBX-0001` | Freebox Révolution, unstable xDSL line (resyncs, CRC errors) |
| `FBX-0002` | Freebox Pop, fibre fine on Ethernet but slow Wi-Fi |
| `MOB-0003` | Free 5G+ mobile, VoLTE disabled on the line |
| `MOB-0004` | Série Free mobile, congested cell in Lille |
| `FBX-0005` | Freebox Delta, rejected direct debit, partial suspension |

Each turn is logged as one JSON line in `logs/`: the input, the LLM decision, the sources, the latencies and the errors.

## Evaluation

```bash
uv run freeassist eval retrieval   # search ablation (BM25 / dense / hybrid / + tag boost), no LLM needed
uv run freeassist eval scenarios   # 100 scripted calls against LLM_MODEL (15 dev + 35 held-out + 50 hard)
```

The scenarios run on the 5 fictional subscribers and the mock tools: they measure the copilot's understanding and its use of the trees and the knowledge base, not real back-office systems. The reports are written to `eval/reports/`. I also measured an optional cross-encoder reranker. It is off by default, because it added about 1 s per question on CPU without improving the end-to-end score:

```bash
export RERANK_MODEL=BAAI/bge-reranker-v2-m3-int8   # ~0.6 GB, downloaded once
```

To inspect the search alone:

```bash
uv run freeassist search "box bloquée étape 2" --boost "Freebox Pop"
```

## Troubleshooting vLLM

- **`cuda_runtime.h: No such file or directory` at start-up.** The machine has no CUDA toolkit for FlashInfer to compile its sampler. Run `export VLLM_USE_FLASHINFER_SAMPLER=0` before starting vLLM.
- **`desc_act=True is no longer supported`.** That GPTQ checkpoint does not work with recent vLLM. Use an AWQ checkpoint instead.
- **`disable_any_whitespace is only supported for xgrammar and guidance backends`.** Add `"backend": "xgrammar"`, as in the command above.
- **Slow or timed-out decisions, with long blank JSON in the logs.** The server was started without `disable_any_whitespace`.
- **Small or shared home directory.** Set `XDG_CACHE_HOME`, `TRITON_CACHE_DIR` and `FLASHINFER_WORKSPACE_BASE` to a local disk.

## Project layout

```
prod_knowledge.sqlite3     provided knowledge base (help articles + standard responses), read-only
diagnoses.json             the 3 provided diagnostic trees, unchanged
trees_overlay.json         my additions: SR_* refs -> real standard responses, yes/no labels for every branch
data/subscribers.json      the 5 fictional subscribers of the mock back-office
src/freeassist/
  kb/          cleaning, index build (SQLite FTS5 + embeddings), hybrid search
  trees/       pydantic tree models and validation, diagnostic state machine
  tools/       mock internal tools, registry, y/N guard for side effects
  llm/         OpenAI-compatible client (JSON schema outputs, streaming), prompts
  assistant.py one advisor message in, one call card out
  ui.py        terminal rendering of the call card
  cli.py       index / search / chat / eval commands
  evaluation/  retrieval and end-to-end evaluations
eval/          gold queries, scenarios, reports
tests/         pytest suite (fake LLM and fake embedder: no model needed)
```
