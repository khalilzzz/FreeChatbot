# Project Rules — Free Technical Support CLI Assistant (Iliad ML/LLM Engineer Assessment)

## Interview & Learning Objective
This codebase will be defended in a technical interview. For EVERY architectural, modeling, retrieval, orchestration, or library choice, you must:
1. Explain what you are doing and why.
2. Briefly compare against rejected alternatives (why A over B).
3. Identify current limitations and what would change in production.

## Engineering Constraints
- Modern Python managed with `uv` (`pyproject.toml`, `uv.lock`).
- Minimalist, modular, strictly typed code without bloated boilerplate or premature abstractions.
- Avoid heavy frameworks when clean Python + official SDKs suffice (always justify adding a dependency).
- Keep all code, identifiers, logs, prompts, tests, and documentation (`README.md`, `ABSTRACT.md`) in English. Note: subscriber-facing guidance and Free support standard responses remain in French to match the domain data.
- Never guess or hallucinate data schemas: always inspect `db.sqlite3` and the diagnostic tree files before designing anything.
- Communicate explanations and architectural trade-offs with me in English.

## Compute Environment & Portability
- I have SSH access to 30+ **independent** single-GPU Linux workstations (RTX 3090 24GB, RTX A5000 24GB, RTX 4000 Ada 20GB, RTX A4000 16GB, 55-120GB RAM each).
- **Important hardware constraint**: These are standalone machines, NOT a distributed multi-node cluster (no multi-GPU/multi-node training for a single model). Every single model, training run, or inference server must fit within **one single GPU (<= 24GB VRAM)**.
- **Strength of this setup**: Embarrassingly parallel workloads — I can SSH into multiple machines simultaneously to run independent single-GPU jobs in parallel (e.g., serving/evaluating 5–10 different open-weights models simultaneously, running parallel retrieval/hyperparameter sweeps, or launching independent single-GPU LoRA/bi-encoder fine-tuning runs).
- **Crucial portability rule**: The submitted CLI must remain easy for reviewers to run on a standard machine. Always decouple the LLM backend behind an OpenAI-compatible interface (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`) so it seamlessly targets either a self-hosted single-GPU model (e.g., via vLLM) or any hosted API, with a clean CPU fallback for retrieval if no GPU is present at runtime.
- Never fine-tune just for the sake of fine-tuning: only propose single-GPU fine-tuning (e.g., domain-adapted embeddings, reranker, or lightweight intent/tree router) if it clearly outperforms zero-shot baselines on measurable metrics.