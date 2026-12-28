# Stripped-down AgNav Demo

Standalone prototype for [#1050](https://github.com/MinionTech/vexilon/issues/1050): zero RAG, zero embeddings, zero vector database.

- `documents.py`: Agreement picker config (5 Markdown docs under `app/data/01_primary/` plus `app/data/forms/BCGEU_Grievance_Form_Guide.md`) and strictly static-first system prompt builder for prefix caching.
- `app.py`: Thin Chainlit UI with chat-profile agreement picker, Q&A mode, and copy-paste **Draft a grievance** mode. Shows `prompt_tokens`, `cached_tokens`, `completion_tokens`, and latency on each reply.
- `run_eval.py`: Stdlib-only 5-question smoke test (`s52`, `s04`, `s07`, `s44`, `s40`) against `google/gemma-4-31B-it` on `https://router.huggingface.co/v1`.
- `test_documents.py`: Verifies prefix-caching invariants and input validation across all registry entries.

Nothing under `app/` is modified.

## Run

Both commands require a valid Hugging Face token with Inference access exported as `HF_TOKEN`:

```sh
export HF_TOKEN=hf_your_token_here

# 5-question smoke test (prints answers + cache metrics)
python3 demo/run_eval.py

# Interactive Chainlit UI
uv run --project app chainlit run demo/app.py --port 8001

# Document registry / prefix-cache invariant tests
uv run --project app pytest demo/test_documents.py
```
