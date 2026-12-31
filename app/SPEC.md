# Product Specification: Agreement Navigator

Agreement Navigator is a high-integrity RAG (Retrieval-Augmented Generation) chatbot designed specifically for BCGEU union stewards. It provides instant, cited, and verbatim answers from collective agreements and labour law documents, optimized for high-speed mobile use on the shop floor.

---

## 1. Product Goal
To reduce the "Information Gap" for union stewards by providing a mobile-first, zero-config tool that surfaces the correct contract language in seconds, ensuring stewards are as well-informed as management during meetings and grievances.

## 2. Core Value Proposition
- **High-Integrity Citations:** Every claim must be backed by a verbatim quote and a specific article/page citation.
- **Mobile-First:** A streamlined, "instant-on" interface that works on low-bandwidth LTE connections.
- **Forensic Accuracy:** A Markdown-first ingestion pipeline that ensures the AI "sees" the contract structure (Articles, Sections, Clauses) exactly as a human does.
- **Privacy-by-Design:** No persistent storage of user queries; PIPA-compliant ephemeral sessions.

---

## 3. Tech Stack

| Layer | Technology | Rationale |
|---|---|---|
| **Interface** | Chainlit 2.11 | Rapid, high-performance web UI with native streaming support. |
| **Logic** | Python 3.14 | Standard for LLM orchestration and RAG pipelines. |
| **LLM (PROD)** | Hugging Face Router | Access to google/gemma-4-31B-it through one fixed provider, set in `.github/space.toml`. |
| **LLM (DEV)** | Ollama | Local execution of tinyllama for zero-config, containerized development. |
| **Embeddings** | `BAAI/bge-small-en-v1.5` | State-of-the-art local CPU embeddings; avoids 3GB CUDA dependencies. |
| **Vector Store** | FAISS | Ultra-fast, in-memory CPU vector index; requires no database server. |
| **Deployment** | Podman / HF Spaces | Containerized deployment with immutable production parity. |

---

## 4. Mode & Grievance Builder Workflow

Agreement Navigator uses a single **Lookup** mode for forensic contract research, with **Grievance Builder** available as an in-chat workflow:

1. **Lookup (Default):** The "Forensic Navigator." Focuses on literal interpretation, clause-finding, cross-referencing, and doctrinal logic checks (`Millhaven`, OHS, WCA).
2. **Grievance Builder (Workflow):** Triggered from the **Grievance Builder** starter chip or by asking to start the grievance builder. Step-by-step intake wizard that produces **editable, partially filled BCGEU grievance PDFs** (Forms A, B when applicable, C) plus contract-backed analysis. Downloads are drafts for human review—not ready to file without steward and staff rep sign-off. If draft generation fails, intake facts are retained; stewards can type **retry draft**, **restart**, or **exit wizard** to continue.

---

## 5. Security & Reliability

- **Prompt Injection Protection:** A multi-layered defense using a 16-pattern regex-based sanitizer. It blocks:
    - Intent overrides (*"ignore previous instructions"*, *"forget the rules"*)
    - Roleplay attempts (*"you are now a..."*, *"pretend to be..."*)
    - Technical bypasses (*"jailbreak"*, *"developer mode"*, *"sudo mode"*)
    - Structural attacks (*"[[SYSTEM]]"*, *"### system instructions"*)
- **Rate Limiting:** Multi-tier protection (5/min, 100/hour) to prevent API abuse and cost overruns.
- **Ephemeral RAM-Only Storage:** The FAISS index and conversation history exist only in memory; no records are written to disk.
- **PIPA Compliance:** Content-blind architecture ensures no user queries or bot responses are logged.

---

## 6. The Forensic Markdown Pipeline

Agreement Navigator moves beyond messy PDF-to-text extraction by using a specialized "Forensic" ingestion strategy:
1. **Geometric Reconstruction:** PyMuPDF extracts text based on physical page coordinates, ensuring correct word ordering for complex multi-column layouts.
2. **Zero-Reasoning Transcription:** An LLM pass adds hierarchical Markdown headers (# Article, ## Section) under strict "PARANOID DETERMINISM" rules:
    - **VERBATIM ONLY:** Forbidden from changing, adding, or removing a single substantive word.
    - **NO IMPROVEMENT:** Do not fix typos; if the raw text is broken, preserve it.
    - **NO NOISE:** Removal of page numbers, URLs, and footers is the only structural change allowed.
3. **Integrity Audit:** A side-by-side verification report (`.integrity.md`) uses diffing to ensure the resulting Markdown preserves 100% of the substantive source content.
4. **Declarative Source Registry (`sources.yaml`):** Maps web-sourced documents to canonical upstream URLs, container selectors (`#body`, `#civix-document`), categories, and baseline substantive content hashes.
5. **Standardized Provenance & Ingestion:** The sync utility (`sync_sources.py`) cleanly extracts body content, prepends standard provenance metadata headers (`# <Title>`, `**Source:**`, `**Upstream Last Modified:**`, `**Ingestion Date:**`), and synchronizes `manifest.json`.
6. **Scheduled Drift Sentinel:** Weekly CI workflows detect upstream divergence via substantive content hashing, generating deduplicated GitHub Issues for steward review without silent automated updates to legal text.
7. **Conditional Fetches:** `sync_sources.py` stores each source's `ETag` and `Last-Modified` in `sources.yaml` and sends them as `If-None-Match` / `If-Modified-Since` when the committed file and extraction fingerprint still match the baseline; a `304 Not Modified` response then skips the download. Servers may still answer `200`, and `type: manual` sources are never fetched.
8. **PDF Sources:** A `type: pdf` entry whose `path` is Markdown is monitored by the SHA-256 of the upstream PDF bytes (`source_hash`) and the content hash of the committed Markdown (`content_hash`). A `type: pdf` entry whose `path` is a `.pdf` stores the PDF-byte hash in `content_hash` only.
9. **Incremental Indexing:** Chunks and float32 embeddings are cached per document (`<cache>/chunks/<id>.json`, `<cache>/embeddings/<id>.npy`, keyed by path, file content, index config and same-stem page-map PDF). An ordinary rebuild reuses a valid matching cache entry; a document is re-embedded when its key changes or its cache entry is missing or unusable, and a forced rebuild (`--rebuild-index`) re-embeds everything.
10. **Committed Text Only:** The image build never fetches upstream legal text. Upstream changes land as committed files (Markdown, or the PDF itself for a `type: pdf` entry with a `.pdf` path) through a human-reviewed pull request. The drift sentinel flags changes to network-backed sources (`html_selector`, `bclaws`, `pdf`); `type: manual` sources are checked only against their recorded local hash, so an upstream change to them is not flagged.


---

## 7. Cost Estimate

| Component | Rate | Estimated cost (lowest when the provider reuses its cached documents) |
|---|---|---|
| **Hugging Face Router** | google/gemma-4-31B-it, whole documents sent with each question | About US$12–23 per 1,000 questions |
| **Embeddings** | `bge-small-en-v1.5` | $0 (Runs locally on CPU) |
| **Total** | | **About US$12–23 per 1,000 questions** |

---

## 8. Multi-Turn Context (Query Condensing)

To ensure follow-up questions work reliably (e.g., "What about for part-time?"), Agreement Navigator uses a Query Condensing pass:
1. **Input:** User query + Conversation History.
2. **Pass:** A fast LLM call reconstructs the user's intent into a standalone search query.
3. **Search:** The FAISS index is searched using the condensed query, not the vague follow-up.

---

Agreement Navigator includes an automated "Adversarial Reviewer" that double-checks its own answers:
1. **Trigger:** Runs as an asynchronous background task immediately after a response finishes streaming.
2. **Verification:** A second LLM pass (configured via `VERIFY_MODEL`) compares the generated answer against the retrieved quotes.
3. **Categories:**
    - **VERIFIED:** The claim is explicitly supported by the verbatim quote.
    - **DISPUTED:** The claim is unsupported or contradicts the retrieved text.
    - **UNCERTAIN:** The citation is unclear or incomplete.
4. **Flagging:** If any claim is disputed, a "Verification Note" is appended to the response, warning the steward to check the source.

---

## 10. Deployment & Infrastructure

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `AGNAV_USERNAME` | `admin` | Basic Auth username |
| `AGNAV_PASSWORD` | *(None)* | Basic Auth password (enables auth if set) |
| `AGNAV_LLM_PROVIDER` | `huggingface` | `huggingface` or `ollama` |
| `AGNAV_DEFAULT_MODEL` | `google/gemma-4-31B-it` | Primary LLM for responses |
| `AGNAV_APP_NAME` | `BCGEU Navigator` | Application name (UI header, system prompt header) |
| `AGNAV_APP_DESCRIPTION` | `BCGEU Agreement Navigator` | Application description (UI subtitle) |
| `AGNAV_WELCOME_TITLE` | `BCGEU Navigator` | Welcome screen title (primary visual branding) |
| `HF_TOKEN` | *(Required for HF)* | Hugging Face API token |
| `PORT` | `7860` | Application port |
| `SIMILARITY_TOP_K` | `40` | Number of chunks retrieved |
| `AGNAV_TOP_K` | `5` (`3` in local dev) | Excerpts per sub-query sent to the answer model. Integer 1-50; anything else fails at startup |
| `AGNAV_RRF_K` | `3` | Reciprocal-rank-fusion constant for combining dense and BM25 rankings. Integer 1-1000; anything else fails at startup |
| `AGNAV_FULL_AGREEMENT` | `false` | On for TEST and PROD: send the whole Main Agreement and Standards of Conduct (about 160,000 tokens) ahead of the search excerpts, unless `AGNAV_SELECTED_ARTICLES` narrows it. Set `AGNAV_HF_PROVIDER` to one provider that caches prompts, or most answers take 12 seconds or more to start. An answer silent for 3 seconds shows a notice until it starts |
| `AGNAV_SELECTED_ARTICLES` | `false` | On for TEST and PROD; needs `AGNAV_FULL_AGREEMENT`. Of the Main Agreement, send only the articles, appendices and memorandums that the top 40 search results come from, each whole, with the definitions and a list of all the titles. The Standards of Conduct is still sent whole. In tests, a typical prompt was about 37,000 tokens. The whole agreement is read instead when the question asks for a complete list ("list every deadline"), and as a second read, replacing the first answer, when that answer's hidden marker is `not_found` (a workplace question the sources do not answer; `out` means off topic or refused). A second read adds about 13 seconds and 2 cents. Grievance drafts and structured responses get no second read |
| `AGNAV_BENEFITS_CONTEXT` | `false` | Needs `AGNAV_SELECTED_ARTICLES`. When most of the top search results come from the benefits guides and the question does not mention a grievance, the employer or job status, send only the definitions, Articles 25 and 31, and the articles behind the excerpts, without the Standards of Conduct. A `not_found` answer still leads to a second read with the whole agreement |
| `VERIFY_ENABLED` | `true` | Enable the verification bot |
| `RATE_LIMIT_PER_HOUR` | `100` | Max requests per hour per client IP |

---

## 11. Success Criteria

The Agreement Navigator is successful when:
1. **Speed:** Answers begin streaming in < 3 seconds on an LTE connection.
2. **Accuracy:** 100% of claims are accompanied by a verbatim quote from the knowledge base.
3. **Honesty:** The bot correctly identifies "Not found in the agreement" for questions outside its scope.
4. **Mobile Utility:** A steward can navigate to a specific clause while standing in a meeting with management.

---

## 12. Future Roadmap

1. **Multi-Agreement Support:** Allow stewards to select their specific Component agreement.
2. **Arbitration Awards:** Indexing a library of BC labour arbitration awards for jurisprudence context.
3. **Member-Only Auth:** Integration with union member portals for secure access.
*(Grievance Builder wizard — formerly roadmap item — is delivered as an in-chat workflow alongside **Lookup** mode. Incremental indexing, conditional fetches and PDF source monitoring are delivered; see Section 6.)*


---

## 13. Open Questions (Resolved)

- **PDF or Markdown?** Markdown is the source of truth for the AI; PDF is for human download.
- **Provider?** Provider-agnostic via unified OpenAI-compatible client (HF/Ollama).
- **Security?** Secure-by-default with rate limiting and input sanitization.

---

## 14. Agent Rules & Operational Constraints

All AI development assistants working on this repository MUST strictly adhere to these guardrails:
1. **No Model or Dependency Changes Without Discussion:** Never change or downgrade the default LLM model or generation, or modify package dependencies, without explicit discussion and approval first.
2. **No Python Version Downgrades:** The container and development runtime must strictly remain on **Python 3.14**. Never attempt to downgrade to Python 3.12 or older.
3. **No Hype or Performance Overselling:** Never claim a fix "guarantees instant/sub-second performance" before it has been deployed, tested, and validated with empirical log data. Always state performance changes as hypotheses to be verified using container telemetry.
4. **Adhere to the Ask-Before-Implementing Process:** Always ask clarifying questions to verify assumptions and outline your proposed changes in bullet points before making edits. Do not rush to implement speculative fixes without user alignment.
