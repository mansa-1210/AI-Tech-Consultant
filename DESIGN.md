# System Design — AI Tech Consultant

## 1. Purpose & Design Philosophy

Software-services teams spend disproportionate consulting time answering repetitive platform questions, triaging client support emails, and turning unstructured discovery calls into preliminary Statements of Work (SOW). **AI Tech Consultant** connects those three workflows around a single evidence service while enforcing conservative safety invariants:

1. **Evidence before fluency**: Answers, email drafts, and feasibility ratings are grounded strictly in retrieved documentation. When evidence is missing or weak, the system explicitly abstains (`"The available documentation does not establish the answer."`) instead of guessing.
2. **Service separation over HTTP**: Both `inbox_agent` and `meeting_to_sow` communicate with Knowledge Brain solely through its HTTP API (`POST /ask`), never importing retrieval or answer-generation internals.
3. **Human-in-the-loop by default**: All customer-facing outputs require human review. Real email sending and automated client proposal delivery are structurally disabled (`real_email_send_allowed: false`, `client_send_allowed: false`).
4. **Quota-safe determinism**: `USE_MOCK_AI=true` is the default across development, UI demos, and offline testing, preventing accidental paid API consumption while preserving pluggable live providers (`claude`, `gemini`, `openrouter`) for authorized runs.

---

## 2. High-Level Architecture

```text
Brilliant Directories Sitemap (1,540 URLs)
   │
   ▼
[knowledge_brain/ingestion.py + sync.py + vision.py]
   │  Polite crawl, boilerplate cleanup, image provenance, checkpointed JSON
   ▼
full_articles.json (1,535 articles, 6,606 image refs)
   │
   ▼
[knowledge_brain/chunking.py] ──► 4,176 structure-preserving chunks (#chunk-N)
   │
   ├──► Okapi BM25 Lexical Index (title + heading + body + image descriptions)
   └──► SQLiteVectorStore (knowledge_brain/embeddings.py -> *_vectors.sqlite3)
          │
          ▼
[knowledge_brain/retriever.py] (Hybrid RRF + specificity & coverage gates)
          │
          ▼
[knowledge_brain/answerer.py] ──► Mock / Claude / Gemini / OpenRouter
          │
          ▼
[knowledge_brain/api.py + app.py] (HTTP REST API + SaaS Console on :8501)
   ├── GET  /health, /api/health
   ├── POST /ask, /query, /api/ask
   ├── GET/POST /escalations, POST /escalations/<id>/resolve
   │
   ├──► [inbox_agent/agent.py]  ──► /inbox/*  (50 emails, review, 20-streak gate)
   └──► [meeting_to_sow/agent.py] ─► /meetings/* (5 analysts, scope, follow-up diff)
```

---

## 3. Component 1: Knowledge Brain (`knowledge_brain/`)

### 3.1 Polite Ingestion, Resumable Sync, and Image Provenance
- **`ingestion.py`**: Parses sitemap XML (`parse_sitemap_xml`), filters to `/support/solutions/articles/`, fetches HTML with configurable rate limiting (`0.5s` delay), timeout (`10s`), and explicit bot `User-Agent`. `parse_article_html` removes navigation/script/footer boilerplate, extracts titles (`h1`, `<title>`, URL slug fallback), normalizes whitespace, computes a SHA-256 `content_hash`, and records image references.
- **Image metadata & visual descriptions (`ingestion.py`, `vision.py`)**: Every `<img>` preserves `url`, `alt_text`, `title_attr`, `figcaption`, `nearby_context`, `is_screenshot`, and explicit `provenance`:
  - `source_alt_text` (365 images in `full_articles.json` carry source alt text)
  - `html_figcaption` / `html_title_attr` / `contextual_metadata` / `filename_context` (derived offline by `vision.py` without inventing visual claims)
  - `vision_description` (reserved strictly for multimodal model outputs, such as opt-in local Ollama `llava` via `--use-ollama-vision`)
  - `unverified_screenshot` (honest fallback when no descriptive text exists)
- **Resumable incremental sync (`sync.py`)**: Checkpoints both the URL manifest (`full_articles_manifest.json`), a run-state sidecar (`full_articles_manifest_checkpoint.json`), and `full_articles.json` after every page. Interrupted runs skip already-completed URLs (`resumed_skipped`) on restart; full non-limited passes deactivate URLs removed from the sitemap.

### 3.2 Structure-Preserving Chunking & Persistent Vector Embeddings
- **`chunking.py`**: Splits articles on headings and paragraph boundaries (`max_chars=1600`, `overlap_chars=180`), splitting oversized blocks on sentence boundaries. Each chunk carries `chunk_id` (`<url>#chunk-<index>`), `parent_url`, `parent_title`, `heading`, `chunk_index`, `chunk_count`, and `char_count`.
- **`embeddings.py`**:
  - **`LocalSemanticEmbedder`**: Computes deterministic 192-dimensional L2-normalized dense vectors offline by projecting normalized word roots, word bigrams, character 3-grams, and domain semantic concept clusters (`mailbox`↔`email account`, `csv`↔`spreadsheet`, `domain`↔`dns`, `import`↔`upload`, etc.) via blake2b signed sparse projection.
  - **`OllamaEmbedder`**: Optional local embedding backend (`EMBEDDING_BACKEND=ollama`) calling `http://127.0.0.1:11434/api/embeddings` when running locally.
  - **`SQLiteVectorStore`**: Persists chunk vectors as packed `float32` BLOBs in `*_vectors.sqlite3` (or `:memory:` for in-memory test corpora). On startup, `sync_chunks` reloads unchanged `(chunk_id, content_hash, backend)` rows directly from SQLite and updates only added/modified/removed chunks.

### 3.3 Hybrid Retrieval, Relevance Gating, and Abstention
- **`retriever.py`**: Queries both the Okapi BM25 inverted index and `SQLiteVectorStore` over the **4,176** chunks, merging candidates via Reciprocal Rank Fusion (RRF) and normalized BM25/cosine scoring, deduplicated back to canonical parent article URLs while keeping top-chunk traceability (`chunk_id`, `heading`, `bm25_score`, `vector_score`, `hybrid_score`).
- **Preventing unrelated citations**:
  - Brand/collection stopwords (`GENERIC_QUERY_TERMS`, including `"brilliant"`, `"directories"`, `"platform"`, `"documentation"`) are excluded from driving matches on their own.
  - High-specificity terms (`HIGH_SPECIFICITY_TERMS`, e.g., `sms`, `salesforce`, `ceo`, `cpanel`, `integration`, `price`, `refund`, `plain`) must appear when requested.
  - Single-token queries cannot match unpunctuated raw payload dumps (`len > 1200`, `vector_score <= 0`, no title match).
- **`answerer.py`**:
  - In `mock` mode (`generate_mock_answer`), `extract_candidate_passages` preserves sentence boundaries between metadata labels (`Form Involved:`, `Listing - Password Retrieval`) and subsequent sentences. Sufficiency checks evaluate **selected passages** (`best_article_coverage >= 0.55`, single-passage coverage `>= 0.55` for queries with 5+ substantive terms, broadcast quantifier checks for `to all <group>`, and raw-dump filtering).
  - Live modes (`claude`, `gemini`, `openrouter`) wrap provider failures, timeouts, and missing credentials in `ProviderUnavailableError`, causing `/ask` to return **HTTP 503** with `evidence_status: "provider_unavailable"` rather than misreporting it as missing documentation.
- **Escalations (`api.py`)**: Unanswered or unsupported questions can be persisted via `POST /escalations`, listed via `GET /escalations`, and resolved by human operators via `POST /escalations/<id>/resolve`.

---

## 4. Component 2: Inbox Agent (`inbox_agent/`)

- **Corpus & End-to-End Processing**: `emails.json` stores 50 labelled synthetic test emails (`example.test`). `process_all_emails` runs all 50 through structured classification and Knowledge Brain HTTP drafting, returning category/status summaries while keeping `real_emails_sent: 0`. The UI and `/inbox/draft` also accept arbitrary pasted customer emails.
- **Structured Classification & Risk Detection**: `classify_email_structured` outputs `category` (`billing`, `custom_work`, `account_access`, `support`, `general`), `confidence`, `matched_signals`, `scores`, `risk_level`, and `risk_reasons`. `detect_high_risk` flags blocked categories plus sensitive keywords (`refund`, `dispute`, `legal`, `security`, `password`, `locked out`, `cancel`, `contract`, `outage`, etc.).
- **Citation Verification**: `evidence_is_relevant_to_email` requires both non-empty citations and lexical overlap between the email and Knowledge Brain answer; mismatched citations are rejected and routed to `human_escalation` (`irrelevant_citations_rejected`), while KB outages route to `provider_unavailable`.
- **Feedback, Versioned Patterns, and 20-Approval Safeguards**:
  - `record_review` logs every `approve`, `edit`, and `reject` decision to `feedback.jsonl` with SHA-256 hashes of generated and final text.
  - Only an exact `approve` where `generated_draft == final_sent_draft`, grounded citations exist, `is_mock` is `False`, and `high_risk` is `False` increments `consecutive_unchanged_sends`. Any edit, rejection, or failed gate resets the streak to `0` and revokes any active trial.
  - At `20` consecutive unchanged approvals, `autonomy_eligible` becomes `True`, still requiring explicit operator approval (`enable_autonomy_trial(category, operator_approved=True)`) and remaining permanently blocked for `billing`, `custom_work`, and `account_access`.
  - `promote_response_pattern` and `rollback_response_pattern` store reversible category templates with full version `history` in `response_patterns.json`.

---

## 5. Component 3: Meeting-to-Scope (`meeting_to_sow/`)

### 5.1 Five-Analyst Pipeline
1. **`TranscriptAnalyst`**: Extracts structured requirements (`REQ-001`, …) with exact transcript `evidence_quote`, `line_number`, and `speaker`, captures timeline/budget `constraints`, and falls back to client requirement statements for arbitrary pasted transcripts.
2. **`ProductFeasibilityAnalyst`**: Queries Knowledge Brain HTTP API (`POST /ask`) per requirement, checks feature-specific citation overlap (`_feature_has_specific_evidence`), and assigns `feasibility_status`:
   - `verified`: specific cited KB evidence found and not negated.
   - `unsupported`: custom/third-party integration (`CUSTOM_FEATURES`) or KB answer explicitly states the feature is removed/not supported.
   - `unknown`: insufficient KB evidence or `provider_unavailable`.
3. **`ScopeAnalyst`**: Organizes `deliverables_by_feasibility` (`verified`, `unknown`, `unsupported`), objectives, exclusions, assumptions, risks, client responsibilities, success metrics, and next steps.
4. **`EstimationAnalyst`**: Produces deduplicated task-level effort ranges (`hours_min`–`hours_max`) with explicit per-task assumptions and timeline-risk warnings (e.g. flagging 4-week or 6-week client expectations against total estimated hours).
5. **`ProposalReviewAnalyst`**: Compiles the client-readable proposal (`create_proposal`) and records human review decisions (`approve`, `request_changes`, `reject`) in `approvals.json`. `client_send_allowed` remains `False` across all scopes, proposals, and approvals.

### 5.2 Follow-Up Comparison & Re-Estimation
`compare_follow_up` compares a follow-up transcript (`MEETING-001-FU1` or pasted notes) against the baseline scope:
- Detects **`removed_or_replaced`** (`remove`, `drop`, `cancel`, `instead of`), **`added`**, **`modified`** (frequency/scope update cues), and **`out_of_scope`** (newly requested custom/unsupported items).
- Drops co-located custom integration tasks when a specific integration (e.g., `"Salesforce integration"`) is removed and re-queries Knowledge Brain HTTP API for newly added/modified items.
- Recalculates `revised_scope` and `estimate_comparison` (`original_hours_min/max`, `revised_hours_min/max`, `delta_hours_min/max`, `revised_tasks`), holding the revised scope at `pending_human_approval`.

---

## 6. Console UI (`app.py`) & Operational Boundaries

The Flask console (`http://127.0.0.1:8501/`) presents a responsive SaaS interface across all three modules (`All Workflows` or tabbed module views) with KPI cards, runtime mode indicators, loading states, inline error/empty banners, clickable citations, inline escalation creation/resolution, editable Inbox drafts with live unchanged/modified indicators, 50-email clickable batch review, and Meeting baseline + follow-up delta tables.

**Known Boundaries**: Offline vector retrieval uses `local_semantic_projection` rather than neural transformer embeddings; live LLM/multimodal vision calls are disabled by default to protect API quotas; email sending and proposal delivery remain simulated.
