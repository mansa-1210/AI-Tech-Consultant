# AI Tech Consultant

An integrated, local-first consulting workbench built around one shared **Knowledge Brain HTTP API** and two human-in-the-loop workflow agents for software-services teams.

## Core Systems

1. **Knowledge Brain (`knowledge_brain/`)**
   - Polite, resumable sitemap ingestion (`ingestion.py`, `sync.py`) over **1,535** Brilliant Directories support articles (**4,176** structure-preserving chunks).
   - Image metadata & provenance extraction (`source_alt_text`, `html_figcaption`, `contextual_metadata`, opt-in `vision_description` in `vision.py`).
   - **Hybrid retrieval** (`retriever.py`, `embeddings.py`): Okapi BM25 lexical search combined with persistent SQLite semantic vector search (`local_semantic_projection` 192-D dense vectors, optional Ollama embeddings) via Reciprocal Rank Fusion (RRF).
   - Grounded answers with clickable canonical URLs, strict abstention (`insufficient_evidence`), HTTP `503` safe degradation (`provider_unavailable`), and auditable human escalations (`/escalations`).

2. **Inbox Agent (`inbox_agent/`)**
   - Processes **50** labelled synthetic customer emails end-to-end (`emails.json`, `process_all_emails`) plus pasted emails in the UI.
   - Structured classification (`support`, `billing`, `custom_work`, `account_access`, `general`) with risk scoring.
   - Drafts grounded replies exclusively through the Knowledge Brain HTTP API (`POST /ask`), rejecting irrelevant citations and escalating unsupported/unavailable cases.
   - Records approve/edit/reject decisions (`feedback.jsonl`), maintains versioned response patterns with rollback (`response_patterns.json`), enforces a **20-consecutive-unchanged-approval** threshold and operator sign-off for autonomy trials, blocks high-risk categories permanently, and **never sends real emails**.

3. **Meeting-to-Scope (`meeting_to_sow/`)**
   - Processes **3** initial simulated transcripts (`MEETING-001`–`003`) + **1** follow-up (`MEETING-001-FU1`) and arbitrary pasted transcripts.
   - Five distinct analyst classes: `TranscriptAnalyst`, `ProductFeasibilityAnalyst` (calls Knowledge Brain HTTP API to classify `verified`, `unknown`, or `unsupported`), `ScopeAnalyst`, `EstimationAnalyst`, and `ProposalReviewAnalyst`.
   - Detects follow-up additions, removals/replacements, modifications, and out-of-scope requests with recalculated effort ranges. All outputs remain `pending_human_approval` (`client_send_allowed: false`).

## Quick Start

Windows PowerShell and Python 3.11+ are required:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Open **`http://127.0.0.1:8501/`** for the SaaS console. Copy `.env.example` to `.env` if needed; `USE_MOCK_AI=true` is the safe deterministic default (zero external API calls).

## Verification & Evaluation Commands

- **Run full test suite** (using a scratch temp dir to avoid Windows `.pytest-tmp` cleanup locks):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q --basetemp="$env:TEMP\ai-tech-consultant-pytest"
  ```
- **Run 60-case offline two-configuration evaluation**:
  ```powershell
  .\.venv\Scripts\python.exe -m evaluations.runner --compare-offline --output evaluations/results/offline_comparison.json
  ```
- **Incremental resumable sync** (respecting site rate limits):
  ```powershell
  .\.venv\Scripts\python.exe -m knowledge_brain.sync --limit 10
  ```

See [DESIGN.md](DESIGN.md), [EVALS.md](EVALS.md), [AI_LOG.md](AI_LOG.md), and [docs/demo_checklist.md](docs/demo_checklist.md) for architecture, measured evaluations, AI coding disclosure, and the live demo script.
